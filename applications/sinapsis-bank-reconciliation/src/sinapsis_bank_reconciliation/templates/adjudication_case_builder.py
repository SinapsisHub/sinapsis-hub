import json
from typing import Any

import pandas as pd
from sinapsis.data_transport import DataContainer, DataFramePacket, LLMConversationPacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_bank_reconciliation.helpers.packet_utils import select_packet
from sinapsis_bank_reconciliation.helpers.reconciliation_flags import FLAG_REVIEW_NEEDED
from sinapsis_bank_reconciliation.helpers.reference_identity import VERDICT_NEEDS_HUMAN
from sinapsis_bank_reconciliation.helpers.tags import Tags

# identity_verdict values that still require the LLM judge (None / "" = the
# deterministic pre-filter was disabled or left the row unresolved upstream).
_NEEDS_LLM_VERDICTS = {None, "", VERDICT_NEEDS_HUMAN}


def _to_float(value: Any) -> float | None:
    """Best-effort float conversion; blank/NaN/non-numeric becomes None."""
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


class AdjudicationCaseBuilder(Template):
    """Turn the residual fuzzy reconciliation rows into an LLM adjudication request.

    Consumes the bank table annotated by :class:`BankReconciliation` and emits one
    self-contained document-identity *case* per row that is still ``REVIEW_NEEDED``
    **and** whose ``identity_verdict`` is unresolved (``needs_human``, or ``None`` when
    the deterministic pre-filter is disabled upstream). Rows the pre-filter already
    settled (``approve``/``reject``) are skipped — this is the LLM-load cap.

    The cases are serialized as ``{"cases": [...]}`` into the ``content`` of a new
    :class:`LLMConversationPacket` (carrying ``system_prompt``) appended to
    ``container.llm_conversations`` for a downstream LLM template to answer. When no row
    needs the judge no packet is appended (the LLM template then no-ops). The case count
    is written to ``container.generic_data`` under the template instance name.

    Each case carries: ``bank_row_id`` (the row's positional index, which the judge
    echoes back and :class:`AdjudicationResolver` matches on), ``bank_reference``,
    ``candidate_doc_number`` (the matched ERP reference), ``similarity`` (the fuzzy
    score, context only), ``exact_match`` (always False here) and the deterministic
    ``amounts_agree`` fact.
    """

    UIProperties = UIPropertiesMetadata(
        category="BankReconciliation",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.BANK_RECONCILIATION, Tags.RECONCILIATION, Tags.TABULAR],
    )

    class AttributesBaseModel(TemplateAttributes):
        """Attributes for :class:`AdjudicationCaseBuilder`.

        Attributes:
            bank_source (str | None): ``source`` of the bank DataFramePacket. When None,
                the packet is picked by ``bank_packet_index``.
            bank_packet_index (int): Positional fallback for the bank packet.
            bank_ref_col (str): Reference column in the bank table.
            flag_column (str): Flag column written by the reconciliation stage.
            pending_flag (str): Flag value marking a row as still pending review (the
                rows considered for adjudication). Defaults to "REVIEW_NEEDED".
            identity_verdict_column (str): Column holding the deterministic pre-filter's
                per-row verdict. Defaults to "identity_verdict".
            matched_ref_column (str): Column holding the matched ERP reference candidate.
                Defaults to "matched_erp_ref".
            amounts_agree_column (str): Column holding the deterministic amount-agreement
                fact. Defaults to "amounts_agree".
            system_prompt (str | None): System prompt for the judge. Takes precedence
                over ``prompt_path`` when both are set.
            prompt_path (str | None): Path to a text file holding the system prompt; read
                at execution when ``system_prompt`` is not set.
            match_from_col (str): Column holding the bank reference in the matches
                table(s), used to look up the fuzzy similarity. Defaults to "From".
            match_similarity_col (str): Similarity column in the matches table(s).
                Defaults to "Similarity".
        """

        bank_source: str | None = None
        bank_packet_index: int = 0
        bank_ref_col: str = "reference"
        flag_column: str = "flag"
        pending_flag: str = FLAG_REVIEW_NEEDED
        identity_verdict_column: str = "identity_verdict"
        matched_ref_column: str = "matched_erp_ref"
        amounts_agree_column: str = "amounts_agree"
        system_prompt: str | None = None
        prompt_path: str | None = None
        match_from_col: str = "From"
        match_similarity_col: str = "Similarity"

    @staticmethod
    def _as_pandas(packet: DataFramePacket) -> pd.DataFrame:
        """Return the packet content as a pandas DataFrame (converting from polars)."""
        if packet.dataframe_type == "polars":
            return packet.content.to_pandas()
        return packet.content

    def _resolve_prompt(self) -> str | None:
        """Return the system prompt from the inline attribute or the prompt file."""
        if self.attributes.system_prompt:
            return self.attributes.system_prompt
        if self.attributes.prompt_path:
            with open(self.attributes.prompt_path, encoding="utf-8") as prompt_file:
                return prompt_file.read()
        return None

    def _similarity_map(
        self, container: DataContainer, bank_packet: DataFramePacket
    ) -> dict[str, float | None]:
        """Map each bank reference to its fuzzy similarity from the matches packet(s).

        Auto-detects any DataFramePacket (other than the bank packet) exposing both the
        ``From`` and ``Similarity`` columns — i.e. the exact/fuzzy matches produced
        upstream — mirroring how :class:`BankReconciliation` collects its matches.
        """
        atts = self.attributes
        similarity: dict[str, float | None] = {}
        for packet in container.data_frames:
            if packet is bank_packet:
                continue
            if (
                atts.match_from_col not in packet.columns
                or atts.match_similarity_col not in packet.columns
            ):
                continue
            matches = self._as_pandas(packet)
            for _, row in matches.iterrows():
                similarity[str(row[atts.match_from_col]).strip()] = _to_float(
                    row[atts.match_similarity_col]
                )
        return similarity

    def _build_cases(
        self, bank_df: pd.DataFrame, similarity: dict[str, float | None]
    ) -> list[dict]:
        """Build the document-identity cases the LLM judge still needs to decide."""
        atts = self.attributes
        cases: list[dict] = []
        # Enumerate positionally so ``bank_row_id`` lines up with the resolver's
        # positional (``.iloc``) pass over the same packet, regardless of the index.
        for pos, (_, row) in enumerate(bank_df.iterrows()):
            if row.get(atts.flag_column) != atts.pending_flag:
                continue
            if row.get(atts.identity_verdict_column) not in _NEEDS_LLM_VERDICTS:
                continue
            reference = str(row[atts.bank_ref_col]).strip()
            candidate = row.get(atts.matched_ref_column)
            candidate = None if candidate is None or pd.isna(candidate) else str(candidate).strip()
            cases.append(
                {
                    "bank_row_id": str(pos),
                    "bank_reference": row[atts.bank_ref_col],
                    "candidate_doc_number": candidate,
                    "similarity": similarity.get(reference),
                    "exact_match": False,
                    "amounts_agree": bool(row.get(atts.amounts_agree_column)),
                }
            )
        return cases

    def execute(self, container: DataContainer) -> DataContainer:
        """Build the adjudication cases and append them as an LLMConversationPacket.

        Args:
            container (DataContainer): Container holding the reconciled bank table and
                the upstream matches packets.

        Returns:
            DataContainer: The container with an :class:`LLMConversationPacket` appended
            when at least one row needs the judge, plus the case count in
            ``generic_data``.
        """
        bank_packet = select_packet(
            container, self.attributes.bank_source, self.attributes.bank_packet_index
        )
        bank_df = self._as_pandas(bank_packet)
        similarity = self._similarity_map(container, bank_packet)
        cases = self._build_cases(bank_df, similarity)
        if cases:
            container.llm_conversations.append(
                LLMConversationPacket(
                    content=json.dumps({"cases": cases}, default=str),
                    system_prompt=self._resolve_prompt(),
                )
            )
        self._set_generic_data(container, {"num_cases": len(cases)})
        self.logger.info(f"Built {len(cases)} adjudication case(s) for the LLM judge.")
        return container
