import json
from typing import Any

import pandas as pd
from sinapsis.data_transport import DataContainer, DataFramePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_bank_reconciliation.helpers.packet_utils import select_packet
from sinapsis_bank_reconciliation.helpers.reconciliation_flags import (
    ERP_FLAG_TRANSLATION,
    FLAG_REVIEW_NEEDED,
    resolve_identity_flag,
)
from sinapsis_bank_reconciliation.helpers.reference_identity import VERDICT_APPROVE, VERDICT_REJECT
from sinapsis_bank_reconciliation.helpers.tags import Tags

# Human-readable rationale for the cases the deterministic pre-filter settled itself.
_DETERMINISTIC_RATIONALE = {
    VERDICT_APPROVE: (
        "identical after normalizing formatting (whitespace/separators/case/leading zeros) — same document"
    ),
    VERDICT_REJECT: "normalized identifiers differ (a digit value or a letter changed) — different document",
}

_NO_LLM_MESSAGE = "All fuzzy cases were resolved deterministically — the LLM was not invoked."


class AdjudicationResolver(Template):
    """Apply the LLM judge's verdicts to the reconciled bank/ERP tables.

    Reads the verdicts from the (single) :class:`LLMConversationPacket` the judge
    produced — ``structured_output``, falling back to parsing ``response`` — and:

    - rewrites each still-``REVIEW_NEEDED`` bank row's flag from its verdict via
      :func:`resolve_identity_flag` (combined with the deterministic ``amounts_agree``
      fact), mirroring the resolution onto the matched ERP rows
      (``NO_ERP_MATCH`` -> ``NO_BANK_MATCH``);
    - annotates the bank table with display columns (``decision`` / ``decision_source``
      / ``confidence`` / ``rationale``) merging the deterministic pre-filter's verdicts
      with the LLM's;
    - writes the judge's recommendation and the final flag counts to
      ``container.generic_data`` under the template instance name.

    Degrades gracefully: when no judge packet is present (no row needed the LLM) or it
    carries no verdicts, the flags are left exactly as the deterministic stage set them
    and only the deterministic decisions are annotated.

    Rows are matched to verdicts by positional index (``bank_row_id``), consistent with
    :class:`AdjudicationCaseBuilder`.
    """

    UIProperties = UIPropertiesMetadata(
        category="BankReconciliation",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.BANK_RECONCILIATION, Tags.RECONCILIATION, Tags.TABULAR],
    )

    class AttributesBaseModel(TemplateAttributes):
        """Attributes for :class:`AdjudicationResolver`.

        Attributes:
            bank_source (str | None): ``source`` of the bank DataFramePacket. When None,
                the packet is picked by ``bank_packet_index``.
            erp_source (str | None): ``source`` of the ERP DataFramePacket. When None,
                the packet is picked by ``erp_packet_index``.
            bank_packet_index (int): Positional fallback for the bank packet.
            erp_packet_index (int): Positional fallback for the ERP packet.
            erp_ref_col (str): Reference (Doc Number) column in the ERP table, used to
                mirror the resolved flags onto the matched ERP rows.
            flag_column (str): Flag column to rewrite. Defaults to "flag".
            pending_flag (str): Flag value marking a row as still pending (only these
                rows are rewritten from a verdict). Defaults to "REVIEW_NEEDED".
            identity_verdict_column (str): Column holding the deterministic pre-filter's
                per-row verdict. Defaults to "identity_verdict".
            matched_ref_column (str): Column holding the matched ERP reference. Defaults
                to "matched_erp_ref".
            amounts_agree_column (str): Column holding the deterministic amount-agreement
                fact. Defaults to "amounts_agree".
        """

        bank_source: str | None = None
        erp_source: str | None = None
        bank_packet_index: int = 0
        erp_packet_index: int = 1
        erp_ref_col: str = "reference"
        flag_column: str = "flag"
        pending_flag: str = FLAG_REVIEW_NEEDED
        identity_verdict_column: str = "identity_verdict"
        matched_ref_column: str = "matched_erp_ref"
        amounts_agree_column: str = "amounts_agree"

    @staticmethod
    def _as_pandas(packet: DataFramePacket) -> pd.DataFrame:
        """Return the packet content as a pandas DataFrame (converting from polars)."""
        if packet.dataframe_type == "polars":
            return packet.content.to_pandas()
        return packet.content

    @staticmethod
    def _restore_type(df: pd.DataFrame, like: DataFramePacket) -> Any:
        """Convert ``df`` back to the dataframe type of the ``like`` packet."""
        if like.dataframe_type == "polars":
            import polars as pl

            return pl.from_pandas(df)
        return df

    @staticmethod
    def _read_verdicts(container: DataContainer) -> tuple[dict[str, dict], str, bool]:
        """Return (verdicts_by_bank_row_id, recommendation, llm_invoked).

        Reads the first LLMConversationPacket's structured output, falling back to
        parsing its raw ``response``. When no packet exists the LLM was not invoked.
        """
        if not container.llm_conversations:
            return {}, _NO_LLM_MESSAGE, False
        conversation = container.llm_conversations[0]
        data = conversation.structured_output
        if not data and conversation.response:
            try:
                data = json.loads(conversation.response)
            except (json.JSONDecodeError, TypeError):
                data = None
        data = data or {}
        verdicts = {str(v.get("bank_row_id")): v for v in data.get("verdicts", [])}
        return verdicts, data.get("summary", ""), True

    def _resolve_flags(
        self, bank_df: pd.DataFrame, erp_df: pd.DataFrame, verdicts: dict[str, dict]
    ) -> None:
        """Rewrite the still-pending bank flags from the verdicts and mirror onto ERP."""
        atts = self.attributes
        flags = bank_df[atts.flag_column].tolist()
        erp_resolution: dict[str, str] = {}
        for i in range(len(bank_df)):
            if flags[i] != atts.pending_flag:
                continue
            decision = verdicts.get(str(i), {}).get("decision", "")
            if not decision:
                continue
            flag = resolve_identity_flag(decision, bool(bank_df[atts.amounts_agree_column].iloc[i]))
            flags[i] = flag
            erp_ref = bank_df[atts.matched_ref_column].iloc[i]
            if erp_ref is not None and not pd.isna(erp_ref):
                erp_resolution[str(erp_ref).strip()] = flag
        bank_df[atts.flag_column] = flags

        # Mirror the resolution onto the matched ERP rows (NO_ERP_MATCH -> NO_BANK_MATCH).
        if erp_resolution and erp_df is not None and atts.erp_ref_col in erp_df.columns:
            erp_flags = erp_df[atts.flag_column].tolist()
            erp_refs = erp_df[atts.erp_ref_col].astype(str).str.strip().tolist()
            for j, ref in enumerate(erp_refs):
                if ref in erp_resolution:
                    bank_flag = erp_resolution[ref]
                    erp_flags[j] = ERP_FLAG_TRANSLATION.get(bank_flag, bank_flag)
            erp_df[atts.flag_column] = erp_flags

    def _annotate_decisions(self, bank_df: pd.DataFrame, verdicts: dict[str, dict]) -> None:
        """Merge the deterministic and LLM verdicts into bank-table display columns."""
        atts = self.attributes
        decisions, sources, rationales = [], [], []
        confidences: list[float | None] = []

        for i in range(len(bank_df)):
            verdict = bank_df[atts.identity_verdict_column].iloc[i]

            if verdict in (VERDICT_APPROVE, VERDICT_REJECT):
                decisions.append(verdict)
                sources.append("deterministic")
                confidences.append(1.0)
                rationales.append(_DETERMINISTIC_RATIONALE[verdict])
            elif str(i) in verdicts:
                v = verdicts[str(i)]
                decisions.append(v.get("decision", ""))
                sources.append("llm")
                confidences.append(v.get("confidence"))
                rationales.append(v.get("rationale", ""))
            else:
                decisions.append("")
                sources.append("")
                confidences.append(None)
                rationales.append("")

        bank_df["decision"] = decisions
        bank_df["decision_source"] = sources
        bank_df["confidence"] = pd.array(confidences, dtype="Float64")
        bank_df["rationale"] = rationales

    def execute(self, container: DataContainer) -> DataContainer:
        """Resolve the fuzzy flags from the judge's verdicts and annotate the tables.

        Args:
            container (DataContainer): Container holding the reconciled bank/ERP packets
                and the judge's :class:`LLMConversationPacket` (when one was produced).

        Returns:
            DataContainer: The container with both tables' flags/decisions updated and a
            recommendation + final flag counts added to ``generic_data``.
        """
        atts = self.attributes
        bank_packet = select_packet(container, atts.bank_source, atts.bank_packet_index)
        erp_packet = select_packet(container, atts.erp_source, atts.erp_packet_index)
        bank_df = self._as_pandas(bank_packet)
        erp_df = self._as_pandas(erp_packet)

        verdicts, recommendation, _llm_invoked = self._read_verdicts(container)
        self._resolve_flags(bank_df, erp_df, verdicts)
        self._annotate_decisions(bank_df, verdicts)

        bank_packet.content = self._restore_type(bank_df, bank_packet)
        erp_packet.content = self._restore_type(erp_df, erp_packet)

        final_flags = {
            str(k): int(v) for k, v in bank_df[atts.flag_column].value_counts().to_dict().items()
        }
        self._set_generic_data(
            container, {"recommendation": recommendation, "final_flags": final_flags}
        )
        self.logger.info(f"Resolved {len(verdicts)} LLM verdict(s); final flags: {final_flags}")
        return container
