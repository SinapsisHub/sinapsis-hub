from typing import Any

import pandas as pd
from sinapsis.data_transport import DataContainer, DataFramePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_bank_reconciliation.helpers.packet_utils import select_packet
from sinapsis_bank_reconciliation.helpers.reconciliation_flags import (
    ERP_FLAG_TRANSLATION,
    FLAG_AMOUNT_MISMATCH,
    FLAG_MATCH_SUGGESTED,
    FLAG_NO_BANK_MATCH,
    FLAG_NO_ERP_MATCH,
    FLAG_RECONCILED,
    FLAG_RECONCILED_WITH_TOLERANCE,
    FLAG_REVIEW_NEEDED,
    RECONCILED_NO,
    RECONCILED_YES,
    resolve_identity_flag,
)
from sinapsis_bank_reconciliation.helpers.reference_identity import classify_identity
from sinapsis_bank_reconciliation.helpers.tags import Tags

# Per-bank-row status: (reconciled, flag, matched_erp_ref, erp_total, amounts_agree, identity_verdict).
RefStatus = tuple[str, str, Any, float, Any, Any]
# Per-confident-group status: (reconciled, flag, bank_total, erp_total, amounts_agree).
GroupStatus = tuple[str, str, float, float, bool]
# Status for a bank reference with no usable ERP candidate.
_NO_ERP_MATCH_STATUS: RefStatus = (
    RECONCILED_NO,
    FLAG_NO_ERP_MATCH,
    float("nan"),
    float("nan"),
    None,
    None,
)


class BankReconciliation(Template):
    """Reconciles a bank statement against ERP rows by matched reference.

    The template reads two DataFramePackets from the container (a bank table and an
    ERP table) plus the reference mapping. It does **not** run matching itself: it
    consumes every matches DataFrame found in the container (columns
    ``From``/``To``/``Similarity``), e.g. those produced upstream by ``ExactMatch``
    and/or a Polyfuzz pair matcher, concatenating them into a single reference map.
    When no matches DataFrame is present, no bank reference is mapped (all rows are
    reported ``NO_ERP_MATCH``).

    A matched reference counts as *confident* when its similarity is at least
    ``match_min_similarity`` (matches from ``ExactMatch`` carry similarity 1.0).
    Rows are grouped by their confident reference and amounts compared. A group is
    reconciled (``reconciled = "Y"``) when the summed bank amount and summed ERP
    amount agree within ``amount_tolerance`` — covering 1:1, 1:many and many:1 cases.
    An exact amount match is flagged ``RECONCILED``; agreement only within a non-zero
    tolerance band is still reconciled but flagged ``RECONCILED_WITH_TOLERANCE`` so a
    reviewer can see it. Confident matches whose amounts differ by more than the
    tolerance are flagged ``AMOUNT_MISMATCH`` (``reconciled = "N"``).

    Each side's signed amount is taken from a single amount column by default, or merged
    from separate debit/credit columns (``debit - credit``) when ``*_debit_col`` and
    ``*_credit_col`` are set — the JDE/ledger layout that splits postings across two
    columns. Amounts are parsed robustly (thousands separators, currency symbols,
    parenthesised and leading/trailing-minus negatives). Fully-blank rows (e.g. the
    empty separator line under a JDE export header) are dropped.

    Bank references without a confident match but with a below-threshold (fuzzy)
    candidate are, by default, *not* settled here: they stay ``reconciled = "N"`` with
    ``flag = "REVIEW_NEEDED"`` **regardless of whether the amounts agree**, and
    the row carries an ``amounts_agree`` flag. A downstream LLM-adjudication stage
    judges whether the two references denote the same document, then resolves the
    final flag from that verdict and ``amounts_agree`` (e.g. same-doc + amounts agree
    → accept; same-doc + amounts disagree → ``AMOUNT_MISMATCH``; different-doc +
    amounts disagree → ``NO_ERP_MATCH``).

    When ``resolve_identity`` is True the template runs a deterministic identity
    pre-filter on each fuzzy candidate first (normalizing away whitespace, separators,
    casing and leading zeros): the clear-cut same-document (``approve``) and
    different-document (``reject``) cases are resolved in code via
    :func:`resolve_identity_flag`, and only the genuinely ambiguous (``needs_human``)
    residue is left as ``REVIEW_NEEDED`` for the downstream judge. The per-row
    verdict is exposed in the ``identity_verdict`` column. This caps the downstream
    LLM load (e.g. sequential off-by-one IDs are settled deterministically) and keeps
    the judge for the cases it is actually needed for.

    Bank references with no candidate at all are flagged ``NO_ERP_MATCH`` and unmatched
    ERP references ``NO_BANK_MATCH``.

    The bank and ERP packets are selected by their ``source`` field when
    ``bank_source`` / ``erp_source`` are set, otherwise by positional index
    (``bank_packet_index`` / ``erp_packet_index``). Matches packets are auto-detected
    as any other DataFramePacket exposing the ``From``/``To`` columns.

    Outputs (per table): ``reconciled`` and ``flag`` columns, plus
    ``matched_erp_ref`` / ``matched_erp_total`` / ``amounts_agree`` /
    ``identity_verdict`` / ``bank_signed_amount`` (bank) and ``matched_bank_total`` /
    ``erp_signed_amount`` (ERP). ``amounts_agree`` is
    ``True``/``False`` for matched rows and ``None`` for no-match rows.
    ``identity_verdict`` holds the deterministic pre-filter's verdict for fuzzy
    candidates when ``resolve_identity`` is set (else ``None``). A summary dict is
    written to ``container.generic_data`` under the template instance name.
    """

    UIProperties = UIPropertiesMetadata(
        category="BankReconciliation",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.BANK_RECONCILIATION, Tags.MATCHING, Tags.RECONCILIATION, Tags.TABULAR],
    )

    class AttributesBaseModel(TemplateAttributes):
        """Attributes for :class:`BankReconciliation`.

        Attributes:
            bank_source (str | None): ``source`` of the bank DataFramePacket. When
                None, the packet is picked by ``bank_packet_index``.
            erp_source (str | None): ``source`` of the ERP DataFramePacket. When
                None, the packet is picked by ``erp_packet_index``.
            bank_packet_index (int): Positional fallback for the bank packet.
            erp_packet_index (int): Positional fallback for the ERP packet.
            bank_ref_col (str): Reference column in the bank table.
            bank_amount_col (str): Single signed amount column in the bank table. Used
                only when ``bank_debit_col``/``bank_credit_col`` are not both set.
            bank_debit_col (str | None): Debit column in the bank table. When set
                together with ``bank_credit_col`` the amount is merged as
                ``debit - credit`` and ``bank_amount_col`` is ignored. Defaults to None.
            bank_credit_col (str | None): Credit column in the bank table. See
                ``bank_debit_col``. Defaults to None.
            erp_ref_col (str): Reference (Doc Number) column in the ERP table.
            erp_amount_col (str): Single signed amount column in the ERP table. Used
                only when ``erp_debit_col``/``erp_credit_col`` are not both set.
            erp_debit_col (str | None): Debit column in the ERP table. When set together
                with ``erp_credit_col`` the amount is merged as ``debit - credit`` (the
                JDE/ledger layout) and ``erp_amount_col`` is ignored. Defaults to None.
            erp_credit_col (str | None): Credit column in the ERP table. See
                ``erp_debit_col``. Defaults to None.
            amount_tolerance (float): Max absolute difference between grouped bank
                and ERP amounts to still count as reconciled. A non-zero delta within
                this band reconciles with flag ``RECONCILED_WITH_TOLERANCE`` (vs
                ``RECONCILED`` for an exact amount match). Defaults to 0.0.
            amount_decimals (int): Decimal places the grouped amount difference is
                rounded to before comparison — absorbs binary float drift (e.g.
                100.10 + 200.20 = 300.2999…). Defaults to 2 (cents).
            match_min_similarity (float): Minimum similarity for a reference match to
                be trusted (confident). Matches below it are treated as review
                candidates rather than reconciled. Defaults to 0.0 (all matches
                confident). Set to 1.0 to auto-reconcile only EXACT matches and route
                every fuzzy match to human review. The review band's lower bound is
                set upstream by the matcher's own ``min_similarity``.
            resolve_identity (bool): When True, deterministically classify each fuzzy
                candidate's reference identity (normalizing away whitespace,
                separators, casing and leading zeros) and resolve the clear-cut cases
                directly via :func:`resolve_identity_flag` instead of flagging them all
                ``REVIEW_NEEDED``. The per-row verdict is written to
                ``identity_verdict`` (``approve``/``reject``/``needs_human``); only the
                ``needs_human`` residue is left for a downstream judge. Defaults to
                False (every fuzzy candidate is deferred — the original behaviour).
            reconciled_column (str): Name of the output reconciled column.
            flag_column (str): Name of the output flag column.
            signed_amount_column (str): Name of the output column holding each bank
                row's parsed signed amount (the value used for reconciliation, after
                the debit/credit merge). Exposed so downstream templates can total it
                per reference without re-parsing the raw amount. Defaults to
                "bank_signed_amount".
            erp_signed_amount_column (str): Name of the output column holding each ERP
                row's parsed signed amount (after the debit/credit merge). Exposed on the
                ERP table for the same reason as ``signed_amount_column`` — so downstream
                templates can break a matched ERP total back into its line amounts without
                re-parsing. Defaults to "erp_signed_amount".
            overwrite (bool): If True, overwrite the input packets' content with the
                annotated tables; otherwise append new packets. Defaults to True.
            match_from_col (str): Column in the matches table(s) holding the bank
                reference. Defaults to "From".
            match_to_col (str): Column in the matches table(s) holding the matched ERP
                reference. Defaults to "To".
            match_similarity_col (str): Column in the matches table(s) holding the
                similarity score (used to pick the best match per bank reference).
                Defaults to "Similarity".
        """

        bank_source: str | None = None
        erp_source: str | None = None
        bank_packet_index: int = 0
        erp_packet_index: int = 1
        bank_ref_col: str = "reference"
        bank_amount_col: str = "amount"
        bank_debit_col: str | None = None
        bank_credit_col: str | None = None
        erp_ref_col: str = "reference"
        erp_amount_col: str = "amount"
        erp_debit_col: str | None = None
        erp_credit_col: str | None = None
        amount_tolerance: float = 0.0
        amount_decimals: int = 2
        match_min_similarity: float = 0.0
        resolve_identity: bool = False
        reconciled_column: str = "reconciled"
        flag_column: str = "flag"
        signed_amount_column: str = "bank_signed_amount"
        erp_signed_amount_column: str = "erp_signed_amount"
        overwrite: bool = True
        match_from_col: str = "From"
        match_to_col: str = "To"
        match_similarity_col: str = "Similarity"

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
    def _require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"{label} table missing column(s) {missing}. Available: {list(df.columns)}"
            )

    @staticmethod
    def _parse_amounts(series: pd.Series) -> pd.Series:
        """Parse an amount column robustly into signed floats.

        Handles plain numbers, currency symbols, thousands separators (1,234.56),
        accounting negatives in parentheses ((250.00) -> -250.00) and the JDE/mainframe
        trailing-minus convention (250.00- -> -250.00) alongside the usual leading minus.
        Signs are preserved (no abs), so reversals do not falsely reconcile against the
        original amount.
        """
        text = series.astype(str).str.strip()
        # Negative when wrapped in accounting parentheses or carrying any minus sign
        # (leading -250.00 or the JDE trailing 250.00-). The sign is applied below from
        # the magnitude so leading and trailing minus are handled uniformly.
        negative = text.str.match(r"^\(.*\)$") | text.str.contains("-", regex=False)
        # Drop everything except digits and the decimal point (removes currency symbols,
        # thousands separators, parentheses, minus signs, whitespace, letters).
        magnitude = text.str.replace(r"[^0-9.]", "", regex=True)
        amounts = pd.to_numeric(magnitude, errors="coerce")
        return amounts.where(~negative, -amounts.abs())

    def _amount_series(
        self,
        df: pd.DataFrame,
        amount_col: str,
        debit_col: str | None,
        credit_col: str | None,
        label: str,
    ) -> pd.Series:
        """Return a single signed amount series for a table.

        When ``debit_col`` and ``credit_col`` are both set the two columns are merged
        into one signed amount (``debit - credit``, missing cells treated as 0) — the
        JDE/ledger layout that splits postings across Debits/Credits. Otherwise the
        single ``amount_col`` is parsed.
        """
        if debit_col is not None and credit_col is not None:
            self._require_columns(df, [debit_col, credit_col], label)
            debit = self._parse_amounts(df[debit_col]).fillna(0.0)
            credit = self._parse_amounts(df[credit_col]).fillna(0.0)
            return debit - credit
        self._require_columns(df, [amount_col], label)
        return self._parse_amounts(df[amount_col])

    def _amount_delta(self, bank_total: float, erp_total: float) -> float:
        """Absolute grouped-total difference, rounded to absorb binary float drift."""
        return round(abs(bank_total - erp_total), self.attributes.amount_decimals)

    def _amounts_agree(self, bank_total: float, erp_total: float) -> bool:
        """Whether two grouped totals match within ``amount_tolerance``."""
        return self._amount_delta(bank_total, erp_total) <= self.attributes.amount_tolerance

    def _reconcile_status(self, bank_total: float, erp_total: float) -> tuple[str, str, bool]:
        """Classify a confident group's amount agreement into (reconciled, flag, agree).

        Exact amount match (zero rounded delta) -> ``RECONCILED``; agreement only within
        a non-zero ``amount_tolerance`` band -> ``RECONCILED_WITH_TOLERANCE``; both count
        as reconciled (``Y``) with ``agree`` True. A delta beyond the tolerance ->
        ``AMOUNT_MISMATCH`` (``N``).
        """
        delta = self._amount_delta(bank_total, erp_total)
        if delta == 0:
            return RECONCILED_YES, FLAG_RECONCILED, True
        if delta <= self.attributes.amount_tolerance:
            return RECONCILED_YES, FLAG_RECONCILED_WITH_TOLERANCE, True
        return RECONCILED_NO, FLAG_AMOUNT_MISMATCH, False

    def _collect_matches(
        self, container: DataContainer, bank_packet: DataFramePacket, erp_packet: DataFramePacket
    ) -> pd.DataFrame:
        """Concatenate every matches DataFrame in the container (exact + fuzzy).

        Auto-detects any DataFramePacket (other than the bank/ERP packets) exposing
        both ``match_from_col`` and ``match_to_col``. Returns an empty DataFrame with
        those columns when none are present.
        """
        atts = self.attributes
        frames = [
            self._as_pandas(packet)
            for packet in container.data_frames
            if packet is not bank_packet
            and packet is not erp_packet
            and atts.match_from_col in packet.columns
            and atts.match_to_col in packet.columns
        ]
        if not frames:
            return pd.DataFrame(
                columns=[atts.match_from_col, atts.match_to_col, atts.match_similarity_col]
            )
        return pd.concat(frames, ignore_index=True)

    def _best_candidates(self, matches_df: pd.DataFrame) -> dict[str, tuple[str, float]]:
        """Map each bank reference to its best (To, similarity) candidate.

        Keeps the highest-similarity ERP reference per bank reference across all
        matches tables. References are stripped so they align with the normalized
        ``_ref`` columns. Similarity defaults to 1.0 when no similarity column exists.
        """
        atts = self.attributes
        matches = matches_df.dropna(subset=[atts.match_to_col])
        if matches.empty:
            return {}
        has_similarity = atts.match_similarity_col in matches.columns
        if has_similarity:
            matches = matches.sort_values(atts.match_similarity_col, ascending=False)
        best = matches.drop_duplicates(atts.match_from_col)
        candidates: dict[str, tuple[str, float]] = {}
        for _, row in best.iterrows():
            from_ref = str(row[atts.match_from_col]).strip()
            to_ref = str(row[atts.match_to_col]).strip()
            similarity = float(row[atts.match_similarity_col]) if has_similarity else 1.0
            candidates[from_ref] = (to_ref, similarity)
        return candidates

    def _reconcile(
        self, bank_df: pd.DataFrame, erp_df: pd.DataFrame, matches_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Reconcile the bank and ERP tables, returning both annotated plus a summary.

        Orchestrates the phases: prepare the frames, map confident matches, compute
        per-group and per-reference status, annotate both tables, and tally the summary.
        """
        atts = self.attributes
        bank_df, erp_df = self._prepare_frames(bank_df, erp_df)

        candidates = self._best_candidates(matches_df)
        # Confident matches map a bank reference to its ERP reference (the group key
        # shared by 1:1, 1:many and many:1 cases); weaker ones are held for review.
        confident_map = {
            ref: to for ref, (to, sim) in candidates.items() if sim >= atts.match_min_similarity
        }
        bank_df["matched_erp_ref"] = bank_df["_ref"].map(confident_map)

        group_status = self._group_status(bank_df, erp_df)
        ref_status, review_targets, resolved_erp = self._resolve_bank_refs(
            bank_df, erp_df, candidates, confident_map, group_status
        )
        self._annotate_bank(bank_df, ref_status)
        self._annotate_erp(erp_df, group_status, review_targets, resolved_erp)

        summary = self._summary(bank_df, erp_df)
        # Keep each side's parsed signed amount as a named output column so downstream
        # templates can total it (and break it back into line amounts) per reference
        # without re-parsing the raw amount.
        bank_out = bank_df.drop(columns=["_ref"]).rename(
            columns={"_amt": atts.signed_amount_column}
        )
        erp_out = erp_df.drop(columns=["_ref"]).rename(
            columns={"_amt": atts.erp_signed_amount_column}
        )
        return bank_out, erp_out, summary

    def _prepare_frames(
        self, bank_df: pd.DataFrame, erp_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Validate required columns and add normalized ``_ref`` / parsed ``_amt`` columns."""
        atts = self.attributes
        self._require_columns(bank_df, [atts.bank_ref_col], "Bank")
        self._require_columns(erp_df, [atts.erp_ref_col], "ERP")
        # Drop fully-blank separator rows (e.g. the empty line JDE exports place under
        # the header): a row without a reference cannot be reconciled and would
        # otherwise surface as a spurious "nan" match.
        bank_df = bank_df[bank_df[atts.bank_ref_col].notna()].copy()
        erp_df = erp_df[erp_df[atts.erp_ref_col].notna()].copy()
        bank_df["_ref"] = bank_df[atts.bank_ref_col].astype(str).str.strip()
        erp_df["_ref"] = erp_df[atts.erp_ref_col].astype(str).str.strip()
        bank_df["_amt"] = self._amount_series(
            bank_df, atts.bank_amount_col, atts.bank_debit_col, atts.bank_credit_col, "Bank"
        )
        erp_df["_amt"] = self._amount_series(
            erp_df, atts.erp_amount_col, atts.erp_debit_col, atts.erp_credit_col, "ERP"
        )
        return bank_df, erp_df

    def _group_status(self, bank_df: pd.DataFrame, erp_df: pd.DataFrame) -> dict[str, GroupStatus]:
        """Reconciliation status per confident ERP reference (covers 1:1, 1:many, many:1).

        The trailing ``agree`` flag is the deterministic amount-agreement fact, carried
        through so the fuzzy-case resolution can reuse it.
        """
        group_status: dict[str, GroupStatus] = {}
        for erp_ref, bank_group in bank_df.groupby("matched_erp_ref"):
            erp_group = erp_df[erp_df["_ref"] == erp_ref]
            bank_total = bank_group["_amt"].sum()
            erp_total = erp_group["_amt"].sum()
            reconciled, flag, agree = self._reconcile_status(bank_total, erp_total)
            group_status[erp_ref] = (reconciled, flag, bank_total, erp_total, agree)
        return group_status

    @staticmethod
    def _confident_status(erp_ref: str, group_status: dict[str, GroupStatus]) -> RefStatus:
        """Build a bank row's status from its confident group's reconciliation status."""
        reconciled, flag, _bank_total, erp_total, agree = group_status[erp_ref]
        return (reconciled, flag, erp_ref, erp_total, agree, None)

    def _fuzzy_status(
        self, ref: str, candidate_ref: str, bank_total: float, erp_total: float
    ) -> RefStatus:
        """Status for one fuzzy candidate: classify identity in code or defer to the LLM."""
        agree = self._amounts_agree(bank_total, erp_total)
        if self.attributes.resolve_identity:
            # Settle the clear-cut cases here; only ``needs_human`` is left as
            # REVIEW_NEEDED for the downstream judge.
            verdict = classify_identity(ref, candidate_ref)
            flag = resolve_identity_flag(verdict, agree)
        else:
            # Defer every fuzzy candidate to the downstream LLM stage, which resolves
            # the final flag from its verdict and ``amounts_agree``.
            verdict = None
            flag = FLAG_REVIEW_NEEDED
        return (RECONCILED_NO, flag, candidate_ref, erp_total, agree, verdict)

    @staticmethod
    def _candidate_ref(
        ref: str, candidates: dict[str, tuple[str, float]], erp_ref_totals: pd.Series
    ) -> str | None:
        """Return ``ref``'s fuzzy candidate ERP reference, or None when it has no usable one."""
        candidate = candidates.get(ref)
        if candidate is None:
            return None
        candidate_ref = candidate[0]
        return candidate_ref if pd.notna(erp_ref_totals.get(candidate_ref, float("nan"))) else None

    @staticmethod
    def _record_erp_mirror(
        flag: str,
        candidate_ref: str,
        bank_total: float,
        review_targets: dict[str, float],
        resolved_erp: dict[str, tuple[str, float]],
    ) -> None:
        """Record how a fuzzy case's resolution mirrors onto its matched ERP reference."""
        if flag == FLAG_REVIEW_NEEDED:
            review_targets[candidate_ref] = bank_total
        else:
            resolved_erp[candidate_ref] = (flag, bank_total)

    def _resolve_bank_refs(
        self,
        bank_df: pd.DataFrame,
        erp_df: pd.DataFrame,
        candidates: dict[str, tuple[str, float]],
        confident_map: dict[str, str],
        group_status: dict[str, GroupStatus],
    ) -> tuple[dict[str, RefStatus], dict[str, float], dict[str, tuple[str, float]]]:
        """Resolve every bank reference to a status (confident group, fuzzy, or no match).

        Returns the per-reference status map plus the ERP-side mirroring maps:
        ``review_targets`` (left for review) and ``resolved_erp`` (settled by the
        pre-filter, with the final flag to mirror onto ERP).
        """
        erp_ref_totals = erp_df.groupby("_ref")["_amt"].sum()
        bank_ref_totals = bank_df.groupby("_ref")["_amt"].sum()
        ref_status: dict[str, RefStatus] = {}
        review_targets: dict[str, float] = {}
        resolved_erp: dict[str, tuple[str, float]] = {}
        for ref in bank_df["_ref"].unique():
            if ref in confident_map:
                ref_status[ref] = self._confident_status(confident_map[ref], group_status)
                continue
            candidate_ref = self._candidate_ref(ref, candidates, erp_ref_totals)
            if candidate_ref is None:
                ref_status[ref] = _NO_ERP_MATCH_STATUS
                continue
            bank_total = bank_ref_totals.get(ref, float("nan"))
            status = self._fuzzy_status(
                ref, candidate_ref, bank_total, erp_ref_totals[candidate_ref]
            )
            ref_status[ref] = status
            self._record_erp_mirror(
                status[1], candidate_ref, bank_total, review_targets, resolved_erp
            )
        return ref_status, review_targets, resolved_erp

    def _annotate_bank(self, bank_df: pd.DataFrame, ref_status: dict[str, RefStatus]) -> None:
        """Write the resolved per-reference status onto the bank table's output columns."""
        atts = self.attributes
        rows = bank_df["_ref"].map(ref_status)
        bank_df[atts.reconciled_column] = [s[0] for s in rows]
        bank_df[atts.flag_column] = [s[1] for s in rows]
        bank_df["matched_erp_ref"] = [s[2] for s in rows]
        bank_df["matched_erp_total"] = [s[3] for s in rows]
        bank_df["amounts_agree"] = [s[4] for s in rows]
        bank_df["identity_verdict"] = [s[5] for s in rows]

    def _annotate_erp(
        self,
        erp_df: pd.DataFrame,
        group_status: dict[str, GroupStatus],
        review_targets: dict[str, float],
        resolved_erp: dict[str, tuple[str, float]],
    ) -> None:
        """Mirror the bank-side resolution onto the ERP table's output columns."""
        atts = self.attributes
        matched_erp_refs = set(group_status)

        def erp_row_status(erp_ref: Any) -> tuple[str, str, float]:
            if erp_ref in matched_erp_refs:
                reconciled, flag, bank_total, _erp_total, _agree = group_status[erp_ref]
                return reconciled, flag, bank_total
            if erp_ref in resolved_erp:
                flag, bank_total = resolved_erp[erp_ref]
                return RECONCILED_NO, ERP_FLAG_TRANSLATION.get(flag, flag), bank_total
            if erp_ref in review_targets:
                return RECONCILED_NO, FLAG_REVIEW_NEEDED, review_targets[erp_ref]
            return RECONCILED_NO, FLAG_NO_BANK_MATCH, float("nan")

        rows = erp_df["_ref"].apply(erp_row_status)
        erp_df[atts.reconciled_column] = [s[0] for s in rows]
        erp_df[atts.flag_column] = [s[1] for s in rows]
        erp_df["matched_bank_total"] = [s[2] for s in rows]

    def _summary(self, bank_df: pd.DataFrame, erp_df: pd.DataFrame) -> dict[str, int]:
        """Build the reconciliation summary counts from the annotated bank/ERP tables."""
        atts = self.attributes
        reconciled = bank_df[atts.reconciled_column]
        flags = bank_df[atts.flag_column]
        return {
            "bank_rows": len(bank_df),
            "erp_rows": len(erp_df),
            "reconciled_bank_rows": int((reconciled == RECONCILED_YES).sum()),
            "reconciled_with_tolerance": int((flags == FLAG_RECONCILED_WITH_TOLERANCE).sum()),
            "accepted": int((flags == FLAG_MATCH_SUGGESTED).sum()),
            "needs_review": int((flags == FLAG_REVIEW_NEEDED).sum()),
            "amount_mismatches": int((flags == FLAG_AMOUNT_MISMATCH).sum()),
            "no_erp_match": int((flags == FLAG_NO_ERP_MATCH).sum()),
        }

    def _write_back(
        self, container: DataContainer, packet: DataFramePacket, df: pd.DataFrame, suffix: str
    ) -> None:
        content = self._restore_type(df, packet)
        if self.attributes.overwrite:
            packet.content = content
        else:
            source = f"{packet.source}_{suffix}" if packet.source else suffix
            container.data_frames.append(DataFramePacket(content=content, source=source))

    def execute(self, container: DataContainer) -> DataContainer:
        """Reconcile the bank and ERP DataFramePackets and annotate them in place.

        Args:
            container (DataContainer): Container holding the bank and ERP DataFramePackets.

        Returns:
            DataContainer: The container with both tables annotated (overwritten or
            appended depending on ``overwrite``) and a reconciliation summary added to
            ``generic_data``.
        """
        bank_packet = select_packet(
            container, self.attributes.bank_source, self.attributes.bank_packet_index
        )
        erp_packet = select_packet(
            container, self.attributes.erp_source, self.attributes.erp_packet_index
        )
        matches_df = self._collect_matches(container, bank_packet, erp_packet)

        bank_out, erp_out, summary = self._reconcile(
            self._as_pandas(bank_packet), self._as_pandas(erp_packet), matches_df
        )

        self._write_back(container, bank_packet, bank_out, "reconciled")
        self._write_back(container, erp_packet, erp_out, "reconciled")
        self._set_generic_data(container, summary)
        self.logger.info(f"Reconciliation summary: {summary}")
        return container
