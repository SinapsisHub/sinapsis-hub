import pandas as pd
from sinapsis.data_transport import DataContainer, DataFramePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_bank_reconciliation.helpers.packet_utils import select_packet
from sinapsis_bank_reconciliation.helpers.reconciliation_flags import FLAG_RECONCILED
from sinapsis_bank_reconciliation.helpers.tags import Tags


class ReconciliationSummaryTable(Template):
    """Condensed one-row-per-reference view of the reconciled bank table.

    Collapses the per-line bank table (annotated by :class:`BankReconciliation` and
    :class:`AdjudicationResolver`) into one row per bank reference, exposing only the
    columns a reviewer needs at a glance: the bank/ERP references, the grouped bank
    total (summed from the ``signed_amount_column`` the reconciler emits, so no amount
    re-parsing happens here) and ERP total, the reconciled/flag outcome and the judge's
    decision + rationale.

    To support visual inspection of the 1:many cases (one bank reference matched to
    several ERP lines, or several bank lines summed against one ERP document), each side
    also gets a breakdown column that renders the constituent line amounts and their sum
    (e.g. ``75.00 + 25.00 + 50.00 = 150.00``) whenever that side contributes more than
    one line — letting a reviewer confirm the grouped total at a glance. A 1:1 row leaves
    its breakdown blank (the total column already shows the single amount). The ERP
    line amounts are read from the ``erp_signed_amount_column`` :class:`BankReconciliation`
    emits, so no amount re-parsing happens here either.

    The condensed table is appended to the container as a new DataFramePacket whose
    ``source`` is ``summary_source``; the detailed bank/ERP packets are left untouched.
    """

    UIProperties = UIPropertiesMetadata(
        category="BankReconciliation",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.BANK_RECONCILIATION, Tags.RECONCILIATION, Tags.TABULAR],
    )

    class AttributesBaseModel(TemplateAttributes):
        """Attributes for :class:`ReconciliationSummaryTable`.

        Attributes:
            bank_source (str | None): ``source`` of the bank DataFramePacket. When None,
                the packet is picked by ``bank_packet_index``.
            bank_packet_index (int): Positional fallback for the bank packet.
            erp_source (str | None): ``source`` of the ERP DataFramePacket, used to break
                each matched ERP total back into its line amounts. When None, the packet
                is picked by ``erp_packet_index``.
            erp_packet_index (int): Positional fallback for the ERP packet.
            erp_ref_col (str): Reference (Doc Number) column in the ERP table, matched
                against ``matched_ref_column`` to find a bank reference's ERP lines.
            erp_signed_amount_column (str): Column holding each ERP row's parsed signed
                amount (emitted by :class:`BankReconciliation`); broken out per matched
                reference in the ERP breakdown. Defaults to "erp_signed_amount".
            bank_ref_col (str): Reference column to group by.
            signed_amount_column (str): Column holding each bank row's parsed signed
                amount (emitted by :class:`BankReconciliation`); summed per reference.
                Defaults to "bank_signed_amount".
            matched_ref_column (str): Column holding the matched ERP reference. Defaults
                to "matched_erp_ref".
            matched_total_column (str): Column holding the matched ERP total. Defaults to
                "matched_erp_total".
            reconciled_column (str): Reconciled (Y/N) column. Defaults to "reconciled".
            flag_column (str): Flag column. Defaults to "flag".
            decision_column (str): LLM/deterministic decision column. Defaults to
                "decision".
            rationale_column (str): Rationale column. Defaults to "rationale".
            amount_decimals (int): Decimal places the grouped totals are rounded to.
                Defaults to 2.
            summary_source (str): ``source`` for the appended summary packet. Defaults to
                "reconciliation_summary".
        """

        bank_source: str | None = None
        bank_packet_index: int = 0
        erp_source: str | None = None
        erp_packet_index: int = 1
        erp_ref_col: str = "reference"
        erp_signed_amount_column: str = "erp_signed_amount"
        bank_ref_col: str = "reference"
        signed_amount_column: str = "bank_signed_amount"
        matched_ref_column: str = "matched_erp_ref"
        matched_total_column: str = "matched_erp_total"
        reconciled_column: str = "reconciled"
        flag_column: str = "flag"
        decision_column: str = "decision"
        rationale_column: str = "rationale"
        amount_decimals: int = 2
        summary_source: str = "reconciliation_summary"

    @staticmethod
    def _as_pandas(packet: DataFramePacket) -> pd.DataFrame:
        """Return the packet content as a pandas DataFrame (converting from polars)."""
        if packet.dataframe_type == "polars":
            return packet.content.to_pandas()
        return packet.content

    @staticmethod
    def _first_nonempty(group: pd.DataFrame, column: str) -> object:
        """First non-blank value in a group's column (or "" when absent/all blank)."""
        if column not in group.columns:
            return ""
        for value in group[column]:
            if pd.notna(value) and str(value).strip():
                return value
        return ""

    @staticmethod
    def _format_breakdown(amounts: list[float], decimals: int) -> str:
        """Render line amounts as ``a + b + c = total``, or "" for fewer than two lines.

        A single-line side adds no information beyond the grouped total column, so it is
        left blank; a non-empty breakdown therefore flags the 1:many rows a reviewer
        should look at.
        """
        values = [a for a in amounts if pd.notna(a)]
        if len(values) < 2:
            return ""
        parts = " + ".join(f"{v:.{decimals}f}" for v in values)
        return f"{parts} = {sum(values):.{decimals}f}"

    def _erp_line_amounts(self, container: DataContainer) -> dict[str, list[float]]:
        """Map each (stripped) ERP reference to its list of parsed signed line amounts.

        Returns an empty map when the ERP packet or its signed-amount column is absent,
        so the ERP breakdown degrades to blank rather than failing.
        """
        atts = self.attributes
        erp_packet = select_packet(container, atts.erp_source, atts.erp_packet_index)
        erp_df = self._as_pandas(erp_packet)
        if (
            atts.erp_ref_col not in erp_df.columns
            or atts.erp_signed_amount_column not in erp_df.columns
        ):
            return {}
        refs = erp_df[atts.erp_ref_col].astype(str).str.strip()
        amounts = pd.to_numeric(erp_df[atts.erp_signed_amount_column], errors="coerce")
        line_amounts: dict[str, list[float]] = {}
        for ref, amount in zip(refs, amounts):
            line_amounts.setdefault(ref, []).append(amount)
        return line_amounts

    def execute(self, container: DataContainer) -> DataContainer:
        """Build the condensed summary table and append it as a DataFramePacket.

        Args:
            container (DataContainer): Container holding the resolved bank table.

        Returns:
            DataContainer: The container with the one-row-per-reference summary packet
            appended.
        """
        atts = self.attributes
        bank_packet = select_packet(container, atts.bank_source, atts.bank_packet_index)
        bank_df = self._as_pandas(bank_packet)
        erp_line_amounts = self._erp_line_amounts(container)

        records = []
        for ref, group in bank_df.groupby(atts.bank_ref_col, sort=False):
            first = group.iloc[0]
            erp_ref = first[atts.matched_ref_column]
            erp_total = first[atts.matched_total_column]
            flag = str(first[atts.flag_column]).strip() if pd.notna(first[atts.flag_column]) else ""
            erp_lines = erp_line_amounts.get(str(erp_ref).strip(), []) if pd.notna(erp_ref) else []

            records.append(
                {
                    "Bank Reference": ref,
                    "ERP Reference": erp_ref if pd.notna(erp_ref) else "",
                    "Bank Amount": round(
                        group[atts.signed_amount_column].sum(), atts.amount_decimals
                    ),
                    "Bank Breakdown": self._format_breakdown(
                        group[atts.signed_amount_column].tolist(), atts.amount_decimals
                    ),
                    "ERP Amount": round(erp_total, atts.amount_decimals)
                    if pd.notna(erp_total)
                    else None,
                    "ERP Breakdown": self._format_breakdown(erp_lines, atts.amount_decimals),
                    atts.reconciled_column: first[atts.reconciled_column],
                    atts.flag_column: flag or FLAG_RECONCILED,
                    atts.decision_column: self._first_nonempty(group, atts.decision_column),
                    atts.rationale_column: self._first_nonempty(group, atts.rationale_column),
                }
            )

        summary_df = pd.DataFrame.from_records(
            records,
            columns=[
                "Bank Reference",
                "ERP Reference",
                "Bank Amount",
                "Bank Breakdown",
                "ERP Amount",
                "ERP Breakdown",
                atts.reconciled_column,
                atts.flag_column,
                atts.decision_column,
                atts.rationale_column,
            ],
        ).astype(
            {
                "Bank Amount": "Float64",
                "ERP Amount": "Float64",
            }
        )

        container.data_frames.append(
            DataFramePacket(content=summary_df, source=atts.summary_source)
        )

        self.logger.info(
            "Built reconciliation summary table with {} reference row(s).",
            len(summary_df),
        )

        return container
