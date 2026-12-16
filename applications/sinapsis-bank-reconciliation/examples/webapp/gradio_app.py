"""Bank reconciliation web application using Gradio and Sinapsis agent."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import gradio as gr
import pandas as pd
from sinapsis.agent import Agent
from sinapsis.data_transport import DataContainer

from sinapsis_bank_reconciliation.helpers.reconciliation_flags import (
    FLAG_AMOUNT_MISMATCH,
    FLAG_MATCH_SUGGESTED,
    FLAG_NO_ERP_MATCH,
    FLAG_REVIEW_NEEDED,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Application configuration paths and environment variables.

    Attributes:
        project_root: Root directory of the project.
        inference_dir: Relative path to inference configurations.
        config_env: Environment variable for explicit agent config path.
        light_mode_env: Environment variable for light/heavy mode selection.
    """

    project_root: Path
    inference_dir: Path
    config_env: str = "AGENT_CONFIG_PATH"
    light_mode_env: str = "BANK_RECON_LIGHT"


@dataclass(frozen=True, slots=True)
class TemplateNames:
    """Template instance names used in the agent configuration.

    Attributes:
        bank_reader: Bank CSV reader template name.
        erp_reader: ERP CSV reader template name.
        exact_matcher: Exact matching template name.
        fuzzy_matcher: Fuzzy matching template name.
        reconcile: Reconciliation template name.
        case_builder: Case builder template name.
        resolver: Resolver template name.
        summary_table: Summary table template name.
    """

    bank_reader: str = "BankCSVReader"
    erp_reader: str = "ERPCSVReader"
    exact_matcher: str = "ExactMatcher"
    fuzzy_matcher: str = "FuzzyMatcher"
    reconcile: str = "Reconcile"
    case_builder: str = "CaseBuilder"
    resolver: str = "Resolver"
    summary_table: str = "SummaryTable"


@dataclass(frozen=True, slots=True)
class PacketSources:
    """Data packet source names produced by the agent.

    Attributes:
        bank: Source name for bank data packets.
        erp: Source name for ERP data packets.
        exact_matches: Source name for exact match results.
        fuzzy_matches: Source name for fuzzy match results.
        summary: Source name for reconciliation summary.
    """

    bank: str
    erp: str
    exact_matches: str = "exact_matches"
    fuzzy_matches: str = "fuzzy_matches"
    summary: str = "reconciliation_summary"


@dataclass(frozen=True, slots=True)
class ColumnMapping:
    """Column mapping configuration for reconciliation.

    Attributes:
        bank_ref: Bank reference column name.
        erp_ref: ERP reference column name.
        bank_amount: Bank amount column name.
        erp_amount: ERP amount column name.
        bank_debit: Bank debit column name (optional).
        bank_credit: Bank credit column name (optional).
        erp_debit: ERP debit column name (optional).
        erp_credit: ERP credit column name (optional).
        amount_tolerance: Tolerance for amount matching.
    """

    bank_ref: str
    erp_ref: str
    bank_amount: str
    erp_amount: str
    bank_debit: str | None = None
    bank_credit: str | None = None
    erp_debit: str | None = None
    erp_credit: str | None = None
    amount_tolerance: float = 0.0


@dataclass(frozen=True, slots=True)
class ReconciliationStats:
    """Statistics from the reconciliation process.

    Attributes:
        bank_rows: Number of bank rows processed.
        erp_rows: Number of ERP rows processed.
        reconciled_exact: Number of exact reconciliations.
        reconciled_tolerance: Number reconciled within tolerance.
        accepted_fuzzy: Number of fuzzy matches accepted.
        amount_mismatches: Number of amount mismatches.
        no_erp_match: Number of rows without ERP match.
        needs_review: Number of rows needing human review.
    """

    bank_rows: str = "?"
    erp_rows: str = "?"
    reconciled_exact: int = 0
    reconciled_tolerance: int = 0
    accepted_fuzzy: int = 0
    amount_mismatches: int = 0
    no_erp_match: int = 0
    needs_review: int = 0


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Complete reconciliation result.

    Attributes:
        summary_table: Summary table dataframe.
        bank_data: Bank data dataframe.
        erp_data: ERP data dataframe.
        exact_matches: Exact match results dataframe.
        fuzzy_matches: Fuzzy match results dataframe.
        summary_markdown: Summary markdown text.
        llm_markdown: LLM recommendation markdown text.
        bank_csv_path: Path to bank CSV export.
        erp_csv_path: Path to ERP CSV export.
    """

    summary_table: pd.DataFrame | None
    bank_data: pd.DataFrame | None
    erp_data: pd.DataFrame | None
    exact_matches: pd.DataFrame | None
    fuzzy_matches: pd.DataFrame | None
    summary_markdown: str
    llm_markdown: str
    bank_csv_path: str | None
    erp_csv_path: str | None


def resolve_config(config: AppConfig) -> Path:
    """Resolve the agent configuration path.

    Determines the configuration path based on environment variables, with
    fallback to the default local configuration.

    Args:
        config: Application configuration.

    Returns:
        Resolved path to the agent configuration file.
    """
    if explicit_path := os.environ.get(config.config_env):
        return config.project_root / explicit_path

    if (light_mode := os.environ.get(config.light_mode_env)) is not None:
        size = "light" if light_mode == "1" else "heavy"
        return config.project_root / config.inference_dir / f"bank_reconciliation_{size}.yaml"

    return config.project_root / config.inference_dir / "bank_reconciliation_local.yaml"


def create_app_config() -> AppConfig:
    """Create application configuration from project root.

    Returns:
        Application configuration instance.
    """
    project_root = Path(__file__).resolve().parents[2]
    return AppConfig(
        project_root=project_root,
        inference_dir=Path("examples/inference"),
    )


def create_template_names() -> TemplateNames:
    """Create template names configuration.

    Returns:
        Template names instance.
    """
    return TemplateNames()


def create_packet_sources(template_names: TemplateNames) -> PacketSources:
    """Create packet sources configuration based on template names.

    Args:
        template_names: Template names configuration.

    Returns:
        Packet sources instance.
    """
    return PacketSources(
        bank=f"{template_names.bank_reader}_x_dataset",
        erp=f"{template_names.erp_reader}_x_dataset",
    )


def clean_column_name(value: str | None) -> str | None:
    """Clean a column name by stripping whitespace and treating blanks as None.

    Args:
        value: Column name to clean.

    Returns:
        Cleaned column name or None if blank.
    """
    cleaned = (value or "").strip()
    return cleaned or None


def ensure_csv(file_path: str) -> str:
    """Ensure the file is in CSV format, converting from Excel if necessary.

    Args:
        file_path: Path to the input file.

    Returns:
        Path to a CSV file.

    Raises:
        gr.Error: If Excel file cannot be read.
    """
    excel_extensions = (".xlsx", ".xls")

    if not file_path.lower().endswith(excel_extensions):
        return file_path

    try:
        df = pd.read_excel(file_path)
    except ImportError as err:
        raise gr.Error(
            f"Could not read the Excel file ({err}). Please upload a .xlsx or .csv instead."
        ) from err

    temp_dir = tempfile.mkdtemp(prefix="bank_recon_xlsx_")
    csv_name = f"{Path(file_path).stem}.csv"
    csv_path = Path(temp_dir) / csv_name

    df.to_csv(csv_path, index=False)
    return str(csv_path)


def write_dataframe_to_csv(df: pd.DataFrame | None, filename: str) -> str | None:
    """Write a dataframe to a temporary CSV file.

    Args:
        df: Dataframe to write.
        filename: Name for the CSV file.

    Returns:
        Path to the written CSV file, or None if dataframe is None.
    """
    if df is None:
        return None

    temp_dir = tempfile.mkdtemp(prefix="bank_recon_")
    csv_path = Path(temp_dir) / filename

    df.to_csv(csv_path, index=False)
    return str(csv_path)


def extract_packet(container: DataContainer, source: str) -> pd.DataFrame | None:
    """Extract a dataframe packet from the container by source name.

    Args:
        container: Data container to extract from.
        source: Source name of the packet.

    Returns:
        Dataframe content or None if not found.
    """
    for packet in container.data_frames:
        if packet.source == source:
            return packet.content
    return None


def configure_agent(
    agent: Agent,
    template_names: TemplateNames,
    packet_sources: PacketSources,
    column_mapping: ColumnMapping,
    bank_path: str,
    erp_path: str,
) -> None:
    """Configure the agent with file paths and column mappings.

    Args:
        agent: Agent instance to configure.
        template_names: Template names configuration.
        packet_sources: Packet sources configuration.
        column_mapping: Column mapping configuration.
        bank_path: Path to bank CSV file.
        erp_path: Path to ERP CSV file.
    """
    # Configure bank reader
    agent.update_template_attribute(template_names.bank_reader, "root_dir", Path(bank_path).parent)
    agent.update_template_attribute(template_names.bank_reader, "path_to_csv", Path(bank_path).name)
    agent.reset_state(template_names.bank_reader)

    # Configure ERP reader
    agent.update_template_attribute(template_names.erp_reader, "root_dir", Path(erp_path).parent)
    agent.update_template_attribute(template_names.erp_reader, "path_to_csv", Path(erp_path).name)
    agent.reset_state(template_names.erp_reader)

    # Configure matchers
    for matcher in (template_names.exact_matcher, template_names.fuzzy_matcher):
        agent.update_template_attribute(matcher, "from_column", column_mapping.bank_ref)
        agent.update_template_attribute(matcher, "to_column", column_mapping.erp_ref)

    # Configure reconciliation template
    agent.update_template_attribute(template_names.reconcile, "bank_ref_col", column_mapping.bank_ref)
    agent.update_template_attribute(template_names.reconcile, "erp_ref_col", column_mapping.erp_ref)
    agent.update_template_attribute(template_names.reconcile, "bank_amount_col", column_mapping.bank_amount)
    agent.update_template_attribute(template_names.reconcile, "erp_amount_col", column_mapping.erp_amount)

    # Configure optional debit/credit columns
    agent.update_template_attribute(template_names.reconcile, "bank_debit_col", column_mapping.bank_debit)
    agent.update_template_attribute(template_names.reconcile, "bank_credit_col", column_mapping.bank_credit)
    agent.update_template_attribute(template_names.reconcile, "erp_debit_col", column_mapping.erp_debit)
    agent.update_template_attribute(template_names.reconcile, "erp_credit_col", column_mapping.erp_credit)
    agent.update_template_attribute(template_names.reconcile, "amount_tolerance", column_mapping.amount_tolerance)

    # Configure case builder and resolver
    agent.update_template_attribute(template_names.case_builder, "bank_ref_col", column_mapping.bank_ref)
    agent.update_template_attribute(template_names.resolver, "erp_ref_col", column_mapping.erp_ref)

    # Configure summary table
    agent.update_template_attribute(template_names.summary_table, "bank_ref_col", column_mapping.bank_ref)
    agent.update_template_attribute(template_names.summary_table, "erp_ref_col", column_mapping.erp_ref)


def build_summary_markdown(stats: ReconciliationStats) -> str:
    """Build markdown summary from reconciliation statistics.

    Args:
        stats: Reconciliation statistics.

    Returns:
        Formatted markdown summary.
    """
    return (
        "## Reconciliation summary (deterministic stage)\n\n"
        f"**Bank rows:** {stats.bank_rows} | "
        f"**ERP rows:** {stats.erp_rows} | "
        f"**Reconciled (exact):** {stats.reconciled_exact} | "
        f"**Reconciled (within tolerance):** {stats.reconciled_tolerance} | "
        f"**Accepted (fuzzy, same doc):** {stats.accepted_fuzzy} | "
        f"**Amount mismatches:** {stats.amount_mismatches} | "
        f"**No ERP match:** {stats.no_erp_match} | "
        f"**Needs human:** {stats.needs_review}"
    )


def build_llm_markdown(
    recommendation: str,
    num_cases: int,
    final_flags: dict[str, int],
) -> str:
    """Build markdown summary for LLM recommendation.

    Args:
        recommendation: LLM recommendation text.
        num_cases: Number of LLM cases.
        final_flags: Dictionary of final flag counts.

    Returns:
        Formatted markdown summary.
    """
    return (
        f"## LLM recommendation\n\n{recommendation}\n\n"
        f"**LLM cases:** {num_cases} | **Final flags** — "
        f"Match suggested: {final_flags.get(FLAG_MATCH_SUGGESTED, 0)} | "
        f"Amount mismatch: {final_flags.get(FLAG_AMOUNT_MISMATCH, 0)} | "
        f"No ERP match: {final_flags.get(FLAG_NO_ERP_MATCH, 0)} | "
        f"Review needed: {final_flags.get(FLAG_REVIEW_NEEDED, 0)}"
    )


def extract_reconciliation_stats(
    container: DataContainer,
    template_names: TemplateNames,
) -> ReconciliationStats:
    """Extract reconciliation statistics from the container.

    Args:
        container: Data container with results.
        template_names: Template names configuration.

    Returns:
        Reconciliation statistics.
    """
    stats = container.generic_data.get(template_names.reconcile, {})
    reconciled_total = stats.get("reconciled_bank_rows", 0)
    with_tolerance = stats.get("reconciled_with_tolerance", 0)

    return ReconciliationStats(
        bank_rows=stats.get("bank_rows", "?"),
        erp_rows=stats.get("erp_rows", "?"),
        reconciled_exact=reconciled_total - with_tolerance,
        reconciled_tolerance=with_tolerance,
        accepted_fuzzy=stats.get("accepted", 0),
        amount_mismatches=stats.get("amount_mismatches", 0),
        no_erp_match=stats.get("no_erp_match", 0),
        needs_review=stats.get("needs_review", 0),
    )


def reconcile(
    bank_file: str | None,
    erp_file: str | None,
    bank_ref_col: str,
    erp_ref_col: str,
    bank_amount_col: str,
    erp_amount_col: str,
    bank_debit_col: str,
    bank_credit_col: str,
    erp_debit_col: str,
    erp_credit_col: str,
    amount_tolerance: float,
    agent: Agent,
    template_names: TemplateNames,
    packet_sources: PacketSources,
) -> ReconciliationResult:
    """Perform bank reconciliation.

    Args:
        bank_file: Path to bank statement file.
        erp_file: Path to ERP file.
        bank_ref_col: Bank reference column name.
        erp_ref_col: ERP reference column name.
        bank_amount_col: Bank amount column name.
        erp_amount_col: ERP amount column name.
        bank_debit_col: Bank debit column name (optional).
        bank_credit_col: Bank credit column name (optional).
        erp_debit_col: ERP debit column name (optional).
        erp_credit_col: ERP credit column name (optional).
        amount_tolerance: Tolerance for amount matching.
        agent: Configured agent instance.
        template_names: Template names configuration.
        packet_sources: Packet sources configuration.

    Returns:
        Reconciliation result containing all output data.

    Raises:
        gr.Error: If required files are missing.
    """
    if bank_file is None or erp_file is None:
        raise gr.Error("Both bank and ERP files are required.")

    bank_path = ensure_csv(bank_file)
    erp_path = ensure_csv(erp_file)

    column_mapping = ColumnMapping(
        bank_ref=bank_ref_col,
        erp_ref=erp_ref_col,
        bank_amount=bank_amount_col,
        erp_amount=erp_amount_col,
        bank_debit=clean_column_name(bank_debit_col),
        bank_credit=clean_column_name(bank_credit_col),
        erp_debit=clean_column_name(erp_debit_col),
        erp_credit=clean_column_name(erp_credit_col),
        amount_tolerance=float(amount_tolerance or 0.0),
    )

    configure_agent(
        agent=agent,
        template_names=template_names,
        packet_sources=packet_sources,
        column_mapping=column_mapping,
        bank_path=bank_path,
        erp_path=erp_path,
    )

    container = agent(DataContainer())

    bank_data = extract_packet(container, packet_sources.bank)
    erp_data = extract_packet(container, packet_sources.erp)
    exact_matches = extract_packet(container, packet_sources.exact_matches)
    fuzzy_matches = extract_packet(container, packet_sources.fuzzy_matches)
    summary_table = extract_packet(container, packet_sources.summary)

    stats = extract_reconciliation_stats(container, template_names)
    summary_markdown = build_summary_markdown(stats)

    num_cases = container.generic_data.get(template_names.case_builder, {}).get("num_cases", 0)
    resolved = container.generic_data.get(template_names.resolver, {})
    recommendation = resolved.get("recommendation", "")
    final_flags = resolved.get("final_flags", {})

    llm_markdown = build_llm_markdown(recommendation, num_cases, final_flags)

    bank_csv_path = write_dataframe_to_csv(bank_data, "bank_reconciled.csv")
    erp_csv_path = write_dataframe_to_csv(erp_data, "erp_reconciled.csv")

    return ReconciliationResult(
        summary_table=summary_table,
        bank_data=bank_data,
        erp_data=erp_data,
        exact_matches=exact_matches,
        fuzzy_matches=fuzzy_matches,
        summary_markdown=summary_markdown,
        llm_markdown=llm_markdown,
        bank_csv_path=bank_csv_path,
        erp_csv_path=erp_csv_path,
    )


def create_ui(
    agent: Agent,
    template_names: TemplateNames,
    packet_sources: PacketSources,
) -> gr.Blocks:
    """Create the Gradio user interface.

    Args:
        agent: Configured agent instance.
        template_names: Template names configuration.
        packet_sources: Packet sources configuration.

    Returns:
        Gradio Blocks interface.
    """
    with gr.Blocks(theme=gr.themes.Soft(), title="Bank Reconciliation") as demo:
        gr.Markdown("# Bank Reconciliation")
        gr.Markdown(
            "Upload the bank statement and ERP files and name their **reference** and **amount** columns. "
            "A single Sinapsis agent (exact match → RapidFuzz fuzzy match → reconciliation → LLM adjudication "
            "→ flag resolution) auto-reconciles the exact reference matches whose amounts agree, settles the "
            "clear-cut fuzzy cases deterministically, and asks an LLM judge to decide the genuinely "
            "ambiguous ones. Each verdict is combined with the deterministic amount check to resolve every case "
            "to `MATCH_SUGGESTED`, `AMOUNT_MISMATCH`, `NO_ERP_MATCH` or `REVIEW_NEEDED`."
        )

        gr.Markdown(
            "**Amounts:** set a single signed *amount* column, **or** fill the *debit* and "
            "*credit* columns to merge a split ledger into one signed amount (`debit - credit`). "
            "When both debit and credit are set, the single amount column is ignored for that side."
        )

        with gr.Row():
            with gr.Column():
                bank_in = gr.File(
                    label="Bank statement (CSV / XLSX)",
                    file_types=[".csv", ".xlsx", ".xls"],
                )
                bank_ref_col = gr.Textbox(label="Bank reference column", value="Reference1")
                bank_amount_col = gr.Textbox(label="Bank amount column", value="Amount")
                with gr.Row():
                    bank_debit_col = gr.Textbox(label="Bank debit column (optional)", value="")
                    bank_credit_col = gr.Textbox(label="Bank credit column (optional)", value="")
            with gr.Column():
                erp_in = gr.File(
                    label="ERP rows (CSV / XLSX)",
                    file_types=[".csv", ".xlsx", ".xls"],
                )
                erp_ref_col = gr.Textbox(label="ERP reference (Doc Number) column", value="Reference1")
                erp_amount_col = gr.Textbox(label="ERP amount column", value="")
                with gr.Row():
                    erp_debit_col = gr.Textbox(label="ERP debit column (optional)", value="Debits")
                    erp_credit_col = gr.Textbox(label="ERP credit column (optional)", value="Credits")

        amount_tolerance = gr.Number(
            label=(
                "Amount tolerance (reconcile when the grouped bank/ERP totals differ by at most this; "
                "a non-zero match is flagged RECONCILED_WITH_TOLERANCE)"
            ),
            value=0.0,
            minimum=0.0,
        )
        run_btn = gr.Button("Run reconciliation", variant="primary")

        summary_out = gr.Markdown()
        llm_out = gr.Markdown()

        summary_tbl = gr.Dataframe(
            label="Reconciliation summary (one row per bank reference)",
            interactive=False,
            wrap=True,
        )

        with gr.Row():
            bank_csv_out = gr.File(label="Download bank result (CSV)", interactive=False)
            erp_csv_out = gr.File(label="Download ERP result (CSV)", interactive=False)

        with gr.Accordion("Full detail tables (all rows & columns)", open=False):
            bank_out = gr.Dataframe(
                label="Bank rows (reconciled + LLM verdict)",
                interactive=False,
                wrap=True,
            )
            erp_out = gr.Dataframe(
                label="ERP rows (reconciled)",
                interactive=False,
                wrap=True,
            )

        with gr.Accordion("Match candidates (from the agent)", open=False):
            exact_out = gr.Dataframe(label="Exact matches", interactive=False, wrap=True)
            fuzzy_out = gr.Dataframe(label="Fuzzy matches", interactive=False, wrap=True)

        def on_reconcile_click(*args) -> tuple:
            """Handle reconciliation button click.

            Returns:
                Tuple of all output components.
            """
            result = reconcile(*args, agent=agent, template_names=template_names, packet_sources=packet_sources)
            return (
                result.summary_table,
                result.bank_data,
                result.erp_data,
                result.exact_matches,
                result.fuzzy_matches,
                result.summary_markdown,
                result.llm_markdown,
                result.bank_csv_path,
                result.erp_csv_path,
            )

        run_btn.click(
            fn=on_reconcile_click,
            inputs=[
                bank_in,
                erp_in,
                bank_ref_col,
                erp_ref_col,
                bank_amount_col,
                erp_amount_col,
                bank_debit_col,
                bank_credit_col,
                erp_debit_col,
                erp_credit_col,
                amount_tolerance,
            ],
            outputs=[
                summary_tbl,
                bank_out,
                erp_out,
                exact_out,
                fuzzy_out,
                summary_out,
                llm_out,
                bank_csv_out,
                erp_csv_out,
            ],
        )

    return demo


def main() -> None:
    """Main entry point for the application."""
    app_config = create_app_config()
    template_names = create_template_names()
    packet_sources = create_packet_sources(template_names)

    config_path = resolve_config(app_config)

    os.chdir(app_config.project_root)
    agent = Agent(agent_definition=str(config_path))

    demo = create_ui(agent, template_names, packet_sources)

    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
