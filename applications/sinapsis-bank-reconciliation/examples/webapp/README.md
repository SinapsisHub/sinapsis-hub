# Bank Reconciliation — Exception Matching (POC)

Sinapsis-based demo that reconciles bank-statement rows against ERP rows, handling the **exception cases** a naive 1:1 match misses (whitespace/separator drift like `MIS 555` vs `MIS555`, zero-padding like `INV0042` vs `INV42`, 1:many / many:1 amount groupings), then asks an LLM to adjudicate the genuinely ambiguous fuzzy candidates. The deterministic step **auto-reconciles only exact reference matches whose amounts agree** and settles the clear-cut fuzzy cases in code; the residual ambiguous fuzzy matches are judged by an LLM, whose verdict is combined with the deterministic amount check to settle each case.

It runs as a **single Sinapsis agent** (the selected YAML in `examples/inference/`) that chains the whole flow — deterministic matching + reconciliation, LLM adjudication of the residual cases, and flag resolution — into one pipeline:

`InputTemplate → BankCSVReader → ERPCSVReader → ExactMatcher → FuzzyMatcher → Reconcile → CaseBuilder → LLM judge → Resolver → SummaryTable`

The Gradio webapp only collects the file paths and column names, pushes them into the agent via `update_template_attribute`, runs the agent **once**, and renders everything read back from the output `DataContainer` (packets + `generic_data`). Building the agent loads the GGUF judge model once at startup.

## Reconciliation stage (deterministic)

`BankCSVReader → ERPCSVReader → ExactMatcher → FuzzyMatcher → Reconcile`

- **CSVDatasetReader** (`sinapsis-data-readers`) — loads each CSV as a `DataFramePacket` (`source = "<name>_x_dataset"`).
- **ExactMatch** (`sinapsis-polyfuzz`) — splits bank references into exact Doc Number matches (an `exact_matches` packet) and a non-exact residual (`no_exact_matches`).
- **RapidFuzzPairWrapper** (`sinapsis-polyfuzz`) — fuzzy-matches *only* the residual against the ERP Doc Numbers (`fuzzy_matches` packet), with a `min_similarity` floor. RapidFuzz is used because, unlike n-gram TF-IDF, it does not rank a single-character substitution (`KML029`→`KML028`) above a formatting variant (`KML029`→`KML29`).
- **BankReconciliation** (`sinapsis-polyfuzz`) — concatenates all matches packets, groups bank rows by matched reference and compares amounts.

A reference match counts as **confident** only when it is **exact** (`match_min_similarity = 1.0`, so exact matches at similarity 1.0 qualify and every fuzzy match does not). Each matched reference becomes a group:

- **1:1** — bank `POC421` ($159) ↔ ERP `POC421` ($159) → `reconciled = Y`, `flag = RECONCILED`.
- **1:many** — bank `KML029` ($150) ↔ three ERP `KML029` rows ($75 + $25 + $50) → `reconciled = Y`, `flag = RECONCILED`.
- **Confident amount mismatch** — an **exact** reference match whose grouped amounts differ (e.g. `REV777` $250 ↔ `REV777` −$250) → `reconciled = N`, `flag = AMOUNT_MISMATCH`. Settled deterministically; not sent to the LLM.
- **Fuzzy candidate** — a below-threshold (non-exact) candidate, **whether or not its amounts agree** → `reconciled = N`, with an `amounts_agree` flag recorded on the row. With `resolve_identity` on, the clear-cut cases are settled deterministically (normalizing away whitespace/separators/casing/leading zeros); only the genuinely ambiguous residue stays `flag = REVIEW_NEEDED` with `identity_verdict = needs_human` for the LLM to adjudicate (see the adjudication stage).
- **No match** — bank reference with no candidate at all → `reconciled = N`, `flag = NO_ERP_MATCH`.

A group reconciles (`reconciled = Y`) only when the reference match is exact **and** the summed bank and ERP amounts agree within `amount_tolerance` (set from the UI, default `0.0`) — covering 1:1, 1:many and many:1. An exact amount match is flagged `RECONCILED`; a match that agrees only within a non-zero tolerance band is still `reconciled = Y` but flagged `RECONCILED_WITH_TOLERANCE` so the reviewer can see it was not exact-to-the-cent.

## LLM adjudication stage

The **CaseBuilder** template (`AdjudicationCaseBuilder`) collects every still-`REVIEW_NEEDED` row whose identity the deterministic pre-filter could not settle (`identity_verdict = needs_human`) into a JSON list of self-contained cases — each with the bank reference, the candidate Doc Number, the fuzzy `similarity`, `exact_match` (always false) and the deterministic `amounts_agree` fact — and appends it as an `LLMConversationPacket` (with `examples/inference/adjudication_prompt.txt` as the system prompt). The confidently-reconciled rows, the deterministically-settled fuzzy cases, the exact-match `AMOUNT_MISMATCH` rows and the no-candidate `NO_ERP_MATCH` rows are already conclusive and are not sent. When no row needs the judge, no packet is appended and the judge receives no packet.

The model judges **document identity only** and returns structured output: a `verdicts` array (`approve` / `reject` / `needs_human`, confidence, one-line rationale per bank row) and a `summary` recommendation. The **Resolver** template (`AdjudicationResolver`) then resolves each fuzzy case's **final flag** from the verdict combined with the deterministic `amounts_agree` fact:

| LLM verdict | amounts agree | amounts disagree |
| --- | --- | --- |
| **approve** (same document) | `MATCH_SUGGESTED` | `AMOUNT_MISMATCH` |
| **reject** (different document) | `REVIEW_NEEDED` | `NO_ERP_MATCH` |
| **needs_human** | `REVIEW_NEEDED` | `REVIEW_NEEDED` |

`reconciled` stays `N` for every resolved fuzzy case — **only an exact reference match with agreeing amounts auto-reconciles to `Y`**. The verdict drives only the *flag*; the LLM never sets `reconciled`. The Resolver also mirrors each resolution onto the matched ERP rows (`NO_ERP_MATCH` → `NO_BANK_MATCH`) and writes the judge's recommendation plus the final flag counts to `generic_data`. Finally the **SummaryTable** template (`ReconciliationSummaryTable`) collapses the bank result into a condensed one-row-per-reference packet for the at-a-glance view.

With embedded inference the GGUF model is loaded when the agent is built. The endpoint variants instead connect to an independently running inference API. When a run has no ambiguous fuzzy cases, the judge is skipped and the deterministic result is returned unchanged.

## Installation and launch

From the project directory, provision the desired variant:

```bash
sinx-infra provision bank-reconciliation local
```

For this legacy UI, provision only and start the `llama-server` binary separately:

```bash
llama-server -hf bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M --alias bank-reconciliation --port 8080 -c 4096 -ngl 99
```

Use `-ngl 0` for CPU-only inference. If the binary is not on PATH, use the installation path reported by provisioning.

For manual Python installation and execution from a source checkout:

```bash
uv venv --python 3.13
uv pip install '.[legacy-gradio,endpoint]'
uv run --no-sync python examples/webapp/gradio_app.py
```

Open http://127.0.0.1:7860. The default agent uses the local endpoint at `http://127.0.0.1:8080/v1`.

For OpenAI, set `OPENAI_API_KEY` in your environment and select
`AGENT_CONFIG_PATH=examples/inference/bank_reconciliation_openai.yaml` before launching the app.
For embedded inference, install `.[legacy-gradio,inplace]` instead and set
`AGENT_CONFIG_PATH=examples/inference/bank_reconciliation_light.yaml` (or the heavy YAML).
The legacy `BANK_RECON_LIGHT` environment variable still selects light/heavy embedded inference when set explicitly.

The existing `examples/webapp/compose_test.yaml` remains an NVIDIA embedded-inference deployment; it requires the `sinapsis-nvidia:base` image and NVIDIA Container Toolkit. From the project root:

```bash
docker compose -f examples/webapp/compose_test.yaml up --build
```

## Using the UI

1. Upload a **bank statement** file and set its **reference** and **amount** column names.
2. Upload an **ERP rows** file and set its **reference (Doc Number)** and **amount** column names.
3. Optionally set an **amount tolerance** — the max absolute difference between the grouped bank and ERP totals that still reconciles (default `0`, i.e. exact). A match that agrees only within a non-zero tolerance is flagged `RECONCILED_WITH_TOLERANCE`.
4. Click **Run reconciliation**.

For each side the amount can come either from a single signed **amount** column **or**, when a
ledger splits postings across two columns (the JDE layout), from a **debit** and a **credit**
column that the reconciler merges into one signed amount (`debit - credit`). Fill the debit and
credit fields to use the split layout; when both are set the single amount column is ignored for
that side. Amounts are parsed robustly — thousands separators, currency symbols, and negatives
written as parentheses `(250.00)`, leading `-250.00` or the JDE trailing `250.00-`. A fully-blank
separator row (e.g. the empty line under a JDE export header) is dropped automatically. Excel
uploads (`.xlsx`) are accepted too — the first sheet is converted to CSV automatically.

The UI fields default to a JDE-style layout (a single trailing-minus `Amount` bank column and a
split `Debits`/`Credits` ERP ledger, both keyed on `Reference1`); point them at your own export's
column names. The bundled `sample_bank.csv` / `sample_erp.csv` pair uses single `amount` columns
(`reference` / `doc_number`) — set those column names and leave the debit/credit fields blank to
run it.

Only the reference and amount (or debit/credit) columns need to exist; all other columns are
preserved in the output.

Outputs:

- **Reconciliation summary (deterministic stage)** — counts of exact-reconciled / fuzzy-to-adjudicate / amount-mismatch / no-match rows.
- **Reconciliation summary table (one row per bank reference)** — the condensed at-a-glance result: bank reference, matched ERP reference, grouped **bank total** and **ERP total**, `reconciled`, `flag`, and the LLM `decision` / `rationale`. The full per-JE-line tables (all columns) are collapsed under "Full detail tables".
- **LLM recommendation** — the judge's plain-language summary plus the resolved breakdown (`MATCH_SUGGESTED` / `AMOUNT_MISMATCH` / `NO_ERP_MATCH` / still-`REVIEW_NEEDED`).
- **Bank rows (reconciled + LLM verdict)** — the bank table plus `matched_erp_ref`, `matched_erp_total`, `amounts_agree`, `bank_signed_amount`, `identity_verdict`, `reconciled` (`Y` / `N`), the resolved `flag` (`RECONCILED` / `RECONCILED_WITH_TOLERANCE` / `MATCH_SUGGESTED` / `AMOUNT_MISMATCH` / `NO_ERP_MATCH` / `REVIEW_NEEDED`), and `decision` / `decision_source` / `confidence` / `rationale` on the fuzzy rows.
- **ERP rows (reconciled)** — the ERP table plus `matched_bank_total`, `reconciled` and `flag` (the resolved flag mirrored from the bank side, with `NO_ERP_MATCH` rendered as `NO_BANK_MATCH`).
- **Download bank/ERP result (CSV)** — the two annotated tables above written to CSV (`bank_reconciled.csv` / `erp_reconciled.csv`) for download.
- **Match candidates** (collapsible) — the `exact_matches` and `fuzzy_matches` packets produced by the agent.

Sample data (`examples/artifacts/sample_bank.csv`, `examples/artifacts/sample_erp.csv`) exercises every outcome: exact-reconciled (`POC421` 1:1, `KML029` 1:many, `FLT300` 1:many decimals, `CUR888` thousands-separator), exact amount mismatch (`REV777` sign reversal), no-match (`ORPH 777`), and fuzzy candidates for the LLM — `INV0042`→`INV42` (approve → `MATCH_SUGGESTED`), `INVOICE-2026-000123`→`…000124` and `PAY-8743-2026`→`PAY-8734-2026` (reject, amounts agree → `REVIEW_NEEDED`), and `MIS 555`→`MIS555` (approve, amounts disagree → `AMOUNT_MISMATCH`).

## Known limitations

- Each bank reference is matched to a single best ERP reference; many-to-many reference graphs are out of scope for this POC.
- Reconciliation balances on amount only; date is not used (the LLM does see dates for context).
- The LLM verdict resolves the *flag* but never sets `reconciled = Y`; only exact reference matches with agreeing amounts auto-reconcile, so every fuzzy/mismatch row still requires a human.
- Database integration (writing matches back to a system of record, reading directly from JDE) is deferred.
