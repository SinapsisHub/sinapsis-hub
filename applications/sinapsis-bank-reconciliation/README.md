<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
sinapsis-bank-reconciliation
<br>
</h1>

<h3 align="center">Sinapsis templates for bank/ERP reconciliation and LLM adjudication of fuzzy reference matches<</h3>


<p align="center">
<a href="#installation">🐍 Installation</a> •
<a href="#templates">🚀 Templates</a> •
<a href="#example">📚 Usage</a> •
<a href="#license">🔍 License</a>
</p>

This package provides the use-case-specific Sinapsis templates for reconciling a bank
statement against an ERP/accounting export. It consumes the reference-match output
produced upstream by a matching pipeline (e.g. `sinapsis-polyfuzz`'s `ExactMatch` and
pair matchers) and turns it into a settled, flagged reconciliation — escalating only the
genuinely ambiguous fuzzy cases to an LLM adjudicator.

<h2 id="installation">🐍 Installation</h2>

Install using your package manager of choice. We encourage the use of `uv`

Example with `uv`:

```bash
  uv pip install sinapsis-bank-reconciliation
```

or with raw `pip`:

```bash
  pip install sinapsis-bank-reconciliation
```

<h2 id="templates">🚀 Templates</h2>

| Template | Purpose |
| --- | --- |
| `BankReconciliation` | Groups rows by matched reference, compares amounts, and deterministically settles the clear-cut fuzzy cases via `classify_identity`, emitting reconciliation flags. |
| `AdjudicationCaseBuilder` | Turns the residual `needs_human` fuzzy cases into prompts for an LLM judge that decides document identity. |
| `AdjudicationResolver` | Resolves the final flags from the judge's verdicts (mirroring bank-side flags onto matched ERP rows). |
| `ReconciliationSummaryTable` | Emits a condensed, human-readable summary table of the reconciled result. |

<h2 id="example">📚 Usage</h2>

From the application directory, run `sinx-infra launch`. From the Hub
root use `sinx-infra launch bank-reconciliation`. The local variant starts a
separate llama-server with Qwen2.5 3B. Select `inplace` for embedded inference.
The optional `openai` variant sends adjudication prompts to OpenAI and requires
OPENAI_API_KEY. Use synthetic data for testing.

Submit two DataFrames in a single DataContainer, bank first and ERP second.
Use JSON rows or Arrow IPC in any compatible client. For a quick check use

1. Bank rows
   ```json
   [{"reference":"POC421","amount":159.0},{"reference":"KML029","amount":150.0},{"reference":"ORPH777","amount":99.0}]
   ```
2. ERP rows
   ```json
   [{"doc_number":"POC421","amount":159.0},{"doc_number":"KML029","amount":75.0},{"doc_number":"KML029","amount":75.0}]
   ```

Expect POC421 and KML029 to reconcile and ORPH777 to remain unmatched.
Inspect the reconciliation_summary packet. Empty jobs do not load samples.
The CSV files under examples/artifacts illustrate larger inputs. Convert
them to DataFrames before submission. Keep reference fields as strings.

The [legacy webapp](examples/webapp/README.md) retains separate file-reader
graphs and an optional legacy-gradio extra.

Below is a minimal example wiring the four templates this package provides. The upstream
CSV reading and reference matching come from other Sinapsis packages (`sinapsis-data-readers`
and `sinapsis-polyfuzz`); the values are placeholders — adapt the sources, column names and
the LLM template to your data.

```yaml
agent:
  name: bank_reconciliation
  description: Reconcile a bank statement against an ERP export, escalating ambiguous fuzzy matches to an LLM judge.

templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}

  # --- Upstream: read both sources, then produce exact + fuzzy reference matches ---
  - template_name: BankCSVReader
    class_name: CSVDatasetReader
    template_input: InputTemplate
    attributes:
      root_dir: "examples/artifacts"
      path_to_csv: "sample_bank.csv"

  - template_name: ERPCSVReader
    class_name: CSVDatasetReader
    template_input: BankCSVReader
    attributes:
      root_dir: "examples/artifacts"
      path_to_csv: "sample_erp.csv"

  - template_name: ExactMatcher
    class_name: ExactMatch
    template_input: ERPCSVReader
    attributes:
      from_source: "BankCSVReader_x_dataset"
      from_column: "Reference1"
      to_source: "ERPCSVReader_x_dataset"
      to_column: "Reference1"
      exact_matches_source: "exact_matches"
      no_exact_matches_source: "no_exact_matches"

  - template_name: FuzzyMatcher
    class_name: RapidFuzzPairWrapper
    template_input: ExactMatcher
    attributes:
      from_source: "no_exact_matches"
      from_column: "Reference1"
      to_source: "ERPCSVReader_x_dataset"
      to_column: "Reference1"
      matches_source: "fuzzy_matches"
      min_similarity: 0.8

  - template_name: Reconcile
    class_name: BankReconciliation
    template_input: FuzzyMatcher
    attributes:
      bank_source: "BankCSVReader_x_dataset"
      erp_source: "ERPCSVReader_x_dataset"
      bank_ref_col: "Reference1"
      bank_amount_col: "Amount"
      erp_ref_col: "Reference1"
      erp_debit_col: "Debits"
      erp_credit_col: "Credits"
      match_min_similarity: 1.0
      resolve_identity: true
      overwrite: true

  - template_name: CaseBuilder
    class_name: AdjudicationCaseBuilder
    template_input: Reconcile
    attributes:
      bank_source: "BankCSVReader_x_dataset"
      bank_ref_col: "Reference1"
      prompt_path: "examples/inference/adjudication_prompt.txt"

  - template_name: Judge
    class_name: LLaMACPPTextCompletion
    template_input: CaseBuilder
    attributes:
      init_args:
        llm_model_name: bartowski/Qwen2.5-3B-Instruct-GGUF
        llm_model_file: Qwen2.5-3B-Instruct-Q4_K_M.gguf
      completion_args:
        temperature: 0.1
        response_format:
          type: json_object

  - template_name: Resolver
    class_name: AdjudicationResolver
    template_input: Judge
    attributes:
      bank_source: "BankCSVReader_x_dataset"
      erp_source: "ERPCSVReader_x_dataset"
      erp_ref_col: "Reference1"

  - template_name: SummaryTable
    class_name: ReconciliationSummaryTable
    template_input: Resolver
    attributes:
      bank_source: "BankCSVReader_x_dataset"
      bank_ref_col: "Reference1"
      summary_source: "reconciliation_summary"
```
## Documentation and resources

- [Sinapsis documentation](https://docs.sinapsis.tech/)
- [Tutorials and examples](https://docs.sinapsis.tech/docs/latest/tutorials)
- [Sinapsis website](https://sinapsis.tech/)

## License

Sinapsis open-source components are available under your choice of the  [MIT License](LICENSE-MIT); or the [Apache License 2.0](LICENSE-APACHE) unless otherwise noted.
