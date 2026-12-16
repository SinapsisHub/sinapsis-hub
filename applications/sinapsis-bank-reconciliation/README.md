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

<h3 align="center">Bank/ERP reconciliation with deterministic matching and LLM adjudication</h3>

<p align="center">
<a href="#quick-start">Quick start</a> •
<a href="#input-data">Input data</a> •
<a href="#results">Results</a> •
<a href="#templates">Templates</a> •
<a href="#local-development">Development</a> •
<a href="#troubleshooting">Troubleshooting</a> •
<a href="#license">License</a>
</p>

Reconcile bank statements against ERP/accounting exports using a single Sinapsis
agent. Exact reference matches are checked against grouped amounts, fuzzy
references are classified deterministically where possible, and only cases
that remain ambiguous are escalated to an LLM.

The agent runs locally. [Sinapsis Studio](https://studio.sinapsis.tech/studio)
provides a client for composing input DataContainers and inspecting results.
The same agent can be called from an SDK without using Studio.

## Quick start

Install [sinapsis-infra](../../tools/dev/sinapsis-infra/README.md) using uv:

```bash
uv tool install --python 3.13 sinapsis-infra
```

From the Hub checkout, launch the default example:

```bash
LLM_API_KEY="local" OPENAI_API_KEY="local" sinx-infra launch bank-reconciliation
```
Infra provisions the required Python environment or Docker images, selects
compatible hardware-specific dependencies, starts the API and inference
services, and registers the agent. The first launch may download a model and
take longer than subsequent launches.

When the agent is ready:

1. Open [Sinapsis Studio](https://studio.sinapsis.tech/studio).
2. Select **Local** and connect using the API URL reported by the launcher
   (including its API path) and the access token copied to your clipboard. If
   clipboard access is unavailable, use the private token file reported by infra.
3. Select the bank reconciliation agent.
4. Add the bank and ERP DataFrames to the **same** input DataContainer, in that
   order, as described below.
5. Run the agent and inspect the `reconciliation_summary` DataFrame packet.

No local UI, manually started model server or separate file-reader agent is
required.

### macOS and Safari

On macOS, prefer the native venv backend for Metal acceleration. If the demo is
not already running, start it with:

```bash
export LLM_API_KEY="local" OPENAI_API_KEY="local"
sinx-infra launch bank-reconciliation --backend venv --detach
sinx-infra ps
```

Safari can block requests from the hosted HTTPS Studio to the local HTTP API.
If the normal Local connection works, no proxy is needed. Otherwise use
[Caddy](https://caddyserver.com/docs/install) to provide HTTPS on the same
machine:

1. Install Caddy (with [Homebrew](https://formulae.brew.sh/formula/caddy)):

   ```bash
   brew install caddy
   ```

2. In a terminal, enter the actual HTTP API port shown by `sinx-infra ps`.
   Infra allocates this port dynamically; do not assume it is the same on
   every launch. Use an unused port for HTTPS (8443 in this example).

   ```bash
   printf 'Sinapsis API port: '
   read -r SINX_LOCAL_API_PORT
   export SINX_LOCAL_API_PORT
   export SINX_HTTPS_PORT=8443

   curl -i "http://127.0.0.1:$SINX_LOCAL_API_PORT/api/v1/health"
   ```

   A `401 Unauthorized` response mentioning the local access token is expected
   from this unauthenticated probe and confirms that the API is reachable.
   If the connection is refused, check the runtime and port before proceeding.

3. Create a configuration directory outside the repository:

   ```bash
   mkdir -p ~/.config/sinapsis
   nano ~/.config/sinapsis/Caddyfile.local
   ```

   Save the following configuration in that file. It can be reused for other
   Sinapsis demos; no port needs to be edited in the file itself.

   ```caddyfile
   {
       auto_https disable_redirects
   }

   https://127.0.0.1:{$SINX_HTTPS_PORT} {
       bind 127.0.0.1
       tls internal
       reverse_proxy 127.0.0.1:{$SINX_LOCAL_API_PORT}
   }
   ```

   Validate and start Caddy from the same terminal, where both port
   variables are exported:

   ```bash
   caddy validate --config ~/.config/sinapsis/Caddyfile.local --adapter caddyfile
   caddy run --config ~/.config/sinapsis/Caddyfile.local --adapter caddyfile
   ```

   Keep this terminal open: `caddy run` runs in the foreground, and Ctrl+C
   stops the proxy. If you already have a Caddy instance, integrate the site
   into its existing configuration instead of starting a competing process.
   If the Sinapsis proxy is already running, see
   [reloading the proxy](#api-port-changed-after-relaunch) below.

4. If Caddy cannot automatically install its local root certificate, run
   `caddy trust` from a second terminal while your Caddy instance is running.
   Approve the system prompt for your own local Caddy CA if required. Never
   disable Safari's certificate verification or mixed-content protections.
   Restart Safari if it does not recognise the newly trusted certificate.

5. In another terminal, check HTTPS (substitute your HTTPS port if you
   chose a different one):

   ```bash
   curl -i https://127.0.0.1:8443/api/v1/health
   ```

   An HTTP response of `401 Unauthorized` with the local access token
   message confirms that HTTPS and the upstream are working. If the request
   fails, see [Troubleshooting](#troubleshooting).

6. Open [Sinapsis Studio](https://studio.sinapsis.tech/studio) in Safari, choose
   **Local**, and enter the proxy's HTTPS URL, for example
   `https://127.0.0.1:8443/api/`. Enter the runtime access token; retrieve it
   with `sinx-infra token bank-reconciliation-local` if needed (use the
   actual runtime name shown by `sinx-infra ps`). Allow local-network access
   if Safari or macOS asks for permission.

The proxy and API both remain on loopback; no public endpoint or VPN is
required. If a later launch assigns a new HTTP API port, follow the
[reload instructions](#api-port-changed-after-relaunch). Stop your Caddy
process with Ctrl+C and stop the runtime with `sinx-infra stop` followed by
its runtime name when finished.

See the [local HTTPS and remote access guide](../../tools/dev/sinapsis-infra/docs/local-deployment.md#optional-local-https-and-remote-access)
for further details.

### Inference variants

| Variant | Inference |
| --- | --- |
| `local` (default) | A separate llama.cpp server running Qwen2.5-3B-Instruct (Q4_K_M GGUF). |
| `inplace` | Embedded inference via `sinapsis-llama-cpp` and `llama-cpp-python`. |
| `openai` | OpenAI-hosted inference via the endpoint template; requires a valid `OPENAI_API_KEY`. |

```bash
sinx-infra launch bank-reconciliation local
sinx-infra launch bank-reconciliation inplace
# Set OPENAI_API_KEY in your environment before launching this variant.
sinx-infra launch bank-reconciliation openai
```

Local and embedded inference do not need an OpenAI API key. The OpenAI variant
sends adjudication cases to the external provider; use synthetic data for
testing and only submit data you are permitted to send.

Select the execution backend when needed:

```bash
sinx-infra launch bank-reconciliation --backend docker
sinx-infra launch bank-reconciliation --backend venv
```

Use the native venv backend for Metal acceleration on macOS. Docker GPU
support depends on the host and its container runtime; consult the infra
documentation for hardware compatibility and CPU fallback options.

For a background runtime:

```bash
sinx-infra launch bank-reconciliation --detach
sinx-infra ps
sinx-infra token bank-reconciliation-local
sinx-infra stop bank-reconciliation-local
```

Use the runtime name listed by `sinx-infra ps` if you selected a different
variant or named instance. Stop a foreground runtime with Ctrl+C. Provisioned
environments and shared model caches are retained for later launches.

## Input data

**Send exactly two input DataFrame packets in a single DataContainer.** The
included graphs select the original tables by position, not by packet source
or filename.

| Position in `DataContainer.data_frames` | Table | Required columns |
| --- | --- | --- |
| 0 | Bank statement | `reference`, `amount` |
| 1 | ERP transactions | `doc_number`, `amount` |

Keep reference identifiers as strings (including leading zeros). Use signed
amounts with a consistent sign convention and currency across both tables.
Amount columns may contain numeric values or consistently formatted numeric
strings; the reconciler handles thousands separators and common negative
amount formats. The default graph does not match by date or currency, so
normalise or separate data by currency before submission. Additional columns
are preserved in the detailed output.

### Using Studio

The repository includes synthetic data that exercises the matching and
adjudication stages:

- [sample_bank.csv](examples/artifacts/sample_bank.csv)
- [sample_erp.csv](examples/artifacts/sample_erp.csv)

Add the bank CSV as a **DataFrame** packet, followed by the ERP CSV as another
DataFrame packet. Select pandas if a DataFrame library is requested. Use the CSV
import option or supply JSON rows; do not upload the CSVs as generic File
packets. Submit both packets together in one run. Sending the two tables as
separate DataContainers or separate jobs does not provide the input this agent
expects.

For a minimal example, add these rows to the bank DataFrame:

```json
[
  {"reference": "POC421", "amount": 159.0},
  {"reference": "KML029", "amount": 150.0},
  {"reference": "ORPH777", "amount": 99.0}
]
```

Then add these rows to the ERP DataFrame in the same container:

```json
[
  {"doc_number": "POC421", "amount": 159.0},
  {"doc_number": "KML029", "amount": 75.0},
  {"doc_number": "KML029", "amount": 75.0}
]
```

The first two bank references should reconcile, including the one-to-many
match for KML029. ORPH777 has no matching ERP reference. An empty job does not
automatically load the sample data.

### Using Python

From the application directory, in a Python environment with Sinapsis and
pandas installed, construct the same input for a compatible SDK client:

```python
import pandas as pd
from sinapsis.data_transport import DataContainer, DataFramePacket

container = DataContainer(
    data_frames=[
        DataFramePacket(
            content=pd.read_csv(
                "examples/artifacts/sample_bank.csv",
                dtype={"reference": str},
            )
        ),
        DataFramePacket(
            content=pd.read_csv(
                "examples/artifacts/sample_erp.csv",
                dtype={"doc_number": str},
            )
        ),
    ]
)
```

Submit the container as one job using the
[Python SDK](../../packages/python/sdk/sinapsis-sdk/README.md) or another
compatible client. The API and agent do not depend on Studio.

### Customising the input schema

The bundled graphs use the column names above. For exports with a different
schema, either rename the input columns before submission or adapt the
selected agent configuration (including the matchers, reconciler, case builder,
resolver and summary template).

The reconciler also supports split debit and credit columns on either side
through its `bank_debit_col` / `bank_credit_col` and `erp_debit_col` /
`erp_credit_col` attributes. When both columns for a side are configured,
the signed amount is calculated as debit minus credit instead of reading the
single amount column.

The `Reconcile` template's `amount_tolerance` controls the allowed absolute
difference between grouped amounts (default `0.0` in the supplied graphs).
The `amount_decimals` setting controls rounding of the difference before
comparison.

## How it works

```text
InputTemplate
  -> ExactMatcher
  -> FuzzyMatcher
  -> Reconcile
  -> CaseBuilder
  -> LLM judge
  -> Resolver
  -> SummaryTable
```

- `ExactMatch` identifies exact bank-to-ERP reference matches.
- `RapidFuzzPairWrapper` matches only the remaining references against the ERP
  references, using the configured minimum similarity.
- `BankReconciliation` groups matched rows and compares signed amounts,
  including one-to-many and many-to-one matches. It classifies clear-cut fuzzy
  reference differences such as whitespace, separator, casing or zero-padding
  changes, without asking an LLM.
- `AdjudicationCaseBuilder` creates cases for the remaining ambiguous
  references. The model judges document identity, not the financial amount.
- `AdjudicationResolver` combines the verdict with the deterministic amount
  comparison and mirrors the resolution onto ERP rows.
- `ReconciliationSummaryTable` produces a condensed, one-row-per-bank-reference
  view with grouped totals and line-amount breakdowns.

Only exact reference matches with agreeing amounts auto-reconcile in the
supplied graphs. Fuzzy matches remain subject to human review, even when the
LLM or deterministic classifier considers them the same document.

## Results

The output DataContainer contains:

- The original bank and ERP DataFrames, annotated with reconciliation flags and
  matched amounts. The bank table also contains the decision, decision source,
  nullable confidence and rationale where available.
- `exact_matches`, `no_exact_matches` and `fuzzy_matches` DataFrame packets.
- A `reconciliation_summary` DataFrame packet with bank and ERP references,
  grouped totals, amount breakdowns, reconciliation flags and decision details.
- The adjudication conversation packet when there were ambiguous cases, and
  reconciliation counts and recommendations in `generic_data`.

The `reconciled` column is `Y` only for confidently matched exact references
whose grouped amounts agree (including configured tolerance); otherwise it
is `N`.

| Flag | Meaning |
| --- | --- |
| `RECONCILED` | Exact reference and matching grouped amounts. |
| `RECONCILED_WITH_TOLERANCE` | Exact reference and amounts within the configured non-zero tolerance. |
| `MATCH_SUGGESTED` | Fuzzy reference judged to identify the same document; amounts agree, but human confirmation is required. |
| `AMOUNT_MISMATCH` | Reference identity agrees, but grouped amounts differ. |
| `REVIEW_NEEDED` | The candidate requires human review. |
| `NO_ERP_MATCH` | No valid ERP match for the bank reference. |
| `NO_BANK_MATCH` | No valid bank match for the ERP reference. |

For fuzzy cases, the same flag resolution applies whether a verdict came
from the deterministic identity classifier or the LLM:

| Identity verdict | Amounts agree | Amounts disagree |
| --- | --- | --- |
| `approve` | `MATCH_SUGGESTED` | `AMOUNT_MISMATCH` |
| `reject` | `REVIEW_NEEDED` | `NO_ERP_MATCH` |
| `needs_human` | `REVIEW_NEEDED` | `REVIEW_NEEDED` |

## Templates

### Installation

To use the templates in your own Python application or Sinapsis agent without
the demo, install the base package into a Python 3.13+ environment:

```bash
uv pip install sinapsis-bank-reconciliation
```

This installs the reconciliation templates and their core dependencies. It
does not require sinapsis-infra, Studio, Docker, a matcher backend or an LLM
runtime. The templates are discovered by Sinapsis when constructing an agent.

| Template | Purpose |
| --- | --- |
| `BankReconciliation` | Group matched references, compare signed amounts and resolve clear-cut fuzzy cases deterministically. |
| `AdjudicationCaseBuilder` | Prepare structured LLM requests for ambiguous references. |
| `AdjudicationResolver` | Resolve flags using identity verdicts and amount agreement; annotate the bank and ERP tables. |
| `ReconciliationSummaryTable` | Append a condensed reconciliation summary. |

### Standalone reconciliation agent

`BankReconciliation` consumes reference matches; it does not perform reference
matching itself. Supply a third DataFrame packet containing your precomputed
matches alongside the bank and ERP tables, all in the same DataContainer.
The default match columns are `From` (bank reference), `To` (ERP reference) and
`Similarity` (match score). Use a score of 1.0 for exact matches.

Save this configuration as `reconcile.yaml` to run deterministic reconciliation
and summarise the results, without any inference templates:

```yaml
agent:
  name: bank_reconciliation
  description: Reconcile bank and ERP transactions using precomputed matches.

templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}

  - template_name: Reconcile
    class_name: BankReconciliation
    template_input: InputTemplate
    attributes:
      bank_source: bank
      erp_source: erp
      bank_ref_col: reference
      bank_amount_col: amount
      erp_ref_col: doc_number
      erp_amount_col: amount
      match_min_similarity: 1.0
      resolve_identity: true
      overwrite: true

  - template_name: SummaryTable
    class_name: ReconciliationSummaryTable
    template_input: Reconcile
    attributes:
      bank_source: bank
      erp_source: erp
      bank_ref_col: reference
      erp_ref_col: doc_number
      summary_source: reconciliation_summary
```

Construct the agent and call it directly in Python:

```python
from pathlib import Path

import pandas as pd
import yaml
from sinapsis.agent import Agent, AgentMode, generic_agent_schema_builder
from sinapsis.data_transport import DataContainer, DataFramePacket

definition = yaml.safe_load(Path("reconcile.yaml").read_text(encoding="utf-8"))
agent = Agent(generic_agent_schema_builder(definition))

container = DataContainer(
    data_frames=[
        DataFramePacket(
            source="bank",
            content=pd.DataFrame(
                {"reference": ["POC421", "KML029", "ORPH777"], "amount": [159.0, 150.0, 99.0]}
            ),
        ),
        DataFramePacket(
            source="erp",
            content=pd.DataFrame(
                {"doc_number": ["POC421", "KML029", "KML029"], "amount": [159.0, 75.0, 75.0]}
            ),
        ),
        DataFramePacket(
            source="matches",
            content=pd.DataFrame(
                {
                    "From": ["POC421", "KML029"],
                    "To": ["POC421", "KML029"],
                    "Similarity": [1.0, 1.0],
                }
            ),
        ),
    ]
)

result = agent(container, agent_mode=AgentMode.SINGLE)
summary = next(
    packet.content
    for packet in result.data_frames
    if packet.source == "reconciliation_summary"
)
```

The resulting `summary` is a pandas DataFrame. POC421 and KML029 reconcile;
ORPH777 is flagged `NO_ERP_MATCH`. The detailed bank and ERP tables remain in
the returned container. Ambiguous fuzzy matches remain subject to human review
when no LLM adjudicator is configured.

This standalone graph requires a matches packet, unlike the infra demo, which
produces its own matches from two input DataFrames. If no matches are supplied,
the reconciler cannot associate the bank references with ERP references.

### Adding matching or LLM adjudication

To use the matchers from the supplied graphs in your own agent, install the
`demo` extra:

```bash
uv pip install 'sinapsis-bank-reconciliation[demo]'
```

Add `ExactMatch` and, optionally, `RapidFuzzPairWrapper` upstream of
`BankReconciliation` to produce the matches packets inside the agent instead
of supplying them yourself.

For an agent with LLM adjudication, add `AdjudicationCaseBuilder`, an LLM
completion template and `AdjudicationResolver` before the summary. The
`endpoint` extra provides the endpoint template; the `inplace` extra provides
embedded llama.cpp inference. Install only the provider required by your
agent. Infra can provision hardware-specific dependencies when needed, but
is not required to use the templates in a Python process.

The following graphs provide complete examples of those compositions.

Agent configurations:

- [Local llama-server](examples/inference/packets_local.yaml)
- [Embedded llama.cpp](examples/inference/packets_light.yaml)
- [OpenAI](examples/inference/packets_openai.yaml)

All three accept the same input DataContainer and share the
[adjudication prompt](examples/inference/adjudication_prompt.txt).

## Local development

From the application directory, launch an editable native environment:

```bash
sinx-infra launch bank-reconciliation inplace \
    --backend venv \
    --source ./pyproject.toml \
    --editable
```

Edit the templates under `src/sinapsis_bank_reconciliation/templates/` and
restart the runtime to reload the changes. Ordinary Python source edits
do not require a new dependency environment. Changes to dependency metadata
require reprovisioning. The published and editable profiles are kept separate.

See the [sinapsis-infra documentation](../../tools/dev/sinapsis-infra/README.md)
for detailed provisioning, runtime management and hardware configuration.

## Known limitations

- Each bank reference is matched against one best ERP reference. Arbitrary
  many-to-many reference graphs are not supported.
- Amount comparison does not incorporate dates, currencies or other accounting
  constraints. Inputs must already use consistent currency and sign conventions.
- Fuzzy matches are suggestions for review, not automatically approved
  reconciliations.
- The application returns annotated data; it does not post transactions or
  write decisions back to an ERP.

## Troubleshooting

### Health endpoint returns 401 Unauthorized

Both of these unauthenticated probes can return `401 Unauthorized` with
the detail `Invalid or missing local access token.`:

```bash
curl -i "http://127.0.0.1:$SINX_LOCAL_API_PORT/api/v1/health"
curl -i "https://127.0.0.1:$SINX_HTTPS_PORT/api/v1/health"
```

Set the port variables first as described in the
[macOS and Safari instructions](#macos-and-safari). The HTTPS probe assumes
the proxy is running and its certificate is trusted. A 401 response with
this detail confirms connectivity, not agent readiness or authentication.
If Studio itself reports a token error, retrieve the current runtime token
using `sinx-infra token` followed by the runtime name from `sinx-infra ps`
and reconnect. Do not disable authentication.

### Caddy returns 502 Bad Gateway or upstream connection refused

If Caddy logs `dial tcp 127.0.0.1:...: connect: connection refused`, the browser
has reached the proxy but the configured upstream is unavailable.

Run `sinx-infra ps` and check the actual HTTP API port and runtime status.
If the runtime is stopped, launch it again. Probe the HTTP endpoint directly
as above before retrying HTTPS. If the port changed, update the proxy using
the following instructions. A Caddy 502 is not by itself a Safari certificate
or CORS error.

### API port changed after relaunch

Run `sinx-infra ps` and use the newly reported API port. In a terminal,
set both port variables again (including the original HTTPS port):

```bash
printf 'Sinapsis API port: '
read -r SINX_LOCAL_API_PORT
export SINX_LOCAL_API_PORT
export SINX_HTTPS_PORT=8443
```

If your Caddy instance is still running, reload its configuration from this
terminal:

```bash
caddy reload --config ~/.config/sinapsis/Caddyfile.local --adapter caddyfile
```

The HTTPS address stays the same as long as the chosen HTTPS port does not
change. Check the HTTPS health endpoint again and retrieve the current
runtime token before reconnecting.

### Caddy reload fails with connection refused on port 2019

The reload command needs an already-running Caddy instance with its default
local administration endpoint available. If you stopped the foreground
proxy, there is nothing to reload. After setting the port variables in the
same terminal, start it again:

```bash
caddy run --config ~/.config/sinapsis/Caddyfile.local --adapter caddyfile
```

Keep Caddy running while using Studio. If you already have a Caddy instance
using a different administration endpoint, use its own configuration and
reload procedure rather than starting a second server.

The warning about Caddyfile formatting is not a startup or reload failure;
it can be resolved optionally with
`caddy fmt --overwrite ~/.config/sinapsis/Caddyfile.local`.

### Safari still reports a certificate or mixed-content error

Use the HTTPS proxy address (including `/api/`), not the upstream HTTP address.
Follow the [local CA trust instructions](#macos-and-safari) while your own
Caddy instance is running. Do not disable certificate checks or browser
security settings. Check that Safari has any required local-network
permissions.

## Documentation and resources

- [Sinapsis documentation](https://docs.sinapsis.tech/)
- [Tutorials and examples](https://docs.sinapsis.tech/docs/latest/tutorials)
- [Sinapsis website](https://sinapsis.tech/)

## License

Sinapsis open-source components are available under your choice of the
[MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE),
unless otherwise noted.
