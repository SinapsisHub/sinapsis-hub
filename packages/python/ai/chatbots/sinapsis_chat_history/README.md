<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Chat-History
<br>
</h1>

<h3 align="center">Persist, retrieve, and trim conversational history across Agent executions.</h3>

## Overview

**`sinapsis-chat-history`** — Sinapsis templates for chat history management.

Multi-turn systems need memory that survives individual messages. This package supplies chat-history Templates so retrieval, insertion and history trimming can be modelled as graph steps rather than embedded in every LLM integration.

### Where it fits

Use it when context windows must be controlled or when conversations require durable storage. The `postgres` extra adds a database-backed option; `trim` enables the optional trimming path. Persistence and trimming should be configured independently from the model that generates replies.

## Installation

Requires **Python 3.13 or later**, as declared in this package’s manifest. Install the base distribution using your preferred package manager:

```bash
uv pip install sinapsis-chat-history
# or
pip install sinapsis-chat-history
```

## Optional features and dependencies

The base installation includes the dependencies required by the package. The following **extras** are declared in this package’s `pyproject.toml`; install only those needed by your workflow. They are standard Python optional dependencies, not separate execution profiles.

| Extra | Adds / when to select it |
|---|---|
| `postgres` | PostgreSQL-backed persistence support. **Dependencies:** `psycopg[binary,pool]` |
| `trim` | History trimming/context-window management support. **Dependencies:** `transformers` |
| `all` | Bundle declared by this package; its manifest includes `postgres`, `trim`. |

For example:

```bash
uv pip install "sinapsis-chat-history[postgres]"
```

The manifest also defines development-only dependency groups: `dev` (`ruff`, `pre-commit`). These support source development and testing and are **not** runtime extras.

<h2 id="features">🚀 Features</h2>

<h3>Templates Supported</h3>

- **ChatHistoryFetch**: Loads stored messages into `LLMConversationPacket.messages`.
- **ChatHistoryTrim**: Trims fetched history to fit a tokenizer-based prompt budget before the LLM call.
- **ChatHistorySave**: Persists packet messages to the configured history backend.
- **ChatHistoryDelete**: Deletes stored messages using explicit user/session scopes.
- **ChatHistoryReset**: Clears the configured history table or storage scope.

<h3>Providers Supported</h3>

- **sqlite**: Default provider for local development and lightweight deployments.
- **postgres**: Shared relational backend for multi-user or concurrent workloads.
- **supabase**: PostgreSQL-compatible backend reachable through the Supabase database connection.

<details>
<summary><strong><span style="font-size: 1.25em;">🧩 Common Attributes</span></strong></summary>

- `provider` (`"sqlite" | "postgres" | "supabase"`, optional): Storage backend to use. Defaults to `sqlite`.
- `db_config` (`dict`, optional): Provider-specific configuration.
  - `sqlite`: use `db_path` and optionally `table`.
  - `postgres` / `supabase`: use `user`, `password`, `host`, `port`, `db_name`, `sslmode`, and optionally `table`.
- `fetch_args.limit` (`int`, optional): Use `-1` to fetch all matching messages.

</details>

## Example Agent

The following is adapted directly from the package’s shipped [`reset_table.yaml`](src/sinapsis_chat_history/configs/sqlite/reset_table.yaml) configuration. Save it as `my_chat_history_agent.yaml`. The example may require model checkpoints, input files, additional Template packages, or provider credentials as described in its configuration.

```yaml
agent:
  name: my_chat_history_agent
  description: Resets the configured chat history storage backend.

templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}

  - template_name: ChatHistoryReset
    class_name: ChatHistoryReset
    template_input: InputTemplate
    attributes:
      provider: sqlite
      db_config:
        db_path: "chat_history.sqlite3"
        table: "chat"
```

```bash
sinx jobs run my_chat_history_agent.yaml
```

More configurations: [`reset_table.yaml`](src/sinapsis_chat_history/configs/sqlite/reset_table.yaml), [`remove_messages.yaml`](src/sinapsis_chat_history/configs/sqlite/remove_messages.yaml), [`reset_table.yaml`](src/sinapsis_chat_history/configs/supabase/reset_table.yaml), [`remove_messages.yaml`](src/sinapsis_chat_history/configs/supabase/remove_messages.yaml), [`fetch_messages.yaml`](src/sinapsis_chat_history/configs/sqlite/fetch_messages.yaml), [`insert_message.yaml`](src/sinapsis_chat_history/configs/sqlite/insert_message.yaml), [`fetch_messages.yaml`](src/sinapsis_chat_history/configs/supabase/fetch_messages.yaml), [`insert_message.yaml`](src/sinapsis_chat_history/configs/supabase/insert_message.yaml).

## Documentation

- [Sinapsis documentation](https://docs.sinapsis.tech/)
- [Tutorials and examples](https://docs.sinapsis.tech/docs/latest/tutorials)
- [Sinapsis website](https://sinapsis.tech/)

## License

Sinapsis open-source components are available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), unless otherwise noted.
