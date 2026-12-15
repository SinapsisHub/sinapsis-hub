# Connect the Sinapsis MCP server

Sinapsis MCP runs on your machine or on a server you manage. Use stdio for project-local development and authenticated operations, or Streamable HTTP for self-hosted public discovery. See the [package README](../../packages/python/integrations/sinapsis-mcp/README.md) for the full tool list and configuration.

## Public discovery (stdio)

With [uv](https://docs.astral.sh/uv/) installed, configure your assistant to launch the published Python package:

```json
{
  "mcpServers": {
    "sinapsis": {
      "command": "uvx",
      "args": ["--python", "3.13", "sinapsis-mcp"]
    }
  }
}
```

This mode needs no Sinapsis account or installed Template packages. The MCP client starts and manages the stdio process. If the client cannot find `uvx` on its PATH, specify the absolute path to the executable. If the first launch times out during dependency installation, run `uvx --python 3.13 sinapsis-mcp --help` in a terminal before reconnecting.

For [Claude Code](https://code.claude.com/docs/en/mcp):

```bash
claude mcp add --transport stdio sinapsis -- uvx --python 3.13 sinapsis-mcp
```

For [Codex](https://developers.openai.com/codex/mcp/):

```bash
codex mcp add sinapsis -- uvx --python 3.13 sinapsis-mcp
```

For Cursor, Copilot, Gemini and other MCP clients, use their documented stdio configuration and the same command/arguments.

## Local development and validation (stdio)

Install the local extra **inside the Python project you want to inspect**, using its Python 3.13+ environment:

```bash
uv add --dev 'sinapsis-mcp[local]'
```

Configure the server to launch in that environment. For example, replace `/absolute/project` with the real project directory:

```json
{
  "mcpServers": {
    "sinapsis": {
      "command": "uv",
      "args": [
        "--directory", "/absolute/project",
        "run", "sinapsis-mcp",
        "--local", "--project-dir", "/absolute/project"
      ]
    }
  }
}
```

Do not use an isolated `uvx` or `uv tool` environment for project-local inspection. For a project managed without uv, use the absolute path to its installed `sinapsis-mcp` executable and the same server flags. Configure one server entry per intended environment as needed.

## Cloud and Local API (stdio)

Install the corresponding extra and configure the intended user's Sinapsis SDK identity or Local API connection using the existing SDK configuration mechanisms. For a standalone server, the commands are:

```bash
uvx --python 3.13 --from 'sinapsis-mcp[cloud]' sinapsis-mcp --cloud
uvx --python 3.13 --from 'sinapsis-mcp[api]' sinapsis-mcp --local-api
```

To combine these features with project-local inspection, install `sinapsis-mcp[local,cloud,api]` in the project and include the required flags in its stdio configuration. Cloud uses the SDK credential store and `SINAPSIS_API_URL`; Local API uses the SDK's local URL and access-token configuration. Keep credentials out of shared client configurations.

Add `--execution` only to a trusted stdio configuration with an explicit backend (`--local`, `--cloud` or `--local-api`). Configure client approvals for execution and cancellation. A local development server imports and runs Python code and is not a sandbox. Do not share a local MCP server's credentials across users.

## Optional self-hosted HTTP

For public discovery over Streamable HTTP, run:

```bash
uvx --python 3.13 --from 'sinapsis-mcp[http]' sinapsis-mcp --transport streamable-http --port 8000
```

Connect your assistant to `http://127.0.0.1:8000/mcp` using its Streamable HTTP configuration. For example, choose the command for your client:

```bash
claude mcp add --transport http sinapsis-http http://127.0.0.1:8000/mcp
codex mcp add sinapsis-http --url http://127.0.0.1:8000/mcp
```

For a custom listener or path, use `--host`, `--port`, `--path`, `--allowed-hosts` and `--allowed-origins`, or the corresponding `SINAPSIS_MCP_*` environment variables in the [package README](../../packages/python/integrations/sinapsis-mcp/README.md). Non-loopback binding requires explicit allowed hosts. For remote clients, use your own HTTPS reverse proxy and network/access restrictions; never expose the raw listener publicly.

HTTP exposes public discovery only, regardless of credentials available to the process or authentication at a proxy. Use stdio for private discovery, local development and execution. For container deployment and verification, see the [self-hosting guide](../../packages/python/integrations/sinapsis-mcp/docker/README.md).

## Verify the connection

Reload your assistant if needed, check that the Sinapsis server is connected and ask it to find OCR Templates using `search_templates`. The default server exposes five public discovery tools. For a project-local server, also use `get_runtime_environment` to confirm the interpreter and installed packages match your project. A catalogue result alone does not establish that a Template is installed, entitled or runnable.
