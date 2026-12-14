# Local agent deployment

Optional Sinapsis application execution and hosted Studio connectivity. This is
not required for standalone runtime installation or managed provisioning.

Return to the [README](../README.md). Unless stated otherwise, relative paths
and repository commands start in `tools/dev/sinapsis-infra/`.

## Launch a local agent

Use `sinx-infra launch bank-reconciliation` or run `sinx-infra launch` inside
a single-example project. Use a second positional argument for the variant.
Launch accepts the provisioning options including --ref, --backend, --acceleration,
--service-accelerator, --allow-source-build and --dry-run. Dry runs resolve plans
without starting processes. On macOS auto selects native when supported. Elsewhere
auto prefers an available Linux Docker engine and falls back to a native environment
if the engine is unavailable. GPU-to-CPU fallback remains opt-in. Use
`--service-accelerator llama-server=cpu` for a separate CPU inference service.

Schema 2 agent examples declare an entrypoint of type agent, a config path
and optional assets (a list of project-relative files, additive across variants).
The catalog points to the project's pyproject.toml. Remote inputs are fetched
from its resolved commit and cached by URL under the infra root. Use small assets
(up to 2 MiB each remotely, 128 paths including config). Keep model weights out
of assets. The supported optional service is llama-server on loopback; its
port is configurable.
Specify model (Hugging Face repo:quantization) and alias under its service table.
The initial model download requires connectivity and may take minutes.

The launcher adds the API and Python SDK to the application environment. Use
--sdk-source packages/python/sdk/sinapsis-sdk from the repository root to test
an unpublished SDK during registration. Only use trusted projects and sources.
For an unpublished application use --editable --backend venv with a local checkout.
Docker and remote profiles require published application wheels with the declared
extras. Use a local Docker daemon. The API host port and native router ports are
allocated automatically unless explicitly configured. The Docker processes share the router's network namespace. Only the
HTTP API is published, on host loopback. The router and model service receive
their respective GPU allocations. The application and service profiles persist
after Ctrl+C. Temporary inputs and containers are removed.

Wait for Agent ready. Open https://studio.sinapsis.tech/studio on this computer,
select Local and use the API URL reported by the launcher (including /api/).
The launch token is copied via
the system clipboard utility or placed in a temporary private file if unavailable.
Clear the clipboard after use. The Python SDK and CLI take the origin without /api/.
Token-protected CLI use requires SINAPSIS_API_ACCESS_TOKEN. Only allow trusted
local users access to Docker, which can inspect container environment variables.

## Background execution and runtime controls

```sh
sinx-infra launch bank-reconciliation --detach
sinx-infra ps
sinx-infra token bank-reconciliation
sinx-infra stop bank-reconciliation
```

The foreground remains the default. Detached launch waits for agent registration
before returning, and the background supervisor continues to own the demo's
containers or native processes. Its private log path is reported at startup.
Initial model download may take time. Interrupting the waiting terminal does
not terminate the background supervisor; use `stop` once the runtime is ready.

`ps` lists ready runtime records, API origins, API reachability, and Docker
container names and IDs. `--format json` exposes complete immutable IDs for
automation. Containers are named `sinx-<runtime>-<role>` and carry ownership,
runtime and role labels. Use the exact runtime alias when several instances
share an example name. Compatible relaunches reuse the original runtime;
`--new-env` creates a separate alias and retains shared provisioning caches.

`token` copies the existing token without rotating or logging it. If a
clipboard is unavailable, it provides the private token-file path. Only the
explicit `--show` option writes the token to stdout; avoid that option in
logged terminals and scripts.

`stop` requests cleanup by the original supervisor and waits for its ready
record to be removed. It does not remove images, shared models or provisioned
environments. A runtime from an older launcher must be stopped by its
original foreground owner before using these controls. If the supervisor
has died unexpectedly, inspect the recorded containers rather than targeting
unrelated processes or containers by name.

## Optional local HTTPS and remote access

The launcher keeps the HTTP API on loopback and does not install or configure a
proxy, VPN, DNS or certificate authority. Use the normal local connection in
[hosted Studio](https://studio.sinapsis.tech/studio) whenever your browser
permits it. The following are independent, optional operator-managed setups.

### Local HTTPS with Caddy

Some browsers (including Safari on macOS) may block a hosted HTTPS page from
calling a local HTTP API. If that happens, terminate HTTPS on the same machine
using [Caddy](https://caddyserver.com/docs/install). No frontend build, tunnel,
or changes to the runtime's loopback binding are needed.

Start the demo and find its actual API port:

```sh
sinx-infra launch bank-reconciliation --detach
sinx-infra ps
```

Choose an unused HTTPS port and set the upstream to the reported loopback
port. These numbers are examples, not required runtime ports:

```sh
export SINX_HTTPS_PORT=8443
export SINX_LOCAL_API_PORT=63500
```

Save the following as a separate Caddyfile, for example `Caddyfile.local`:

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

Validate and start Caddy using the same shell environment:

```sh
caddy validate --config Caddyfile.local --adapter caddyfile
caddy run --config Caddyfile.local --adapter caddyfile
```

If Caddy is already running on the host, integrate the site into its existing
configuration instead of starting a competing server. Ensure the browser trusts
the public root certificate of your own Caddy CA. Caddy may offer to install
that root; if needed use [`caddy trust`](https://caddyserver.com/docs/command-line#caddy-trust)
against the running instance. Never install an unknown CA or disable
certificate verification. The proxy listens only on loopback and preserves
the API paths, authentication and WebSocket upgrade.

In hosted Studio, choose **Local → Connect API** and enter the HTTPS address
including `/api/`, for example `https://127.0.0.1:8443/api/`. Use
`sinx-infra token bank-reconciliation` to retrieve the running runtime's token.
The launcher already allows the configured hosted Studio origin; loopback is
a trusted runtime host. Browser local-network permissions may still be required.

When finished, stop the Caddy process you started and use `sinx-infra stop` with
the runtime alias. If a relaunch allocates a different API port, update the
proxy target before connecting again.

### Remote access from another device with Tailscale

For a phone or another workstation, its localhost is not the demo machine.
An advanced user can optionally expose the loopback API within a private
[Tailscale tailnet](https://tailscale.com/docs/reference/tailscale-cli/serve)
using Serve. Both devices must be connected to the tailnet, and its access
policy must permit the connection. Do not use Funnel or expose the runtime
publicly. Keep the local access token enabled.

On macOS, the Tailscale app includes a CLI. Depending on the installation,
use the CLI integration described in the
[Tailscale CLI documentation](https://tailscale.com/docs/reference/tailscale-cli),
or invoke `/Applications/Tailscale.app/Contents/MacOS/Tailscale` directly
if you installed the app there. On Linux, administrative privileges may
be required for Serve commands.

For an example using the API port 63500, check existing Serve mappings first:

```sh
tailscale serve status
```

Choose a free host API port and permit the exact MagicDNS hostname assigned
to the demo machine. If the demo is already running, stop it before relaunching
with these settings (substitute its runtime alias):

```sh
export SINAPSIS_API_HOST_PORT=63500
export SINAPSIS_API_ALLOWED_HOSTS=workstation.tail12345.ts.net
sinx-infra launch bank-reconciliation --detach
sinx-infra ps
tailscale serve --bg 63500
tailscale serve status
```

Replace the example hostname and port with your own values. The host allowlist
takes hostnames without scheme, port or path. Preserve any other explicit
allowlist entries your configuration needs; do not use wildcards.
If Serve's output reports a different hostname, correct the allowlist and
restart the demo before connecting. If the default HTTPS listener is occupied,
choose a free HTTPS port with `--https=<port>` instead of replacing an existing
mapping. HTTPS certificates must be enabled for the tailnet.

On the other device, open hosted Studio and select **Local → Connect API**.
Use the HTTPS URL reported by Serve including `/api/` (and a non-default
HTTPS port if applicable), for example
`https://workstation.tail12345.ts.net/api/`. Retrieve the token for the
current runtime using `sinx-infra token bank-reconciliation` on the demo
machine and transfer it securely to the client. The browser origin remains
`https://studio.sinapsis.tech`; the Tailscale hostname belongs in the runtime
host allowlist, not the origin allowlist.

To stop sharing, remove only the Serve mapping you created. For the example
using the HTTPS port 443:

```sh
tailscale serve status
tailscale serve --https=443 off
tailscale serve status
sinx-infra stop bank-reconciliation
```

If you chose another port, use that port. Do not disable a listener shared by
other services. Serve has its own lifecycle; stopping a demo does not remove
its mappings. Remove the mapping before releasing the API port for reuse.

## Protocol serialization extras

The API and SDK depend on the base `sinapsis-protocol` distribution.
Declare only the optional serializers a demo needs in its existing example
metadata:

```toml
[tool.sinapsis.examples.bank-reconciliation]
protocol = ["pandas"]
```

A variant may replace the common declaration with its own selection. If no
selection is declared, agent demos default to `all`. Non-agent examples and
bare infrastructure provisioning do not implicitly install the protocol.

The CLI can override the declaration for `plan`, `provision` and `launch`:

```sh
sinx-infra launch bank-reconciliation
sinx-infra launch bank-reconciliation --protocol pandas
sinx-infra launch bank-reconciliation --protocol numpy,cv2
sinx-infra launch bank-reconciliation --protocol all
sinx-infra launch bank-reconciliation --protocol none
```

Supported values are `numpy`, `torch`, `pandas`, `polars`, `cv2`,
`all` and `none`. Multiple extras can be comma-separated or supplied using
repeated flags. `all` and `none` must be selected alone. `none` installs
the base protocol without requesting optional serializers.

The selection becomes a normal Python requirement, such as
`sinapsis-protocol[pandas]`, resolved by uv. Other declared application
dependencies may still require additional packages or protocol extras; this
option does not exclude them. Keep protocol serializer preferences in the
`protocol` field rather than repeating them in the example's dependencies.
Different selections participate in the application profile identity, while
identical normalized selections can reuse the same environment. Separately
provisioned services such as llama-server do not inherit the protocol extras.

## Pre-release Docker testing

Use `--backend docker --local-wheel` in the checkout to build a trusted
local py3-none-any application wheel with uv. This mode accepts static
dependencies and extras without environment markers or direct URLs. Infra
locks the dependencies in the provisioned environment and stages the
application for this launch alone. Combine with --sdk-source to exercise
both changes before publishing. A dry run skips building the local wheel.
