# Use Sinapsis with AI coding assistants

Use Sinapsis Agent Skills to discover Templates, build Agents, develop custom Templates and debug workflows with your coding assistant. The optional Sinapsis MCP server connects your assistant to the public catalogue, your project environment and your configured Sinapsis APIs. Neither requires cloning the framework into your project.

## Install skills

With Node.js and npm installed, run the [Skills CLI](https://github.com/vercel-labs/skills) from your project directory:

```bash
npx skills add SinapsisHub/sinapsis-hub \
    --skill sinapsis-find-template sinapsis-create-agent \
            sinapsis-create-template sinapsis-run-debug
```

Select your coding assistant when prompted. Add `-g` to install at user scope instead of project scope. You can also install just the skills you need. See the [skills index](../../SKILLS.md) for their individual purposes.

The skills follow the [Agent Skills specification](https://agentskills.io/specification). For manual installation, copy the desired complete skill directories from [`skills/`](../../skills/), including their `references/` directories, into your assistant's documented skill directory. Reload the assistant if required and confirm the skills appear in its skill list. Review existing instructions before installing or removing files.

Optional: merge [consumer-AGENTS.md](consumer-AGENTS.md) into your existing project `AGENTS.md`. Claude users may also merge [consumer-CLAUDE.md](consumer-CLAUDE.md) into `CLAUDE.md`. Do not overwrite a project's instructions. Root instructions in the Sinapsis repository do not automatically apply to a separate consumer project or installed dependency. Install skills and optional instructions at the owning project or user scope, once—not in each Template package. No AI-specific files, new metadata or registration changes are required in existing Template packages.

## Connect MCP

See [MCP setup](mcp.md). Public catalogue discovery works without installing Template packages; local validation must target the same interpreter as the intended runtime. MCP is optional; skills document fallback CLI/API and public source workflows.

## Example tasks

- Find OCR Templates suitable for CPU execution, verify the language support, and determine minimal package dependencies.
- Build a local Agent using real Template attributes and existing package examples, validate it with the canonical builder and test one representative input.
- Wrap an existing Python function as a discoverable Template with a focused test and example config.
- Diagnose an invalid configuration or a model that is repeatedly loaded across containers.

When using Cloud tools, configure your own credentials and require user approval for execution. A catalogue result is not proof of installation, entitlement, performance or runtime success.
