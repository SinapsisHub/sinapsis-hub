@AGENTS.md

# Claude Code — Sinapsis development

The adjacent AGENTS.md is the single shared development standard. Read the linked
SINAPSIS_PLAYBOOK.md for the relevant implementation recipes and version-sensitive examples. Follow it for package
implementation, uv, pyproject.toml, Template contracts, Agent configs, sinx, tests and releases.
Do not duplicate or maintain a divergent copy of those rules here.

- Before editing, inspect the relevant source, repository conventions, current working-tree
  changes and installed Sinapsis/backend versions. Use the shared checklist and required final-report format to guide validation.
- If the import is not loaded by this Claude Code session, open the adjacent AGENTS.md before
  making changes. Keep all three files together at the repository root.
- For larger architectural, packaging or lifecycle changes, establish a short plan and verify
  assumptions from existing code. Keep small fixes focused and preserve unrelated user changes.
- Execute authorized local checks yourself where possible. Never claim tests, configs, wheel
  installation or remote operations succeeded when they were not executed.
- Treat publication, remote jobs, secret provisioning and destructive Git operations as
  separately authorized activities; do not perform them just to complete a code change.

Keep shared engineering rules in the root AGENTS.md and implementation recipes in the root playbook. Put package-specific technical facts in the package README, docstrings, metadata, example configs and tests. Do not create nested assistant instruction files or duplicate the playbook for individual packages.

For consumer-facing AI integration work, see [AI assistant onboarding](docs/ai-assistants/README.md) and the [skills index](SKILLS.md). The root instructions remain scoped to this repository.
