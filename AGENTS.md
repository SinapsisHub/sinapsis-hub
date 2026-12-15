# AGENTS.md — Sinapsis package development

Mandatory repository-root engineering rules for agents creating, maintaining or reviewing Sinapsis packages in this monorepo. Keep these instructions, `CLAUDE.md` and `SINAPSIS_PLAYBOOK.md` at the repository root; do not generate copies, skills, AI manifests or other assistant files inside individual packages. External developers use the portable skills and optional consumer guidance.
Target Sinapsis 1.x and Python 3.13 by default; respect the actual repository and backend
compatibility policy. More specific repository instructions and explicit developer requests
take precedence.

**Read [SINAPSIS_PLAYBOOK.md](SINAPSIS_PLAYBOOK.md)** for version-sensitive framework details,
architecture, worked examples, pyproject/uv/CLI recipes, reader probes and restricted-environment testing.
Read the sections relevant to the task before implementing it; for a new integration read
the entire playbook. The rules below are authoritative; the installed framework and backend
are authoritative for their actual contracts.

## 0. Sinapsis architecture — mandatory design contract

Before designing a new Template, Agent or package, read the official
[architecture overview](https://docs.sinapsis.tech/docs/latest/architecture/system/overview),
[Agent model](https://docs.sinapsis.tech/docs/latest/architecture/models/agent-model),
[Template model](https://docs.sinapsis.tech/docs/latest/architecture/models/template-model),
[DataContainers and Packets](https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/data-containers)
and [UDT architecture](https://docs.sinapsis.tech/docs/latest/architecture/transport/universal-data-transport).
For a transport/codec integration, also read the linked wire, payload-codec and protocol
implementation specifications. Use installed source for concrete API/version compatibility.

- **Agent**: declarative computation graph, normally a DAG, with one external container input
  and output. Edges specify data dependencies, not Python call order or worker placement.
  Keep control flow in the Agent/runtime and use explicit branch/merge nodes.
- **Template**: a reusable transformation over semantic data; normally one DataContainer in
  and one out. Define modality, required/optional fields, outputs, mutation/ownership,
  state, errors and side effects. Compose independent operations; do not build a separate
  task scheduler, ad hoc internal orchestration, hidden dependency or unrelated I/O into an
  ordinary Template. Use supported SubAgent composition where appropriate.
- **DataContainer / DataPacket / payload**: heterogeneous container; typed units carry
  content, metadata and annotations. Prefer the most appropriate existing Packet and
  enrichment of existing data; use generic_data for genuinely untyped structured results.
  Empty containers and mixed modalities are valid; not every Template handles every modality.
  Use framework-supported custom types only when standard types cannot express the contract.
- **Ownership**: use explicit split/merge operations (the 1.0.0 public facade exports `SplitDataFlow` and `MergeDataFlow`; verify version-specific names and attributes). Shallow split may share nested mutable objects; deep split isolates them at a cost.
  Choose based on each branch's mutations. Never assume distinct container IDs imply
  isolated packets. Test merge ordering, packet identity, duplicates and conflicting metadata.
- **Execution runtime**: schedules the graph locally, concurrently or remotely as supported.
  Do not couple Template semantics to a scheduler, transport, global object reference or
  worker placement. Keep mutable run state scoped to its owner and lifetime.
- **UDT and transport**: UDT defines the semantic exchange and versioned representation when
  crossing system boundaries; codecs specialize how payloads are encoded. Physical transport
  (HTTP, queue, TCP, storage, etc.) moves the representation. Locally, direct Python
  containers are enough. Do not serialize each Template edge, store arbitrary Python
  objects in generic_data, or implement your own replacement wire protocol. Use the
  framework's supported codec/artifact reference for large or specialized payloads.
- Before coding, identify the data-flow graph, packet-level contracts, branch copying,
  result ownership/lifetime and local versus remote boundary. For remotely used Templates,
  verify real UDT round trips and artifact accessibility rather than only local success.
  See the playbook architecture section for review examples.

## 1. Establish the real contracts first

- Inspect Git status/diff, repository instructions, pyproject, lockfile, existing Templates,
  registry, tests, configs and README. Preserve unrelated changes.
- Inspect the locked/installed versions of Sinapsis, its CLI and backend. Read the actual
  Template base, metadata/attribute models, relevant Packets and at least one comparable
  integration. Match the versions, not stale 0.x documentation.
- Trace the backend implementation through its return statements and callers. Confirm
  signatures, defaults, actual return type/shape, optional branches, exceptions and side
  effects. An annotation/docstring is not proof. For training, check validation on/off,
  save on/off, resume and pretrained/raw/EMA selection; never infer checkpoint paths from
  undocumented results. Use the supported public API or fix the backend contract upstream.
- Never invent APIs, class names, YAML fields or CLI flags. Never duplicate the Agent schema,
  registry, Packet types, UDT or execution engine. Do not bypass access controls.
- Preserve model behaviour during refactors: training schedules/accumulation, preprocessing,
  thresholds, coordinate systems and checkpoints are not packaging concerns. Document and
  test intentional behaviour changes separately.
- If dependencies, network or tooling are unavailable, use the playbook's fallback evidence
  ladder. Do not claim that static inspection, stubs or skipped tests establish compatibility.

## 2. Choose Template boundaries

- One ordinary Template consumes and returns one DataContainer. Choose a static Template
  for meaningful packet processing, validation, resource ownership, training, validation,
  inference, export or other side effects. Use dynamic wrappers for faithfully introspectable
  library callables, not to hide domain-specific transformation logic behind arbitrary kwargs.
- Break train, validate, infer and export into composable Templates with explicit contracts;
  do not train on every inference call. Use backend APIs rather than subprocesses.
- Use Agents/SubAgents and built-in split/merge operations for orchestration. Verify their
  names, list/copy/order/ownership semantics against the installed version; follow §0.
- Long-running training/export/validation may block a Template call: document duration,
  resource needs, progress, cancellation and failure semantics. Log start, meaningful progress
  and completion using backend callbacks where supported. Do not invent async execution or
  spawn unmanaged workers. Scale complete jobs/Agents through supported runtimes or delegate
  distributed training to the backend; do not assume individual stateful Templates can be
  independently replicated or migrated without explicit state/transport semantics.

## 3. Attributes, discovery and metadata

- Use validated Pydantic TemplateAttributes with Field bounds, Literal/enums and model
  validators. Preserve inherited settings; mutable defaults use default_factory. Keep
  validated attributes distinct from mutable runtime state. Validate options early.
- Reuse large backend Pydantic configs where feasible; otherwise mirror supported fields
  and defaults, with a single translation boundary. Test defaults/constraints against the
  actual backend, including positional/keyword forwarding and None meaning “backend fallback”
  rather than a literal value. Document every intentional override.
- Use the public sinapsis facade; deeper imports only when a necessary supported contract
  has no facade export. Do not use removed fields such as modified_by_templates.
- Document public Templates and each attribute with Google-style docstrings (Attributes:
  name (type): meaning, units, constraint, default). Verify inspector output with sinx.
  Template docs describe inputs, effects, outputs, resource lifecycle and example use.
- Register every discoverable Template in the lazy templates/__init__.py lookup and __all__.
  Check class name collisions, metadata, output type, categories and tags. Reuse existing catalogue terms and shared tag definitions. Use a helpers/tags.py module or StrEnum only where justified by the package convention and actual reuse.
- The distribution name uses sinapsis-<name>, the import package sinapsis_<name>. Prefer an
  installed editable package for development. ADDITIONAL_TEMPLATE_PATHS is a version-sensitive
  path-based discovery mechanism, not a substitute for importability or __all__.
- Dynamic wrappers must test generated name/suffix, sub-model/defaults, all configured
  arguments and callable selection. Reject arbitrary kwargs if supported. Consult the
  playbook for known 1.0.0 schema-generation failure modes.

## 4. Execution across containers and resource lifecycle

- Design for a single call, finite stream/generator, repeated loop and (when supported)
  continuous/forever loop. A new DataContainer need not inherit previous generic_data,
  even when the same Template instance executes repeatedly. Inspect real Agent modes and
  reset boundaries; no assumptions about exact runtime flag names.
- A one-shot Template (e.g. training decorated with execute_template_n_times_wrapper) may
  publish a result only on the first container. **State that arrives once must be retained
  by the consumer** when the runtime reuses its instance and the contract permits it.
  Missing on subsequent containers is not an error if a valid cached result exists.
- Explicitly define whether an upstream value is persistent run state (checkpoint, fitted
  transform, vocabulary) or per-container data (predictions, current request). Cache only
  the former. Missing first required value for a work-bearing container is an actionable
  error; a present but invalid replacement is an error, never silently stale fallback.
- Empty/non-applicable containers may carry important state. Capture incoming persistent
  metadata before an early return; defer expensive model loading until first applicable
  input. Alternatively prove metadata reaches the same consumer on an applicable container.
- Reuse initialized models/clients. Validate/load replacements before committing new state;
  track revision as well as path (same filename can be overwritten) and loading options.
  Do not mark a failed load as current. Decide and test whether explicit fixed sources
  are immutable for the run or refreshed. If concurrency is supported, synchronize safely
  or isolate instances; do not assume a model is reentrant.
- Use installed reset/shutdown/update signatures. Release only owned resources, including
  owned device tensors/models/clients; do not globally purge state. GPU allocator cache
  management is optional, backend-specific and not a substitute for releasing references.
  Clear cached source and model state at run/reset boundaries, test repeated runs.
- In local reused instances, caching persistent results is appropriate. Across processes,
  replicas or reconnects, use durable artifact references and supported runtime state
  facilities; never rely on a Python object cache surviving redistribution.

## 5. Data contracts and Template-to-Template handoff

- Use typed Packets; preserve unrelated data, container and packet identity, sources,
  embeddings, annotations and metadata. Append derived annotations unless replacement is
  explicitly intended. Ordinary Templates return one DataContainer. Do not return bare backend
  results or discard other modalities; if intentionally filtering/replacing, document the
  resulting packet and identity contract.
- Publish untyped structured results in the producer's instance namespace using the
  framework helper (1.0.0: self._set_generic_data(container, item)). A consumer takes
  an explicit validated source-key attribute (e.g. weights_generic_key for checkpoints)
  set to the upstream **template_name**, not class_name or immediate template_input.
  Read via self._get_generic_data(container, key); verify helper signatures and missing-key
  behaviour. Check membership explicitly when absence differs from an invalid value.
- Define the result schema (Pydantic record or equivalent typed structure), required keys,
  units, optional values, ownership and overwrite policy. Example: training publishes
  best_model/last_model, validation publishes metrics under its own key, inference consumes
  the training key even if validation or readers intervene. Do not overwrite training output.
- Exchange UDT-compatible values; use JSON-compatible records for generic_data where possible.
  Typed packet payloads may use native arrays/tensors/dataframes supported by codecs. Never
  exchange live models, sockets or unsupported Python objects. Validate
  checkpoint existence and trust before loading; local absolute paths are meaningful only
  where accessible. Use supported artifact references for remote jobs. Make alternate
  configured weights versus upstream key mutually exclusive; never guess which to prefer.
- Validate shapes, layout, dtype, ranges, colour order and bbox coordinate units. Honour
  packet.color_space, convert once, document explicit fallback when absent, and verify it
  with the actual reader/version. BoundingBox is top-left x/y plus width/height in expected
  frame units; convert backend xyxy/normalized/resized coordinates explicitly.
- Batch within resource bounds, preserve order/cardinality and packet/result association;
  test non-square images, negative strides, mixed metadata and no-result cases. Avoid
  silently truncating zip; require matching lengths. Use built-in fan-out/fan-in where needed.
- Treat both weights and datasets as untrusted inputs. Inspect backend cache loading
  (pickle, NumPy allow_pickle, torch.load, unsafe YAML), archive extraction and path handling;
  refuse untrusted executable caches/checkpoints, prefer non-executable formats or rebuild
  caches from trusted raw files. Never enable arbitrary remote code or unsafe deserialization
  just to make a model load. Reuse verified backend downloads/cache and offline support.

## 6. YAML configs and sinx

- Ship runnable configs inside the import package's configs directory for every public
  static Template and representative dynamic families/workflows. Include real readers and
  downstream consumers; test empty-first/metadata-only/second-container flows, not only schema.
- Use unique template_name, class_name, template_input and attributes. Start with the
  installed InputTemplate convention; use explicit dependencies, supported split/merge
  keys and canonical generic_agent_schema_builder. Do not insert generated OutputTemplate
  or derived graph fields manually.
- Distinguish Agent YAML from backend dataset/training config. Document prerequisites,
  relative paths, optional extras, outputs, modes and environment variables; no secrets or
  personal paths. Expose installed config resources to consumers without a repository clone.
- Use sinapsis-cli in the same uv environment as local Templates. Prefer explicit local
  execution (sinx-venv or sinx local). sinx-api and sinx-cloud address configured API/Cloud
  resources; verify exact commands, flags and profiles with installed --help.
- Authorized remote jobs, data uploads or publishing are separate actions; do not perform
  them just to validate local code. Local package installation is not catalogue registration.

## 7. Python, logging and quality

- Write modern typed Python: built-in generics, unions, pathlib and collections.abc; enums only when needed,
  immutable internal records as frozen slotted dataclasses; Pydantic for validated models.
  Keep methods small, single-purpose and annotated; avoid unnecessary future imports,
  UTF-8 headers, broad catches, blanket Any/casts/ignores and mutable defaults.
- Use self.logger in Templates with a preformatted message (f-string when interpolating).
  This works with loguru and the standard logger selected by SINAPSIS_LOGGER=standard;
  do not mix their incompatible interpolation syntaxes. Use self.instance_name, not
  self.class_name() for identity (1.0.0 class_name can produce ABCMeta).
  Elsewhere in Sinapsis code use `from sinapsis.logging import sinapsis_logger` with preformatted messages; do not introduce a competing logger. For new environment variables use `EnvVarEntry` from `sinapsis.env_vars` and the existing environment configuration pattern.
  No application print, root logger setup or sensitive/large payload dumps.
- Fail early with actionable exceptions; catch only recoverable errors and chain context.
  No import-time downloads/model construction/device probing. Ensure lazy discovery does
  not import costly optional dependencies.
- Use Ruff, pre-commit, pytest/coverage, ty and deptry according to repository policy;
  exclude generated files, not source/tests. Fix diagnostics rather than suppressing them
  indiscriminately. Deptry import-to-distribution mappings must match actual metadata
  (e.g. historic yolo import versus glassbox-yolo distribution, not assumed for modern API).

## 8. Packaging, uv and release

- Use PEP 621 pyproject.toml; Hatchling for new pure-Python packages unless the repository
  requires another backend. Use uv for dependency management; no parallel requirements.txt
  or setup.py. Declare direct runtime imports, compatible bounds, relevant keywords and
  real classifiers. Follow locking policy; uv lock and uv sync --locked, never hand-edit lock.
- Consumer-only optional features in project.optional-dependencies; developer tooling in
  dependency-groups.dev and heavy tests in a declared integration group if needed.
  CI must actually install pytest and any requested groups/extras; never use undefined test extras.
- Keep code and installed YAML/assets under src/<import_name>. Wheel/sdist include package
  resources, metadata and license; wheel does not ship tests, CI, AGENTS/CLAUDE, contributor
  docs, weights, datasets or smoke scripts. Use package-first install docs.
- PyPI is default for ordinary dependencies. Use named explicit Sinapsis indexes with
  tool.uv.sources for packages hosted there. Use the right index, correct auth/config;
  no embedded credentials, universal private defaults or unsafe index overrides.
  Wheel metadata does not propagate uv source mappings; document consumer install setup.
- Respect original third-party licenses and attribution. Official compatible 1.x packages
  commonly use MIT OR Apache-2.0. Resolve actual copyright holder and year with maintainers;
  never release a <COPYRIGHT HOLDER> placeholder or replace upstream notices.
- Verify bundle from clean installed wheel (outside checkout, no PYTHONPATH/editable masking):
  imports, discovery, packaged configs/license and minimal execution; ensure release workflow
  scripts actually exist. Inspect sdist/wheel and run twine check. Build no-sources where appropriate.
- Follow authorized release procedures, registry visibility and provenance. Prefer upstream
  PyPI; temporary third-party distribution requires approval and unique version. Check current
  sinx-cloud package publish instructions and use dry-run in the owning checkout; remote release
  actions require authorization. No force-push or unrelated changes to an open PR.
- README is package-first (uv add, supported Python, real examples). Reuse root development, contribution, release, CI and pre-commit policies. Do not generate package-local contributor guides, changelogs, workflow files, Python pins or ignore files by default; retain existing exceptions and add only what the package actually needs. Keep shared instructions at the monorepo root; CLAUDE.md imports this file rather than duplicating it.

## 9. Testing, CI and definition of done

Do not equate a clean lint/build with a usable Template.

- Use real framework classes, metadata, schema, Packet contracts and discovery. Mock only
  costly/external backend boundaries by default. Fakes prove logic, not backend compatibility.
  Test actual supported backend with tiny CPU fixtures and at least one real Agent execution
  where feasible; explicitly mark real backend/network/GPU tests and prerequisites.
- Test defaults/bounds, translation/return contracts, empty input, validation, source errors,
  batch/order, colour/shape/coordinates, preservation and serialization, caching/reset/reload,
  failed replacement and cleanup. For branches, verify shallow/deep mutation isolation and
  merge conflicts with actual split/merge operations; for remote boundaries, test real UDT
  encode/decode fidelity and artifact resolution. Assert consumer behavior on new containers from a
  one-shot producer, including metadata-only first container, later missing key, changed
  revision at same path, malformed new value and a fresh Agent run.
- Verify every representative config with canonical schema and actual model attributes;
  execute meaningful multi-container graph with real discovery and relevant reader. Test
  high-risk transformations with targeted mutations. Mark and distinguish skipped contract
  tests; a release CI lane must require the backend and fail if missing.
- Run configured hooks, type/dependency checks, tests, wheel build/install and docs smoke
  as applicable. Review diff, keep changes focused, include tracked required scripts/configs.

Before completion:
- [ ] Actual framework/backend versions and all called contracts confirmed or explicitly unverified.
- [ ] Graph/data contracts, Template boundaries, attributes, metadata, ownership, transport, lifecycle and multi-container behavior correct.
- [ ] Backend defaults/returns, trust boundaries, state handoff, regression tests and real execution checked.
- [ ] All shipped YAMLs validate; representative Agent jobs execute; discovery works from installed package.
- [ ] uv/dependency groups, indexes, package contents, license and install docs coherent.
- [ ] Diff reviewed, no unrelated behavior change or secrets; applicable checks run and results recorded.

### Required final report

Use this structure at task completion; never mark unrun checks as passing:

- **Changes:** behavior, files/configs and compatibility implications.
- **Contracts verified:** framework/backend versions, source paths or documentation, observed return shapes and real-versus-stub execution.
- **Checks:** exact commands and results (pass/fail/skip, with counts where available); include multi-container, config and installed-wheel checks when applicable.
- **Not verified / blockers:** missing tools/access/dependencies, skipped tests, stand-ins and remaining risks. Specify what needs real CI or maintainer validation.
- **Release impact:** docs/changelog, dependency/lock changes, migration/registry implications; no publication claim unless actually authorized and performed.

## AI-assistant integration

For consumer-facing MCP and Agent Skills work, see [AI assistant onboarding](docs/ai-assistants/README.md) and [the skills index](SKILLS.md). Keep these separate from monorepo-only instructions. Reuse the existing SDK, API, Inspector, runtime and package metadata; do not change existing Python packages unless an essential missing interface is demonstrated. Preserve permission boundaries, explicit execution backends, and the target environment. For new code use Python 3.13, Ruff, Google-style docstrings, Pydantic boundary models and frozen slotted dataclasses where appropriate. Use the existing `EnvVarEntry` and `sinapsis_logger` public interfaces (§7), verifying their version-specific behaviour before use.
