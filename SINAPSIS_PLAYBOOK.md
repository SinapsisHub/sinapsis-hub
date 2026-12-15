# SINAPSIS_PLAYBOOK.md — implementation recipes

Repository-root companion to [AGENTS.md](AGENTS.md), for Sinapsis monorepo development. Do not copy this file into packages or consumer projects. External developers use the portable [Agent Skills](SKILLS.md) and [optional consumer instructions](docs/ai-assistants/README.md). Examples illustrate Sinapsis 1.x conventions; verify every installed API, especially lifecycle and dynamic wrapping. The historical 1.0.0 observations below are debugging clues, not guarantees for other versions. Do not treat syntax validation as runtime verification.

## 0. Architecture: from computation to exchange

### Required reading

Use the official documentation as the architectural reference. Verify names, signatures,
capabilities and edge cases against your installed release (the latest documentation need
not describe the exact version in your lockfile).

| Concept | Reference | Design question |
|---|---|---|
| System architecture | [Sinapsis Architecture](https://docs.sinapsis.tech/docs/latest/architecture/system/overview) | Which layer owns the problem? |
| Computation graph | [Agents](https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/agents), [Agent Model](https://docs.sinapsis.tech/docs/latest/architecture/models/agent-model) | Which operations depend on which data? |
| Transformations | [Templates](https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/templates), [Template Model](https://docs.sinapsis.tech/docs/latest/architecture/models/template-model) | What does one node consume, change and produce? |
| Data model | [DataContainers and Packets](https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/data-containers) | Which typed packets represent this problem? |
| Exchange | [Universal Data Transport](https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/universal-data-transport), [UDT Architecture](https://docs.sinapsis.tech/docs/latest/architecture/transport/universal-data-transport) | Does data cross an execution environment? |
| Representation | [Wire format and exchange envelopes](https://docs.sinapsis.tech/docs/latest/architecture/transport/wire-format) | Which wire version, envelope and codec contract applies? |

The transport section also provides [Payload Codecs](https://docs.sinapsis.tech/docs/latest/architecture/transport/payload-codecs) and [Protocol Implementation](https://docs.sinapsis.tech/docs/latest/architecture/transport/protocol-implementation) specifications. Read these for custom types or external protocol clients, not as a prerequisite
to creating a simple local Template.

### Architectural model

```text
Agent = graph of computations and dependencies
    |
    +-- Template = semantic transformation
           |
           +-- DataContainer (common graph boundary)
                 +-- typed DataPackets
                 |     +-- payload/content
                 |     +-- metadata, annotations, identity
                 +-- container-level metadata/results

If crossing an execution boundary:
    DataContainer -> supported UDT representation -> selected transport/storage
                  -> decode -> DataContainer
```

Treat the graph, semantic data and external exchange as independently evolving contracts.
Templates have no obligation to become HTTP endpoints, queue consumers or codec implementations
simply because an Agent is deployed remotely. The runtime owns graph scheduling; the transport
layer owns byte movement; ordinary Templates own domain operations.

Design the Agent first. A detector should not open a source directory, train a model,
draw boxes and save output if the graph can use a reader, inference, visualization and
writer independently. A backend that naturally performs an atomic operation should not
be split into artificial Templates merely to increase node count. Reuse existing Templates
when they express the required behavior.

### Data representation decision table

| Requirement | Preferred semantic representation |
|---|---|
| Image inference, detection or segmentation | Existing ImagePacket; enrich with supported annotations, retain original content unless transformation is intended. |
| Audio or text | Appropriate AudioPacket or TextPacket with supported content and relevant metadata. |
| Structured tables/time series | Existing dataframe/time-series packet where supported; preserve schema and index semantics. |
| Files/large checkpoints | FilePacket or supported artifact reference where appropriate; validate accessible location and provenance. |
| Scalar metrics or structured run results | Validated, namespaced generic_data result; document field types, units and required keys. |
| Domain-specific typed content not supported by existing packets | Framework-supported extension, stable schema/identifier and compatible codec if transmitted; test availability at both ends. |

The table describes design choices, not a full installed field inventory. Inspect the
concrete packet and annotation models before importing them. A container can mix different
packet collections, can hold only metadata, or be empty. Do not coerce everything into
images, dicts, JSON strings or bytes. Use typed annotations rather than backend-specific
detection lists whenever downstream Templates already consume the typed form.

Declare these details for each public Template in docstrings/README and tests:

- Required input packet kinds, fields, content type/layout/units; optional input and empty-input outcome.
- Output packet kinds, which data is added/changed/removed, and whether it is in-place
  enrichment or newly derived data; which identity/provenance fields are retained.
- Generic-data result key/schema, retained per-run state versus per-container result,
  error/skip behavior, resource ownership and execution side effects.
- Local/remote assumptions, optional codecs, external artifact lifetime and prerequisites.

### Explicit branching and ownership

```text
Agent input -> Read -> Split
                        |\
                        | +-> Detect (adds annotations) ---+
                        +---> Embed (adds embeddings) -----+-> Merge -> Output
```

DataSplit and DataMerge are the conceptual operations in the architecture docs;
the installed 1.x classes may use different implementation names (older integrations
use SplitDataFlow and MergeDataFlow). Resolve them through actual Template discovery.
Do not rely on implicit fan-out via multiple edges sharing the same reference.

| Situation | Copy/merge decision |
|---|---|
| Both branches strictly read existing payloads | A shallow split may avoid expensive copies; verify actual shared objects. |
| Either branch mutates pixels, packet fields, annotations or nested metadata | Deep copy or an explicitly isolated derived-packet strategy before mutation. |
| Multiple branches add results that will be merged | Pick supported merge semantics; namespace results and test duplicate packet and conflict handling. |
| Large tensors or image batches | Bound memory; avoid gratuitous copying; benchmark the actual graph if needed. |

A shallow copy may still alias images, arrays, annotations and nested generic_data.
A new container identifier does not prove isolation. Do not rely on branch execution order,
or assume mutation to shared objects is synchronized or visible across workers. Deep copy
has memory and latency costs; verify backend-specific payload handling. Tests should run
the real split/merge implementation with two branches, mutate a nested value in one branch,
assert the other branch's expected behavior, and check deterministic merge semantics.
Do not hand-write a merge algorithm to compensate for unexplored framework behavior.

### UDT: semantic data, wire format, payload codecs and artifacts

The local case passes Python objects where supported. At a process, service, machine or
persistence boundary, use the installed protocol implementation to encode the container,
exchange the encoded value and reconstruct the receiver's semantic data. Keep application-
level event/API envelopes distinct from the versioned wire representation.

The current docs describe MessagePack framing and specialized representations such as
binary numeric arrays, Arrow for tabular data and Protobuf for structured custom payloads.
Those are codec/representation choices, not substitutes for the DataContainer contract;
verify supported adapters, schema versions and optional dependencies at both endpoints.
Do not JSON-encode an image or tensor just to make it transportable, invent a private
wire envelope, or add pickle/cloudpickle as a fall-back for an unsupported payload.

For large payloads, prefer supported external artifacts when the runtime provides them
(e.g. an ArtifactRef). The documented reference carries identity, size, digest, type and
location information; use installed constructors and resolver/transport APIs, not a
handmade dictionary posing as a framework artifact. Verify permissions, retention,
availability to the receiving job, integrity, bounded materialization and safe cleanup.
An absolute file path that works in one process is not a portable checkpoint reference.

For a Template intended to work across a runtime boundary, test actual UDT serialization
and reconstruction: packet kinds, IDs, annotations, source information, structured results,
array dtype/shape/content and any artifact resolution. Test malformed/unsupported data,
resource limits and compatibility errors at the actual boundary. If the codec or transport
is not installed, document static checks and the real integration test still required.
A working local Agent is not proof that a distributed Agent works.

### Architecture review before implementation

Document a small graph, each node's semantic data contract, where run-scoped state lives,
branch ownership, and local/remote boundaries. Reuse framework primitives. For a change to
an existing package, verify downstream consumers and preserve already-published semantic
contracts. A package can pass build and lint while still breaking its enclosing Agent.


## 1. Repository and distribution design

A conventional Template distribution under `packages/python/<category>/` has the following package-local structure. Match the closest existing integration; the illustrative name is not a published distribution.

```text
sinapsis-example/
  pyproject.toml
  uv.lock                       # where the repository's locking policy requires it
  LICENSE-MIT
  LICENSE-APACHE
  README.md
  src/sinapsis_example/
    __init__.py
    templates/
      __init__.py                # lazy public Template lookup
      count_images.py
    helpers/                    # only when needed
      __init__.py
      tags.py                   # if shared tags are useful
    configs/
      count_images.yaml          # installed example resource
  tests/
```

`AGENTS.md`, `CLAUDE.md`, `SINAPSIS_PLAYBOOK.md`, `SKILLS.md`, `skills/` and AI-assistant onboarding live at the monorepo root (or its shared documentation directories), never inside each distribution. Reuse the existing root CI, Git ignore, pre-commit, development and release policies. Do not create package-local `.github/workflows/`, `.pre-commit-config.yaml`, `.python-version`, `.gitignore`, `CONTRIBUTING.md` or `CHANGELOG.md` merely because a package is new. Preserve any existing package-specific files and add new ones only when justified by a real package requirement.

A separately owned external project may have its own repository configuration and optional assistant instructions, but these are not Sinapsis package requirements. Use only the structure needed for the integration. Existing example configs, metadata, Inspector and registry supply discovery; no extra AI-specific package manifests or skills are required.

- Distribution `sinapsis-example` imports as `sinapsis_example`; the prefix and `templates` submodule matter for discovery. Retain published names and existing workspace layout.
- Put library code and installed assets under `src/<import_name>/`. Include runnable example YAMLs in `configs/`; exclude tests, dev scripts, CI, instruction files, contributor docs, caches, weights, datasets and secrets from the wheel and minimal sdist.
- No import-time downloads, model construction, device probing or root logger configuration. Use the existing Sinapsis CLI instead of adding a package-specific command without a separate need.
- Honor the package's license and attribution. Replace any <COPYRIGHT HOLDER> placeholder with the authorized legal holder and correct year before release; preserve upstream copyright notices. New compatible official 1.x packages commonly use `MIT OR Apache-2.0` with both license files; third-party code and weights retain their own licenses.

## 2. pyproject.toml and uv

Use one PEP 621 `pyproject.toml` as the source of metadata, dependencies, build and tool policy.
Use Hatchling for new pure-Python packages unless the repository or extension requires another
backend. Do not introduce `setup.py`, `requirements.txt` or parallel dependency definitions.

Example baseline (replace name, version, metadata and dependencies with the actual integration;
honor existing package bounds and repository-wide tool versions):

```toml
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[project]
name = "sinapsis-example"
version = "0.1.0"
description = "Sinapsis Templates for the example integration."
readme = "README.md"
requires-python = ">=3.13"
license = "MIT OR Apache-2.0"
license-files = ["LICENSE-MIT", "LICENSE-APACHE"]
keywords = ["sinapsis", "ai", "templates"]
classifiers = [
    "Intended Audience :: Developers",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.13",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
dependencies = ["sinapsis>=1,<2", "pydantic>=2.11,<3"]

[project.urls]
Documentation = "https://docs.sinapsis.tech/"

[dependency-groups]
dev = [
    "pytest>=8.3,<10",
    "pytest-cov>=6,<8",
    "pyyaml>=6.0.2,<7",
    "ruff==0.15.0",
    "ty",
    "deptry",
    "twine>=6,<7",
    "sinapsis-cli>=1.0.2,<2",
]

[tool.hatch.build.targets.wheel]
packages = ["src/sinapsis_example"]

[tool.hatch.build.targets.sdist]
include = [
    "/src/sinapsis_example",
    "/pyproject.toml",
    "/README.md",
    "/LICENSE-MIT",
    "/LICENSE-APACHE",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = ["integration: real backend or end-to-end Agent tests"]

[tool.coverage.run]
source = ["sinapsis_example"]
branch = true

[tool.ruff]
line-length = 120
target-version = "py313"
extend-exclude = ["runs", "output", "dataset", "trained_models"]

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "UP", "B", "T20"]

[tool.ruff.lint.pydocstyle]
convention = "google"

[tool.ruff.format]
quote-style = "double"
```

- Declare all direct runtime imports and backend dependencies with compatible bounds. Lock transitive versions in uv, not package metadata. Narrow Python/platform claims when actual backend support requires it.
- Use published extras only for optional **consumer features** (e.g. export/demo); put developer tools in `dependency-groups.dev` and heavy test dependencies in an optional `integration` group. Make optional-import errors actionable and keep discovery lightweight.
- Never install an undefined `.[test]` extra in CI. Sync declared groups and requested extras; avoid all-extras if backends conflict.
- Use `uv add`, `uv add --dev`, `uv add --group integration` and `uv add --optional export` as applicable. Review metadata/lock changes. Use `uv lock` then `uv sync --locked`; follow the repository/workspace lock policy. Never hand-edit a lock.
- For unpublished dependencies, use a temporary editable source override or locally built wheel in a separate environment. Do not commit machine-local paths or mutable Git sources. Use `uv run --no-sync` only in a deliberately prepared environment, not to hide lock drift.

Typical development, once the package dependencies resolve:

```bash
uv python install 3.13
uv sync --locked                 # initial creation: uv lock, then uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov
uv run ty check src
uv run deptry src
uv build
uv run twine check dist/*
```

Run existing repository-level pre-commit hooks from the repository root if configured; do not generate package-local hook configurations or pin files.

Run `uv sync --locked --group integration --extra export` only if those groups/extras exist and
are appropriate. In a deliberately separate CPU PyTorch test environment, use the group's
constraints with e.g. `uv pip install --torch-backend cpu --group dev -e .` and
`uv run --no-sync pytest`; use native macOS wheels or the correct CUDA backend where appropriate.
Do not change the production dependency graph simply to accommodate the local test device.

### Distribution-to-module mapping

Use deptry's distribution-name-to-import-name map only when actual distribution metadata
does not resolve the import. For an older backend shipping `yolo` under the distribution
`glassbox-yolo`:

```toml
[tool.deptry.package_module_name_map]
glassbox-yolo = "yolo"
```

Modern Glassbox versions importing `glassbox_yolo` may not require that override. Inspect
`importlib.metadata.packages_distributions()` and actual imports before adding a map.
See [deptry configuration](https://deptry.com/usage/).

### Package indexes and dependency source policy

PyPI is the default for normal public dependencies. For packages actually hosted by Sinapsis,
use the proper named index and explicit package mapping. Example, conditional on a temporary
third-party detector distribution being hosted on the Sinapsis dependencies registry:

```toml
[tool.uv.sources]
glassbox-yolo = { index = "sinapsis-dependencies" }

[[tool.uv.index]]
name = "sinapsis-dependencies"
url = "https://pypi.sinapsis.tech/simple/"
explicit = true
```

- The mapping above is conditional on that dependency actually being hosted there; remove it and relock when using the supported official PyPI release. For community packages, use the separate `sinapsis-community` index at `https://community.pypi.sinapsis.tech/simple/` when appropriate.
- Discover authorized private indexes with `sinx-cloud packages indexes` and check `sinx-cloud packages login --help`. Never put credentials in URLs or make private indexes the universal default. Keep `explicit = true` and map only intended dependencies.
- For 401/403 or ordinary dependencies missing (e.g. Hatchling), inspect inherited `UV_INDEX`, `UV_INDEX_URL`, `UV_EXTRA_INDEX_URL`, `UV_DEFAULT_INDEX` and uv config without printing secrets. Correct the index/authentication; do not bypass access restrictions or dependency-confusion protections.
- Wheel metadata does not propagate `tool.uv.sources`. Document consumer-specific mappings for temporary non-PyPI dependencies; verify a clean consumer install.

## 3. Static Templates and discovery

Prefer public facade imports, e.g.:

```python
from sinapsis.template import Template, TemplateAttributes, TemplateAttributeType, UIPropertiesMetadata, OutputTypes
from sinapsis.data_transport import DataContainer, ImagePacket, ImageAnnotations, ImageColor, BoundingBox
from sinapsis.agent import generic_agent_schema_builder
```

Confirm actual exports before use. Only use a `sinapsis_core` path when a required supported
feature has no facade export; document why and cover that dependency. For example, check the
public `sinapsis.template.execute_template_n_times_wrapper` export in the 1.0.0 facade; Input/Split/Merge
are normally resolved by class name in Agent configs. Do not import unused
names, private implementation details or fields from old docs (e.g. `modified_by_templates`).

Every public static Template is exposed through the package's lazy `templates/__init__.py`.
Maintain the existing lookup and `__all__`; check for globally colliding class names. Example:

```python
import importlib
from collections.abc import Callable

_root_lib_path = "sinapsis_example.templates"
_template_lookup = {"CountImages": f"{_root_lib_path}.count_images"}


def __getattr__(name: str) -> Callable:
    """Resolve a public Template only when it is requested."""
    if name in _template_lookup:
        module = importlib.import_module(_template_lookup[name])
        return getattr(module, name)
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup)
```

When tags need to be shared across Templates, follow the existing package convention (for example, a `StrEnum` in `helpers/tags.py`). Do not create a helper module or enum solely to satisfy a scaffold:

```python
from enum import StrEnum


class Tags(StrEnum):
    """Catalogue tags for the integration."""

    IMAGE = "image"
```
Use existing UI category/tag conventions and correct `OutputTypes` for the Template's function;
metadata is part of discovery/catalogue and documentation, not cosmetic. Test lazy discovery;
do not eagerly import heavyweight frameworks when listing Template names.

### Static Template contract

An ordinary Template processes one `DataContainer` and returns one `DataContainer`.
Use a static Template when integrating a real operation that needs packet conversion,
filtering, batching, training, state, side effects or domain validation. Example
`templates/count_images.py`:

```python
"""Count image packets without modifying them."""

from pydantic import Field
from sinapsis.data_transport import DataContainer
from sinapsis.template import (
    OutputTypes,
    Template,
    TemplateAttributes,
    UIPropertiesMetadata,
)

from sinapsis_example.helpers.tags import Tags


class CountImagesAttributes(TemplateAttributes):
    """Configure image counting.

    Attributes:
        output_key (str | None): Generic-data key for the count. Defaults to
            None, which uses the Template instance name.
    """

    output_key: str | None = Field(default=None, min_length=1)


class CountImages(Template):
    """Count image packets, storing an integer while preserving the container."""

    AttributesBaseModel = CountImagesAttributes
    UIProperties = UIPropertiesMetadata(
        category="Data",
        output_type=OutputTypes.MULTIMODAL,
        tags=[Tags.IMAGE],
    )
    attributes: CountImagesAttributes

    def execute(self, container: DataContainer) -> DataContainer:
        """Store the count of image packets under the configured output key."""
        key = self.attributes.output_key or self.instance_name
        container.generic_data[key] = len(container.images)
        return container
```

This is an illustrative minimal Template; confirm category/metadata conventions in the target
package. Only override `__init__` if initialization is needed; always call the superclass.
For stateful Templates, inspect `reset_state`, `_shut_down` and update hooks in the installed version.
Use Pydantic `Field`, `Literal`, enums only when useful, and field/model validators for constraints and mutually
exclusive options. Preserve inherited `TemplateAttributes` config/metadata; do not disable
validation or globally relax protected namespaces to silence warnings. Use `default_factory`
when constructing mutable configuration defaults.

### Discover and inspect before editing

```bash
uv tree
uv run python -c 'from importlib.metadata import version; from inspect import getfile; from sinapsis.template import Template; print(version("sinapsis"), version("sinapsis-core"), getfile(Template))'
uv run sinx-venv templates show-all --names-only
uv run sinx-venv templates docstring CountImages
uv run sinx-venv templates example-config CountImages
```

For a source tree without an installed distribution, the 1.0.0 path loader can discover
an explicitly supplied templates path via ADDITIONAL_TEMPLATE_PATHS (comma-separated paths,
trailing slash in the historical implementation). Inspect its precise path expectations
and ensure the module is importable, exports names in __all__, and lazy attributes resolve.
Do not set global PYTHONPATH as a normal install strategy; editable uv installation is preferred.

Category/tag examples, not a closed taxonomy: the reviewed detector uses category
`Object Detection`, with tags `glassbox_yolo`, `yolo`, `yolo11`, `object_detection`,
`image`, `training`, `validation`, `inference`, `pytorch`, `export`, `onnx`.
The [catalogue](https://docs.sinapsis.tech/docs/latest/templates) also shows categories
such as CSV, Darts, Anthropic, LangChain and SubAgents. Prefer the actual category/tag
values in sibling packages (catalogue labels may not exactly match source). The example
CountImages category is illustrative. In new Templates use the documented Google-style
`Attributes:` section; verify the installed inspector extracts every field, default and
description. In 1.0.0 `class_name()` reportedly returns ABCMeta; use instance_name
and verify against the installed base before relying on class-level metadata.

## 4. Stateful Templates: producer and consumer

### Runtime modes and state ownership

| Mode/concept | What to design for |
|---|---|
| Single execution | One container may include training output and images. |
| Finite generator/stream | Distinct containers can reach one persistent consumer. |
| Loop | Repeated calls can have new inputs or revisited state. |
| Forever loop | Potentially unbounded calls; resource reuse and cancellation matter. |

These are semantic modes, not CLI flag spellings. Verify the actual runtime modes and instance
lifetime using installed Agent/job APIs. Do not assume that each container includes earlier
results. For example, a producer runs once and publishes its checkpoint; the consumer receives
the following independent containers:

| Container | Training metadata | Images | Consumer response |
|---|---|---|---|
| 1 | valid result A | none | Remember A without constructing a model. |
| 2 | absent | batch 1 | Load A, infer. |
| 3 | absent | batch 2 | Reuse A. |
| 4 | new result B | batch 3 | Validate and load B before replacing A. |
| 5 | malformed result | batch 4 | Raise a descriptive error; never silently use A/B. |
| Next run after reset | absent | batch 5 | Require source again. |

If the consumer itself receives no first metadata and the graph may route/drop it, fix the
graph or provide an explicit durable source. Cache persistent run state only in reused
instances; per-container outputs never leak across containers. Across workers/replicas use
a supported artifact/state mechanism rather than a local cache.

### Handoff example

In 1.0.0, `self._set_generic_data(container, item)` writes under the Template's
instance_name and `self._get_generic_data(container, key)` reads the named key.
Inspect implementation for missing-key behavior. The key is the producer's **template_name**,
not its type or the consumer's direct predecessor.

This is a workflow fragment derived from the reviewed Glassbox integration; use the actual
installed wrapper's fields and reader extras, not hypothetical names:

```yaml
agent:
  name: train_validate_predict
  attributes:
    description: Train, validate and infer using the same saved checkpoint.
templates:
  - template_name: Input
    class_name: InputTemplate
    attributes: {}
  - template_name: Train
    class_name: GlassboxYOLOTrain
    template_input: Input
    attributes:
      config:
        data: dataset/data.yaml
        model: yolo11s.yaml
        epochs: 1
        workers: 0
  - template_name: Validate
    class_name: GlassboxYOLOVal
    template_input: Train
    attributes:
      weights_generic_key: Train
      data: dataset/data.yaml
  - template_name: Reader
    class_name: FolderImageDatasetCV2
    template_input: Validate
    attributes:
      data_dir: dataset/input
  - template_name: Infer
    class_name: GlassboxYOLOInference
    template_input: Reader
    attributes:
      weights_generic_key: Train
```

Validation publishes its own result under Validate without replacing Train. Verify the actual
reader forwards metadata, or arrange a separate initialization path. This is illustrative;
the config needs real data, the correct installed packages, verified reader color defaults,
a saving training configuration and suitable compute.

### Compact model-backed example: capture then load

Illustrative lifecycle excerpt for a concrete detector using the public API of the reviewed
downstream Glassbox package. It uses local existing trusted checkpoints, not a download
or remote reference. Adapt to your verified backend. The helper functions for image conversion
and packet annotation are integration-specific, so the excerpt imports those explicitly.
The dataclass revision uses filesystem metadata, adequate for normal atomic checkpoint writes;
use a digest or immutable artifact version if stronger identity is needed. The sample is
not asserted to work with arbitrary releases.

```python
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from glassbox_yolo import GlassboxYOLO, InferenceConfig
from pydantic import Field
from sinapsis.data_transport import DataContainer
from sinapsis.template import (
    OutputTypes,
    Template,
    TemplateAttributes,
    TemplateAttributeType,
    UIPropertiesMetadata,
)

# Implement/test these domain helpers; see section 6.
from .image_helpers import image_to_backend, append_predictions


@dataclass(frozen=True, slots=True)
class Revision:
    path: Path
    modified_ns: int
    size: int
    inode: int

    @classmethod
    def read(cls, source: str) -> Self:
        """Identify an existing checkpoint, including same-path replacement."""
        path = Path(source).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected a checkpoint file: {path}")
        stat = path.stat()
        return cls(path, stat.st_mtime_ns, stat.st_size, stat.st_ino)


class DetectAttributes(TemplateAttributes):
    """Configure a detector that consumes a training result.

    Attributes:
        weights_generic_key (str): Upstream training instance name.
        device (str): Backend compute device. Defaults to cpu.
        use_ema (bool): Load EMA weights when requested. Defaults to True.
        batch_size (int): Maximum images per backend call. Defaults to 8.
    """

    weights_generic_key: str = Field(min_length=1)
    device: str = "cpu"
    use_ema: bool = True
    batch_size: int = Field(default=8, gt=0)


@dataclass(frozen=True, slots=True)
class Loaded:
    revision: Revision
    device: str
    use_ema: bool
    model: GlassboxYOLO


class Detect(Template):
    """Detect objects with the source received from the training Template."""

    AttributesBaseModel = DetectAttributes
    UIProperties = UIPropertiesMetadata(category="Object Detection", output_type=OutputTypes.IMAGE)
    attributes: DetectAttributes

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self._source: str | None = None
        self._loaded: Loaded | None = None

    def _capture_source(self, container: DataContainer) -> None:
        """Remember valid metadata, even when this container has no images."""
        key = self.attributes.weights_generic_key
        if key not in container.generic_data:
            return
        item = self._get_generic_data(container, key)
        path = item.get("best_model") if isinstance(item, Mapping) else None
        if not isinstance(path, str) or not path:
            raise ValueError(f"{key}: expected a saved best_model path")
        source = Revision.read(path)
        self._source = str(source.path)

    def _model(self) -> GlassboxYOLO:
        """Load a replacement before swapping the successfully loaded state."""
        if self._source is None:
            raise ValueError(f"No checkpoint received from {self.attributes.weights_generic_key}")
        revision = Revision.read(self._source)
        device, use_ema = self.attributes.device, self.attributes.use_ema
        current = self._loaded
        if current and (current.revision, current.device, current.use_ema) == (revision, device, use_ema):
            return current.model
        # Trust/provenance must already be established for these local artifacts.
        candidate = GlassboxYOLO.from_pretrained(revision.path, device=device, use_ema=use_ema)
        if Revision.read(self._source) != revision:
            raise RuntimeError("Checkpoint changed while loading")
        self._loaded = Loaded(revision, device, use_ema, candidate)
        # Old Python references fall out of scope; backend-specific close if needed.
        return candidate

    def execute(self, container: DataContainer) -> DataContainer:
        """Capture run state and append predictions for applicable images."""
        self._capture_source(container)
        if not container.images:
            return container
        model = self._model()
        batch_size = self.attributes.batch_size
        pending = []
        for start in range(0, len(container.images), batch_size):
            packets = container.images[start : start + batch_size]
            results = model.predict(
                [image_to_backend(packet) for packet in packets],
                options=InferenceConfig(batch_size=batch_size),
            )
            pending.extend(zip(packets, results, strict=True))
        for packet, result in pending:
            append_predictions(packet, result)
        return container

    def reset_state(self, template_name: str | None = None) -> None:
        """Release owned state; check superclass/reset targeting in installed version."""
        self._source = None
        self._loaded = None
```

The example stages the desired source independently of the successfully loaded model. A failed
replacement raises and remains pending for a later retry, not a silent fallback to old weights.
If the backend has close/shutdown, release the replaced/failed model appropriately and ensure
other callers cannot still be using it. The transient memory cost of two models on GPU may
require an explicit unload/reload policy instead of an atomic swap; document downtime and failure
behavior. Drop owned tensors/models first; only use backend-specific cache release when measured
and appropriate. Do not copy reset hooks blindly; verify targeted reset/superclass semantics.

**Producer:** put validated backend options in a Pydantic model and call the public training API.
Check actual result branches, normalize checkpoint paths and verify existence if saving is enabled.
Serialize the result (`result.model_dump(mode="json")`) and publish with _set_generic_data. Apply
execute_template_n_times_wrapper only after checking counter and reset semantics in the installed
source; training is ordinarily once per run. Val/export Templates follow the same source contract
and produce separate results. A consumer that runs before a source exists must either wait under
a documented policy or raise on a work-bearing container. Do not fabricate a checkpoint.

Inspect source rather than trusting return docs: in historical backend versions, run_training
with validation enabled was reported to return a tuple despite a dict annotation; inspect the
actual installed pipeline/trainer and test both branches. Prefer the supported structured
TrainingResult when available, and do not reinterpret a metrics-only result as a checkpoint.
Likewise, test that use_ema=False survives a later train/val call.

## 5. Dynamic wrappers

Use a simple, typed callable as the first smoke test. This is a version-sensitive sketch based
on the historical 1.0.0 wrapping contract. Verify the factory and callable retrieval before
adopting it. Prefer an explicit export allowlist and one callable per smoke.

```python
# backend_ops.py (a representative lightweight typed library module)
def scale(value: float, factor: float = 2.0) -> float:
    """Multiply value by factor."""
    return value * factor


__all__ = ["scale"]
```

```python
# templates/dynamic.py — verify generated names and registration on your version
from sinapsis.data_transport import DataContainer
from sinapsis.template import (
    BaseDynamicWrapperTemplate,
    OutputTypes,
    UIPropertiesMetadata,
    WrapperEntryConfig,
    make_dynamic_template,
)

from sinapsis_example import backend_ops


class ScaleDynamic(BaseDynamicWrapperTemplate):
    """Expose a typed operation through generated attributes."""

    WrapperEntry = WrapperEntryConfig(wrapped_object=backend_ops, allow_arbitrary_kwargs=False)
    UIProperties = UIPropertiesMetadata(category="Data", output_type=OutputTypes.MULTIMODAL)

    def execute(self, container: DataContainer) -> DataContainer:
        """Forward the generated options and publish the result."""
        arguments = self.get_callable_attributes("scale", as_dict=True)
        result = self.wrapped_callable(**arguments)
        self._set_generic_data(container, result)
        return container


def __getattr__(name: str):
    """Generate only the verified public Template name."""
    if name == "scaleWrapper":
        return make_dynamic_template(name, ScaleDynamic)
    raise AttributeError(name)


__all__ = ["scaleWrapper"]
```

Route scaleWrapper through the root templates/__init__.py lazy mapping. The sample assumes
the default Wrapper suffix and callable method name; inspect the generated class and example
config, and verify a non-default factor is forwarded (e.g. value=3, factor=4 gives 12).
Do not guess the generated YAML submodel key: obtain it from sinx example-config and inspect
the generated Pydantic model. Test wrong fields fail. This example has not been executed
against a live 1.x runtime.

Historical 1.0.0 cautions (recheck installed version):
- Module exports and exclusion lists determine which callables are wrapped; generated names
  commonly append Wrapper; do not use wrapped names containing the suffix internally.
- Inspect constructor submodels, method_names_to_inspect, additional_callables_to_inspect,
  exclude_method_attributes, signature_from_doc_string, parse_entire_mro and force_init_as_method
  on the actual configuration type. Eligibility and naming may differ for classes/functions.
- Missing annotations or unsupported signatures can fail generation. A failed submodel
  build may fall back to a bare BaseModel and silently drop all arguments; testing only
  discovery misses this.
- Multiple additional callables may not all be inspected. Test every generated submodel
  with non-default inputs, and compare recorded call values to the config. Set
  allow_arbitrary_kwargs=False when supported.
- Prefer static wrapping when Pydantic cannot reproduce the backend contract faithfully.

## 6. Packet, colour space and trust contracts

### Reader colour table

Exact emitted metadata is not established by the reader's class name or its library.
The public [reader catalogue](https://docs.sinapsis.tech/docs/latest/templates?package=sinapsis-data-readers)
and [1.0.0 package](https://pypi.org/project/sinapsis-data-readers/1.0.0/) describe readers, but do
not settle every emitted color_space value. Record actual installed version and probe results
in the integration README/tests; the table deliberately marks unknowns.

| Reader/source | Channel order evidence | Packet.color_space |
|---|---|---|
| FolderImageDatasetCV2 | OpenCV-backed; may convert; do not infer BGR solely from CV2 name | Unverified for current installed 1.x; probe |
| CocoDetectionDatasetCV2 / CocoSegmentationDatasetCV2 / CocoKeypointsDatasetCV2 | OpenCV-backed; inspect reader and base class | Unverified; probe each used reader |
| CSVImageDataset | Inspect selected loader and transforms | Unverified; probe |
| VideoReaderCV2 / LiveVideoReaderCV2 | Inspect configured output colour and conversion | Unverified; probe selected options |
| VideoReaderFFMPEG | Inspect output pixel format and conversion | Unverified; probe |
| Raw cv2.imread colour image outside Sinapsis | Normally BGR unless conversion/flags change it | Not a Sinapsis packet; set metadata when constructing one |
| Raw Pillow RGB image outside Sinapsis | RGB only after explicit RGB conversion | Not a Sinapsis packet; set metadata when constructing one |

Probe procedure: create a tiny lossless PNG with a red pixel and a blue pixel in known
positions (e.g. using Pillow). Run the actual reader in an Agent, capture its real packets
before inference and assert shape, dtype, known pixel channel indices and packet.color_space.
Check whether metadata is absent or accurate, not just non-null. For video use known colour
bars with a suitable codec and tolerance. Test the real reader alongside the consumer,
and document the fallback attribute if metadata is absent; do not reinterpret valid metadata.
Use an explicit conversion Template when appropriate.

Check actual ImagePacket/BoundingBox/ImageAnnotations constructors. Normal boxes use x/y
top-left plus w/h; backend xyxy converted in the original image frame, not the letterboxed
frame. Do not assume floats are already normalized; validate range and backend expectation.
Make arrays contiguous after negative-stride slicing/transposes. Test empty detection sets,
non-square shapes, pre-existing annotations, order and exact result count.

### Training defaults and dataset safety

Where an upstream Pydantic model exists, reuse it. Compare field names, defaults and
constraints; for each deliberate override (workers=0 in CPU tests, disable implicit export,
etc.) write a rationale and test. Trace trainer defaults for None, unset, zero and empty
collections separately. Preserve the differences between resume, warm start, raw/EMA weights
and fine-tuning. Keep export separate if training's internal export hides failures.

A legacy YOLO version may read pickled dataset caches (including numpy.load allow_pickle).
Inspect the installed implementation. The reviewed newer PR source writes JSON cache files
and explicitly avoids legacy pickle caches, so do not assume the old vulnerability persists
in all releases. Treat the dataset and cache directory as an input trust boundary: use safe
parsing and trusted weights, rebuild unsafe caches from trusted raw data when supported,
and never enable unsafe deserialization to get a test working. Do not delete user data or
existing cache files without appropriate authorization.


## 7. Agent configs and sinx

Ship a representative runnable YAML for every public static Template and each important
dynamic family or workflow. Multi-step examples should show real interoperability with
existing readers, transformations, visualization and writers, not nonexistent class names.

Example `src/sinapsis_example/configs/count_images.yaml` for the Template above:

```yaml
agent:
  name: count_images
  attributes:
    description: Count image packets in the input container.
templates:
  - template_name: Input
    class_name: InputTemplate
    attributes: {}
  - template_name: Count
    class_name: CountImages
    template_input: Input
    attributes:
      output_key: image_count
```

- Unique `template_name` identifies the instance; `class_name` resolves the implementation; `template_input` points to the upstream instance (list for supported merge cases). Start with InputTemplate; do not manually add generated OutputTemplate or derived fields such as `sorted_templates` or `template_mapping_dict`.
- Validate configs via `generic_agent_schema_builder` and actual attribute models. Confirm injected metadata and graph ordering. Use `generic_agent_schema_builder(config_dict)` rather than a parallel validator. Schema validation is not execution.
- Document inputs, working directory, prerequisites, optional extras, expected outputs and environment variables. Use relative paths or explicit placeholders, no personal paths/secrets. Distinguish Agent YAML from backend dataset/model/training configs; reuse validated backend schemas rather than duplicating parameters.
- Include complete minimal README example; use `importlib.resources.files("<import_name>").joinpath("configs")` to copy installed YAMLs. Consumers should not need a clone. For unpublished source, prefer uv editable installation; use `ADDITIONAL_TEMPLATE_PATHS` only if verified against the installed discovery contract and ensure the import path is available.

### Local consumer and developer workflow

Use the published `sinapsis-cli` distribution (1.x) and install it in the **same Python
environment** as the local Template packages. Example for the illustrative local package (replace the path with its actual location; for a published integration use its verified distribution name):

```bash
uv init --python 3.13 my-agent
cd my-agent
uv add /absolute/path/to/sinapsis-example 'sinapsis-cli>=1.0.2,<2'
# Create or copy count_images.yaml into this project before running.
uv run sinx-venv templates show-all --names-only
uv run sinx-venv templates docstring CountImages
uv run sinx-venv templates example-config CountImages
uv run sinx-venv jobs run count_images.yaml
```

Use `uv run sinx local jobs run count_images.yaml` as the equivalent explicit local profile.
`sinx jobs run` follows the configured default profile; prefer an explicit local profile in
dev docs and CI. Do not use legacy `sinapsis run` commands for new 1.x examples. For standalone
administrative CLI use, `uv tool install --python 3.13 sinapsis-cli` is suitable; its isolated
environment will not automatically contain another project's local Template packages.

Profile distinctions: `sinx-venv` runs Python locally; `sinx-api` submits to the configured
local API; `sinx-cloud` interacts with authorized Cloud resources. Verify `--help` for
the installed version before using additional flags; local Python execution does not expose
the same asynchronous job-control operations as the API profiles. Local installation and
discovery do not prove Cloud availability or catalogue registration. Do not submit remote jobs,
upload datasets, create keys or publish packages without the developer's authorization.

## 8. Testing recipes and restricted environments

### Evidence ladder

Use the strongest available evidence. Record the exact versions and which layers actually ran.

| Environment | Evidence to collect |
|---|---|
| Full dependencies | Real framework and backend tests, multi-container Agent run, wheel smoke. |
| Framework but not costly backend | Real framework classes/metadata/discovery; substitute only backend load/call boundary using a recording fake. |
| Backend source but import fails | Read source/AST, trace return statements/callers and inspect config definition; extract no conclusions about real execution. |
| No framework, network, uv or pytest | Compile source, parse AST/configs/TOML with available tools, use available stdlib unittest for pure helpers; inspect diff and document commands blocked. |

Prefer dependency injection or monkeypatching the module's imported loader to fake external
work, not shadowing production packages. Do not add a fake implementation to src. If an
unavailable dependency must be stubbed for a restricted session, use a test-only temporary
module in an isolated process, make signatures/returns match the inspected source and label
every result as stubbed. Do not let a fake replace installed framework contracts or real CI.
Do not download from unauthorized indexes, weaken auth or silently downgrade dependencies.

Static source inspection (can run outside uv if unavailable, using a path to the actual
checkout; this prints only source structure, not proof of runtime call compatibility):

```python
import ast
from pathlib import Path

tree = ast.parse(Path("src/glassbox_yolo/pipeline.py").read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "run_training":
        print(ast.unparse(node.args))
        for child in ast.walk(node):
            if isinstance(child, ast.Return):
                print(ast.unparse(child))
```

Follow delegation into the trainer and caller. If the backend config module is standalone,
inspect its Pydantic fields directly; only import by file path in an isolated test process
if its dependencies and initialization are understood. This must not become a production
code path. Otherwise parse defaults/validators statically and report limitations.

### Recording fake and real framework

With real framework and pytest installed, test the consumer lifecycle using actual
DataContainer and image packets. The sketch uses the Detect excerpt from section 4:
adapt TemplateMetadata import and metadata mapping to installed versions, and use the
integration's actual fixture construction (do not replace the base Template).
The recording backend is intentionally tiny. The assertions prove cache transitions,
not backend inference correctness.

```python
from pathlib import Path
from types import SimpleNamespace

import pytest


class RecordingLoader:
    """Record model construction and simulate a controlled replacement failure."""

    def __init__(self) -> None:
        self.calls: list[Path] = []
        self.fail = False

    def __call__(self, path: Path, *, device: str, use_ema: bool):
        self.calls.append(Path(path))
        if self.fail:
            raise RuntimeError("replacement failed")
        return SimpleNamespace(path=path, predict=lambda images, **kw: [None] * len(images))


def test_reuses_source_and_retries_failed_replacement(
    monkeypatch, tmp_path, detector, metadata_only, image_container, fresh_container
):
    """Fixtures must construct real framework instances and independent containers."""
    from sinapsis_example.templates import detect

    loader = RecordingLoader()
    monkeypatch.setattr(detect.GlassboxYOLO, "from_pretrained", loader)
    monkeypatch.setattr(detect, "image_to_backend", lambda packet: packet.content)
    monkeypatch.setattr(detect, "append_predictions", lambda packet, result: None)

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"revision-1")
    key = detector.attributes.weights_generic_key
    metadata_only.generic_data[key] = {"best_model": str(checkpoint)}
    detector.execute(metadata_only)
    assert loader.calls == []

    detector.execute(image_container)
    detector.execute(fresh_container)
    assert loader.calls == [checkpoint]

    # Size change gives a different revision even on a coarse filesystem.
    checkpoint.write_bytes(b"revision-2-longer")
    loader.fail = True
    with pytest.raises(RuntimeError, match="replacement failed"):
        detector.execute(fresh_container)
    loader.fail = False
    detector.execute(fresh_container)
    assert loader.calls == [checkpoint, checkpoint, checkpoint]

    detector.reset_state()
    with pytest.raises(ValueError, match="No checkpoint received"):
        detector.execute(fresh_container)
```

Create detector using real TemplateMetadata (verified 1.0.0 example metadata includes
template_instance_name and agent_name); ensure fresh_container has images and no training
key. Also add cases for explicit fixed source, invalid first payload, new malformed payload,
new different path, per-instance isolation and successful reset/reload. Use a separate test
that asserts actual annotation append and colour/box conversion, not stubbed image helpers.
Prove a real multi-container Agent run through a producer, consumer and reader; unit calls
alone do not prove graph propagation.

### Real backend contract test

Keep real tests distinct from fakes. A restricted environment may skip optional real backend
tests, but the normal release lane must import the backend and fail if it is unavailable.
Do not use importorskip in mandatory release CI without a separate fail-fast import check.

```python
from importlib.util import find_spec
import inspect

import pytest


@pytest.mark.integration
def test_real_backend_signature():
    if find_spec("glassbox_yolo") is None:
        pytest.skip("Real detector dependency unavailable")
    from glassbox_yolo import GlassboxYOLO, InferenceConfig

    assert "options" in inspect.signature(GlassboxYOLO.predict).parameters
    assert InferenceConfig().batch_size > 0
```

Signatures are only a first check. Add a separate test using a tiny deterministic local
dataset and actual model config: train one epoch on CPU, validate on/off, assert real return
type and existing checkpoint, load the checkpoint and predict two differently sized images,
assert result cardinality, types and coordinate bounds. No weight download/credentials in
the default suite. Verify normalized output of the adapter and actual downstream use.
Run a required integration lane, for example (using the declared group if present):

```bash
uv sync --locked --group integration
uv run python -c 'from glassbox_yolo import GlassboxYOLO'
uv run pytest -m integration -ra
```

When a group is not declared, use the actual repository's dev/extras configuration; never
invent a test extra. Do not pass an integration lane that ran no real contract tests.
Require an actual backend smoke/test in the required lane, rather than accepting all skipped.

### Focused mutation checks

1. Run the relevant regression tests on the clean baseline and record results.
2. On a temporary copy or a reversible, isolated diff (preserve existing developer edits),
   change one meaningful behavior: omit the colour flip, remove the second batch, overwrite
   existing annotations, stop retaining one-shot checkpoint metadata, accept malformed
   replacement, or change xyxy-to-xywh to emit x2/y2 as dimensions.
3. Run the smallest applicable tests; an appropriate assertion should fail for the mutation,
   not an unrelated syntax/import error.
4. Restore only that mutation and repeat for the next risk. Re-run tests on restored code
   and inspect the final diff. Never commit mutations or reset the developer's work.
5. If a mutation survives, strengthen a regression test with distinct values, order and
   expected state, then repeat. Report killed/surviving/not-run mutations honestly.

### CI and packaging smoke

Run real framework/CPU tests, schemas, type/dependency checks and configured hooks. Build
wheel and sdist; use twine check; inspect archive contents and verify installed resources
using importlib.resources. In a fresh environment outside the source checkout install the
specific wheel with its required dependencies and CLI (using appropriate index mappings).
Unset PYTHONPATH, do not install the source editable, then check public imports, lazy discovery,
real config validation and a minimal Agent execution. A CI-referenced script must exist and
be tracked but should not ship in the wheel. Explicitly distinguish skipped runtime checks
from successful build or syntax checks.


## 9. Docs, release and PR hygiene

- README is package-first: uv add, Python support, real Template names, attributes, extras, runnable YAML and verified sinx invocation. Use the repository-level development and release documentation for shared procedures; document package-specific development or migration/behavior changes in the package README or existing changelog where appropriate. Do not create contributor or changelog files per package by default. Do not claim unverified benchmarks, production readiness or supported configurations.
- Prefer official third-party releases. Temporary approved downstream distributions need provenance, correct license, unique PEP 440 version and explicit registry mapping; never replace published bytes.
- For an enrolled official package in an authorized sinapsis-hub checkout, follow current release docs and review `[tool.sinapsis.release]` fields: registry, source/catalog/artifact visibility, import_name and inspect_templates (true for Template packages, false for template-free libraries). Never make private artifacts public to resolve installation.
- Authorized maintainers: check `sinx-cloud packages publish --help`, then `sinx-cloud packages publish <package-directory> --dry-run` from the owning checkout with tools/release. Dry runs may build/inspect and contact services. Actual publish, remote jobs, secret provisioning and source export require authorization; do not copy private release infrastructure instructions into public repos.
- Inspect the final diff, stage required scripts/configs, keep commits focused and push review fixes to the existing PR branch. No force-push, unrelated algorithm changes, generated artifacts, secret commits or rewriting the developer's changes.

## Reference points (verify against your installed version)

- [Sinapsis documentation](https://docs.sinapsis.tech/) and [public packages](https://pypi.org/user/sinapsis-dev/)
- [Sinapsis 1.0.0](https://pypi.org/project/sinapsis/1.0.0/), [Core runtime](https://pypi.org/project/sinapsis-core/1.0.0/) and [Sinapsis CLI 1.0.2](https://pypi.org/project/sinapsis-cli/1.0.2/)
- [uv dependencies and source mappings](https://docs.astral.sh/uv/concepts/projects/dependencies/) and [uv project settings](https://docs.astral.sh/uv/concepts/projects/config/)
- A comparable installed 1.x Template package and the repository's own current instructions remain decisive.

