# Agent configuration and validation

See https://docs.sinapsis.tech/docs/latest/architecture/models/agent-model and https://docs.sinapsis.tech/docs/latest/concepts/fundamentals/data-containers. Use the installed version as authority on executable fields. The graph is a declarative set of dependencies, not textual execution order. One node's class name can be used for multiple distinct named instances; do not confuse them.

The following is the bundled `sinapsis/configs/hello_world_agent.yml` from the Sinapsis 1.0.0 distribution. `HelloWorld` and `DisplayHelloWorld` are exported by `sinapsis.templates`; no additional model package is needed. Verify the installed version and run the example before claiming success.

```yaml
agent:
  name: hello_world_agent
  attributes:
    templates_to_profile: "HelloWorld"
    description: "Hello world agent example"

templates:
- template_name: InputTemplate  # template name can be anything but must be unique
  class_name: InputTemplate
  attributes: {}

- template_name: HelloWorld
  class_name: HelloWorld
  template_input: InputTemplate
  attributes:
    display_text: "Hello, this is my first template!"

- template_name: DisplayHelloWorld
  class_name: DisplayHelloWorld
  template_input: HelloWorld
  attributes: {}  # we did not define any attributes in our template
```

```python
from pathlib import Path
 
from sinapsis.agent import AgentSchema, generic_agent_schema_builder
 
schema: AgentSchema = generic_agent_schema_builder("agent.yaml")
validated_definition = schema.model_dump(mode="json")
```

Preserve generated schema fields and types. This validates the graph, not every backend's performance or runtime data availability. `PyYAML` must be available if using the snippet.

`uv run sinx-venv jobs run agent.yaml` is the explicit direct local Python path. `sinx-api` is the Local API; `sinx-cloud` is Cloud. Bare `sinx` follows a configured profile, which may not be local. Use the correct profile and environment. Local Python execution has no API-style status/result/cancel endpoints.

DataContainer is a semantic transport: typed Packets carry payload and annotations. Avoid a custom transport per integration. Verify required annotations and actual output modality before connecting Templates; shallow branch copies may share mutable packets. Use supported framework split/merge operations and inspect their actual names and attributes. Read the Template and UDT architecture for remote workflows. Do not serialize each local edge or use arbitrary Python objects as generic data across process boundaries.
