"""Native local inspection and canonical validation; called only in a child process."""

from sinapsis_mcp.models import AgentDefinition, Result, result


def validate_definition(definition: AgentDefinition) -> Result:
    """Validate an Agent using the installed runtime's canonical schema builder."""
    from sinapsis.agent import generic_agent_schema_builder
    from sinapsis_contracts.local_api.diagnostics import exception_details

    try:
        schema = generic_agent_schema_builder(definition)
    except (ValueError, TypeError, ImportError, AttributeError, KeyError) as error:
        return result("local-canonical-validator", {"valid": False, "error": exception_details(error)})
    return result("local-canonical-validator", {"valid": True, "schema": schema.model_dump(mode="json")})


def list_templates() -> Result:
    """Retrieve Template names from the public runtime discovery module."""
    from sinapsis import templates

    return result("local-templates", {"names": sorted(templates.__all__)})


def inspect_template(class_name: str) -> Result:
    """Inspect actual attributes, docs and example config of an installed Template."""
    from sinapsis import templates
    from sinapsis.cli import make_example_template_config

    if not class_name.isidentifier() or class_name.startswith("_"):
        raise ValueError("Expected a public Python Template class name.")
    template_class = getattr(templates, class_name)
    return result(
        "local-template",
        {
            "class_name": class_name,
            "module": template_class.__module__,
            "docstring": template_class.__doc__,
            "attributes_schema": template_class.AttributesBaseModel.model_json_schema(),
            "example_config": make_example_template_config(class_name, templates),
        },
    )


def run_definition(definition: AgentDefinition) -> Result:
    """Execute an Agent through the same native builder used by the local CLI."""
    import json
    from collections import deque
    from collections.abc import Iterator
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from sinapsis.agent import AgentMode
    from sinapsis.cli import generic_agent_builder

    from sinapsis_mcp.providers.summaries import container_summary

    with TemporaryDirectory(prefix="sinapsis-agent-") as directory:
        path = Path(directory) / "agent.yaml"
        path.write_text(json.dumps(definition), encoding="utf-8")
        agent = generic_agent_builder(str(path))
        outputs = deque(maxlen=10)
        count = 0
        output = agent(container=None)
        if agent.agent_attributes.agent_mode == AgentMode.GENERATOR:
            if not isinstance(output, Iterator):
                raise TypeError("Generator Agent did not return an iterator.")
            for container in output:
                outputs.append(container_summary(container))
                count += 1
        else:
            if isinstance(output, Iterator):
                raise TypeError("Non-generator Agent unexpectedly returned an iterator.")
            outputs.append(container_summary(output))
            count = 1
    return result("local-execution-summary", {"output_count": count, "outputs": list(outputs), "truncated": count > 10})
