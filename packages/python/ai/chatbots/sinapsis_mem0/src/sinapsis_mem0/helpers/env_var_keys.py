from typing import Any

from pydantic import BaseModel
from sinapsis.env_vars import EnvVarEntry, doc_str, return_docs_for_vars


class _Mem0Keys(BaseModel):
    """Env vars for Mem0."""

    MEM0_API_KEY: EnvVarEntry = EnvVarEntry(
        var_name="MEM0_API_KEY", default_value=None, allowed_values=None, description="Set API key for Mem0"
    )


Mem0EnvVars = _Mem0Keys()
MEM0_ENV_FIELDS = _Mem0Keys.model_fields

doc_str = return_docs_for_vars(Mem0EnvVars, docs=doc_str, string_for_doc="""Mem0 env vars available: \n""")
__doc__ = doc_str


def __getattr__(name: str) -> Any:
    """Allows accessing environment variable default values directly as module attributes.

    Args:
        name (str): The name of the environment variable.

    Returns:
        Any: The default value of the requested environment variable.

    Raises:
        AttributeError: If the requested attribute `name` is not a defined
                        environment variable.

    """
    if name in MEM0_ENV_FIELDS:
        return getattr(Mem0EnvVars, name).value

    raise AttributeError(f"Agent does not have `{name}` env var")


__all__ = (*list(MEM0_ENV_FIELDS.keys()), "Mem0EnvVars")
