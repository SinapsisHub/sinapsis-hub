from typing import Literal

from pydantic.dataclasses import dataclass


@dataclass
class LLaMACPPModelKeys:
    """Keys used by the remaining llama-cpp helpers/templates."""

    model_path: Literal["model_path"] = "model_path"
    chatml_function_calling: Literal["chatml-function-calling"] = "chatml-function-calling"
