from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from sinapsis.env_vars import SINAPSIS_CACHE_DIR
from sinapsis_chatbots_base.helpers.env_vars import HF_TOKEN

from sinapsis_llama_cpp.helpers.keys import LLaMACPPModelKeys


def init_model(llm_model_name: str, llm_model_file: str, init_args: dict) -> Llama:
    """Initialize a llama-cpp model from a local directory or Hugging Face repo.

    Args:
        llm_model_name (str): The Hugging Face repo id or local model directory.
        llm_model_file (str): The GGUF model file name.
        init_args (dict): Keyword arguments passed to `llama_cpp.Llama`.

    Returns:
        Llama: The initialized llama-cpp model.
    """
    model_dir = Path(llm_model_name).expanduser()
    if model_dir.is_dir():
        model_path = model_dir / llm_model_file
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        resolved_model_path = str(model_path)
    else:
        resolved_model_path = hf_hub_download(
            llm_model_name, filename=llm_model_file, cache_dir=SINAPSIS_CACHE_DIR, token=HF_TOKEN or None
        )
    model_args: dict[str, Any] = {LLaMACPPModelKeys.model_path: resolved_model_path, **init_args}
    return Llama(**model_args)
