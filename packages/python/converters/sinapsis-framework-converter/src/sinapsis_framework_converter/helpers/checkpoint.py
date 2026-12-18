"""Local Hugging Face checkpoint validation."""
from pathlib import Path

from sinapsis_framework_converter.helpers.tools import require_files

def check_checkpoint(source: Path) -> None:
    """Require a local checkpoint, not a single tensor file or executable model repo."""
    if not source.is_dir() or not (source / 'config.json').is_file():
        raise ValueError('Expected a local Hugging Face model directory with config.json')
    require_files(source, '*.safetensors')


def check_saved_checkpoint(output: Path) -> None:
    check_checkpoint(output)
    if not (output / 'tokenizer_config.json').is_file() and not (output / 'tokenizer.json').is_file():
        raise ValueError('Export did not save tokenizer metadata')
