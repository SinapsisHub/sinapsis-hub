# -*- coding: utf-8 -*-
import gc
import sys


def free_accelerator_memory() -> None:
    """Runs the garbage collector and, if torch is loaded and CUDA is available, empties the CUDA cache.

    torch is looked up in `sys.modules` instead of imported, so this never triggers a torch import.
    """
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
