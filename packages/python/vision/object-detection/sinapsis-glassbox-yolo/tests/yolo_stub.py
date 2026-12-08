# -*- coding: utf-8 -*-
"""Stand-in for the `yolo` package (glassbox-yolo), used only when the real one cannot be imported.

glassbox-yolo needs torch, which is heavy. The Template tests replace every call into the library with a recording
fake anyway, so they only need these names to exist. Tests that check the Templates against the real library are
marked with `needs_real_yolo` and are skipped when `REAL_YOLO` is False.
"""

import sys
import types

try:
    import yolo.engine.checkpoint  # noqa: F401
    import yolo.engine.export  # noqa: F401
    import yolo.engine.predictor  # noqa: F401
    import yolo.pipeline  # noqa: F401
    import yolo.val  # noqa: F401

    REAL_YOLO = True
except ImportError:
    REAL_YOLO = False


def _unpatched(name: str):
    def fail(*args, **kwargs):
        raise NotImplementedError(f"yolo stub: `{name}` must be monkeypatched in the test")

    return fail


def _install_stub() -> None:
    def module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        return mod

    class SimplifiedYoloPipeline:
        def __init__(self, config) -> None:
            _unpatched("SimplifiedYoloPipeline")()

    class Predictor:
        def __init__(self, *args, **kwargs) -> None:
            _unpatched("Predictor")()

    yolo = module(
        "yolo", SimplifiedYoloPipeline=SimplifiedYoloPipeline, load_config=_unpatched("load_config")
    )
    yolo.__path__ = []
    engine = module("yolo.engine")
    engine.__path__ = []
    yolo.engine = engine
    module("yolo.val", validate=_unpatched("validate"))
    module(
        "yolo.engine.checkpoint",
        load_model_from_checkpoint=_unpatched("load_model_from_checkpoint"),
    )
    module("yolo.engine.predictor", Predictor=Predictor)
    module("yolo.engine.export", resolve_model_cfg=_unpatched("resolve_model_cfg"))


if not REAL_YOLO:
    _install_stub()
