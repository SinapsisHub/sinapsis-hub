# Contributing

Use Python 3.13 and uv. The package relies on the new `glassbox_yolo` public API, not the historical `yolo` package. Until the compatible detector version is published, use your local refactored detector checkout (or an installed wheel from that checkout) in the same environment:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ../glassbox-yolo -e '.[demo,export]' pytest pytest-cov pyyaml ruff==0.15.0 pre-commit ty deptry twine
```

Adjust the path to your detector checkout. To use a project-level uv source override instead, temporarily add the path using `uv add --editable ../glassbox-yolo`; remove that local override before publishing. Do not commit a machine-specific source path or a mutable Git dependency.

Once the compatible dependency is published, resolve and commit `uv.lock`, and use locked synchronization:

```bash
uv lock
uv sync --locked --all-extras
uv run pre-commit install
uv run pre-commit run --all-files
uv run pytest --cov
uv run ty check src/sinapsis_glassbox_yolo
uv run deptry src
uv build
uv run twine check dist/*
```

For the temporary `uv pip install` workflow, run tools using `uv run --no-sync` so uv does not try to resolve the unpublished dependency.

## Tests

`tests/test_images.py` and `tests/test_library_contract.py` can run with the compatible detector library without Sinapsis. The library contract includes real one-epoch CPU training, validation and batched prediction on a generated dataset. All other Template and Agent schema tests require the real Sinapsis runtime. Unit tests mock only expensive detector calls, while `test_template_integration.py` performs real training, validation and inference through the Templates. Run the complete suite before publishing. Real official pretrained weights and ONNX export need additional validation in your environment. Run the bundled Agent examples using a real dataset to confirm reader/writer interoperability and actual model discovery.

Ruff and pre-commit are intended as mandatory quality checks; ty is advisory until the type diagnostics are resolved. Keep public runtime code and packaged example YAMLs in `src`, with tests, CI and contributor documentation outside the distributions.
