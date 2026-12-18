"""Standalone conversion CLI; Agent execution remains exclusively with sinx."""
import importlib.metadata
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from sinapsis_framework_converter.registry import ROUTES
from sinapsis_framework_converter.schemas import ConversionPolicy
from sinapsis_framework_converter.service import ensure_converted
from sinapsis_framework_converter.validation import benchmark as benchmark_model
from sinapsis_framework_converter.validation import validate as validate_model

app = typer.Typer(no_args_is_help=True, help='Standalone model conversion and deployment preparation.')
cache = typer.Typer(no_args_is_help=True, help='Inspect conversion cache metadata.')
app.add_typer(cache, name='cache')


def _emit(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, default=str))


def _options(values: list[str] | None) -> dict[str, Any]:
    result = {}
    for item in values or []:
        name, sep, value = item.partition('=')
        if not sep or not name or name in result:
            raise typer.BadParameter(f'Expected unique name=value option, got {item!r}')
        try:
            result[name] = json.loads(value)
        except json.JSONDecodeError:
            result[name] = value
    return result


def _run(route: str, source: Path | None, output: Path, option: list[str] | None,
         policy: ConversionPolicy, allowed: set[str] | None = None) -> None:
    if route not in ROUTES or (allowed is not None and route not in allowed):
        raise typer.BadParameter(f'Unsupported route: {route}; see sinapsis-convert formats')
    try:
        result = ensure_converted(route, source, output, _options(option), policy)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.echo(f'Conversion failed: {exc}', err=True)
        raise typer.Exit(1) from exc
    _emit(result.model_dump(mode='json'))


@app.command()
def formats(route: Annotated[str | None, typer.Option(help='Show the typed option schema for one route.')] = None) -> None:
    """List supported conversion routes and the extras they require."""
    if route is not None:
        if route not in ROUTES:
            raise typer.BadParameter(f'Unknown route: {route}')
        spec = ROUTES[route]
        _emit({'route': route, 'extra': spec.extra, 'directory': spec.directory,
               'options': spec.options.model_json_schema()})
        return
    for name, spec in ROUTES.items():
        typer.echo(f'{name:25} [{spec.extra}]')


@app.command()
def doctor() -> None:
    """Report installed backend distributions without importing their SDKs or probing GPUs."""
    from packaging.requirements import Requirement
    import platform

    try:
        metadata = importlib.metadata.metadata('sinapsis-framework-converter')
    except importlib.metadata.PackageNotFoundError as exc:
        raise typer.BadParameter('Install the package before running doctor') from exc
    requirements = [Requirement(req) for req in metadata.get_all('Requires-Dist', [])]
    for extra in sorted({r.extra for r in ROUTES.values()} | {'tensorrt-cu13'}):
        if extra == "mlx" and (platform.system(), platform.machine()) != ("Darwin", "arm64"):
            typer.echo(f"{extra:22} unsupported platform (Apple Silicon macOS required)")
            continue
        required = [req for req in requirements if req.marker and 'extra' in str(req.marker)
                    and req.marker.evaluate({'extra': extra})]
        missing = []
        for req in required:
            try:
                version = importlib.metadata.version(req.name)
                if version not in req.specifier:
                    missing.append(f'{req.name} {version} (needs {req.specifier})')
            except importlib.metadata.PackageNotFoundError:
                missing.append(req.name)
        typer.echo(f'{extra:22} {"missing/incompatible: " + ", ".join(missing) if missing else "metadata OK; runtime not tested"}')
    typer.echo('Native tools, accelerator ABI and platform support must be checked separately with sinapsis-infra.')


@app.command()
def convert(
    route: Annotated[str, typer.Option(help='Conversion route; see formats.')],
    output: Annotated[Path, typer.Option(help='Output file or directory.')],
    source: Annotated[Path | None, typer.Option(help='Trusted local source artifact.')] = None,
    option: Annotated[list[str] | None, typer.Option(help='Repeat name=value; JSON lists/objects are supported.')] = None,
    policy: Annotated[ConversionPolicy, typer.Option()] = ConversionPolicy.IF_MISSING,
) -> None:
    """Convert a model with route-specific validated arguments."""
    _run(route, source, output, option, policy)


@app.command()
def quantize(
    route: Annotated[str, typer.Option()], source: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()], option: Annotated[list[str] | None, typer.Option()] = None,
    policy: Annotated[ConversionPolicy, typer.Option()] = ConversionPolicy.IF_MISSING,
) -> None:
    """Quantize GGUF, ONNX or supported Hugging Face / MLX checkpoints."""
    _run(route, source, output, option, policy, {'gguf-quantize', 'onnx-quantize', 'onnx-modelopt-quantize', 'hf-compressed', 'hf-modelopt',
                                               'hf-bitsandbytes', 'hf-quark', 'mlx-quantize', 'litert-optimize'})


@app.command()
def optimize(
    route: Annotated[str, typer.Option()], source: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()], option: Annotated[list[str] | None, typer.Option()] = None,
    policy: Annotated[ConversionPolicy, typer.Option()] = ConversionPolicy.IF_MISSING,
) -> None:
    """Optimize graphs or supported model weights."""
    _run(route, source, output, option, policy, {'onnx-optimize', 'onnx-autocast', 'coreml-optimize', 'coreai-optimize', 'hf-modelopt', 'litert-optimize'})


@app.command()
def inspect(model: Path) -> None:
    """Inspect local artifact size and associated conversion cache metadata."""
    if not model.exists():
        raise typer.BadParameter(f'Artifact does not exist: {model}')
    files = [p for p in model.rglob('*') if p.is_file()] if model.is_dir() else [model]
    manifest = model.with_name(model.name + '.conversion.json')
    result = {'path': str(model.resolve()), 'files': len(files), 'size_bytes': sum(p.stat().st_size for p in files),
              'conversion_manifest': str(manifest.resolve()) if manifest.exists() else None}
    _emit(result)


@app.command()
def validate(model: Path, inputs: Annotated[Path | None, typer.Option(help='Named input arrays (NPZ).')] = None,
             reference: Annotated[Path | None, typer.Option(help='Expected named outputs (NPZ).')] = None,
             atol: float = 1e-4, rtol: float = 1e-3) -> None:
    """Validate supported graphs/engines and optionally compare reference outputs."""
    _emit(validate_model(model, inputs, reference, atol, rtol))


@app.command()
def benchmark(model: Path, inputs: Annotated[Path, typer.Option(help='Named input arrays (NPZ).')],
              warmup: Annotated[int, typer.Option(min=0)] = 3,
              repeats: Annotated[int, typer.Option(min=1)] = 10) -> None:
    """Benchmark an ONNX/ORT or native TensorRT artifact with explicit inputs."""
    _emit(benchmark_model(model, inputs, warmup, repeats))


@cache.command('show')
def show_cache(model: Path) -> None:
    """Show the manifest for an artifact; no files are removed or modified."""
    manifest = model.with_name(model.name + '.conversion.json')
    if not manifest.is_file():
        raise typer.BadParameter(f'No cache manifest: {manifest}')
    _emit(json.loads(manifest.read_text(encoding='utf-8')))


def main() -> None:
    """Entry point installed as sinapsis-convert."""
    app()


if __name__ == '__main__':
    main()
