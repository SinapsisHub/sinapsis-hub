"""Opt-in diagnostic: distinguish TensorRT runtime, Template and Agent latency."""

import json
import os
from importlib.resources import files
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
import yaml


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean_ms": float(data.mean()),
        "median_ms": float(np.median(data)),
        "p95_ms": float(np.percentile(data, 95)),
        "min_ms": float(data.min()),
        "max_ms": float(data.max()),
    }


def _elapsed_ms(start_ns: int) -> float:
    return (perf_counter_ns() - start_ns) / 1e6


@pytest.mark.integration
def test_tensorrt_latency_breakdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile the real packaged FP16 Agent without modifying its runtime or workload.

    This is a diagnostic, not a cross-hardware latency SLA. All timers are local
    host clocks, and the TensorRT fixture must return synchronized NumPy output.
    """
    if os.getenv("SINAPSIS_TEST_LATENCY_BREAKDOWN") != "1":
        pytest.skip("Set SINAPSIS_TEST_LATENCY_BREAKDOWN=1 to select the physical GPU diagnostic")
    from sinapsis.cli import generic_agent_builder
    from sinapsis.data_transport import DataContainer, ImagePacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_tensorrt.runtime import ModelRuntime
    from sinapsis_tensorrt.templates import TensorRTInference

    root = Path(os.environ["SINAPSIS_TEST_FIXTURES"]).expanduser().resolve(strict=True)
    cfg_name = os.getenv("SINAPSIS_TEST_LATENCY_CONFIG", "yolo_trt_fp16.yaml")
    cfg = yaml.safe_load(files("sinapsis_benchmarking").joinpath("configs", cfg_name).read_text())
    loop = next(t for t in cfg["templates"] if t["class_name"] == "ForLoop")
    steps = loop["attributes"]["agent_definition"]["templates"]
    read = next(t for t in steps if t["class_name"] == "NumpyArrayPacketInput")
    begin = next(t for t in steps if t["class_name"] == "BenchmarkStart")
    inference = next(t for t in steps if t["class_name"] == "TensorRTInference")
    end = next(t for t in steps if t["class_name"] == "BenchmarkEnd")
    snapshot = next(t for t in steps if t["class_name"] == "PacketArraySnapshot")
    attrs = dict(inference["attributes"])
    assert attrs.get("offload_to_numpy", True), "Use the host-output inference Agent for this diagnostic"
    assert begin["attributes"]["sync"] == "none", "Use the original host-blocking benchmark policy"
    bindings = attrs["input_bindings"]
    assert len(bindings) == 1
    input_name, binding = next(iter(bindings.items()))
    assert binding["collection"] == "images"
    sources = read["attributes"]["sources"]
    assert len(sources) == 1 and sources[0]["collection"] == "images"
    source = sources[0]
    input_path = (root / source["path"]).resolve(strict=True)
    with np.load(input_path, allow_pickle=False) as arrays:
        input_array = np.ascontiguousarray(arrays[source["key"]])
    model_path = (root / attrs["model_path"]).resolve(strict=True)
    attrs["model_path"] = str(model_path)
    inference["attributes"]["model_path"] = str(model_path)
    source["path"] = str(input_path)
    end["attributes"]["artifact_path"] = str(model_path)
    report_path = tmp_path / "agent.timing.json"
    end["attributes"]["output_path"] = str(report_path)
    snapshot["attributes"]["output_path"] = str(tmp_path / "agent.outputs.npz")
    warmup = int(end["attributes"]["warmup"])
    runs = int(end["attributes"]["runs"])
    iterations = warmup + runs
    assert loop["attributes"]["num_iterations"] == iterations
    assert warmup >= 1 and runs >= 2

    # 1. Independent native-runtime control, same prepared inputs and engine.
    direct_runtime_ms = []
    start = perf_counter_ns()
    runtime = ModelRuntime(
        model_path,
        device_id=attrs.get("device_id", 0),
        profile_index=attrs.get("profile_index", 0),
        offload_to_numpy=True,
    )
    initial_load_ms = _elapsed_ms(start)
    try:
        for _ in range(iterations):
            start = perf_counter_ns()
            runtime.run({input_name: input_array})
            direct_runtime_ms.append(_elapsed_ms(start))
    finally:
        runtime.close()

    # 2. Direct Template control. Construct a fresh packet outside the interval,
    # because TensorRTInference replaces content with its numerical result.
    direct_template_ms = []
    template = TensorRTInference(attrs | {
        "metadata": TemplateMetadata(template_instance_name="Infer", agent_name="latency_control")
    })
    try:
        for _ in range(iterations):
            container = DataContainer(images=[ImagePacket(content=input_array.copy())])
            start = perf_counter_ns()
            result = template.execute(container)
            direct_template_ms.append(_elapsed_ms(start))
            assert result is container and isinstance(result.images[0].content, np.ndarray)
    finally:
        template._shut_down()

    # 3. Run the actual Agent through the same builder used by sinx local jobs run.
    # These wrappers only record elapsed time and counts; actual methods execute.
    agent_runtime_ms: list[float] = []
    agent_template_ms: list[float] = []
    agent_load_ms: list[float] = []
    direct_run = ModelRuntime.run
    direct_execute = TensorRTInference.execute
    direct_load = TensorRTInference.load_runtime

    def measured_run(self, inputs):
        start = perf_counter_ns()
        result = direct_run(self, inputs)
        agent_runtime_ms.append(_elapsed_ms(start))
        return result

    def measured_execute(self, container):
        start = perf_counter_ns()
        result = direct_execute(self, container)
        agent_template_ms.append(_elapsed_ms(start))
        return result

    def measured_load(self):
        start = perf_counter_ns()
        result = direct_load(self)
        agent_load_ms.append(_elapsed_ms(start))
        return result

    monkeypatch.setattr(ModelRuntime, "run", measured_run)
    monkeypatch.setattr(TensorRTInference, "execute", measured_execute)
    monkeypatch.setattr(TensorRTInference, "load_runtime", measured_load)
    monkeypatch.chdir(root)
    cfg_path = tmp_path / "latency_diagnostic.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    agent = generic_agent_builder(cfg_path)
    agent(container=None)

    report = json.loads(report_path.read_text())
    agent_ms = [float(sample["latency_ms"]) for sample in report["samples"]]
    result = {
        "model": str(model_path),
        "input_shape": list(input_array.shape),
        "input_dtype": str(input_array.dtype),
        "warmup": warmup,
        "runs": runs,
        "native_initial_load_ms": initial_load_ms,
        "agent_engine_load_count": len(agent_load_ms),
        "agent_engine_load_ms": agent_load_ms,
        "agent_runtime_calls": len(agent_runtime_ms),
        "agent_template_calls": len(agent_template_ms),
        "native_runtime_back_to_back": _summary(direct_runtime_ms[warmup:]),
        "template_execute_back_to_back": _summary(direct_template_ms[warmup:]),
        "agent_runtime_run": _summary(agent_runtime_ms[warmup:]),
        "agent_template_execute": _summary(agent_template_ms[warmup:]),
        "agent_benchmark_interval": _summary(agent_ms),
    }
    if len(agent_runtime_ms) == len(agent_template_ms) == iterations and len(agent_ms) == runs:
        backend = agent_runtime_ms[warmup:]
        execute = agent_template_ms[warmup:]
        result["template_inside_overhead"] = _summary([e - r for e, r in zip(execute, backend, strict=True)])
        result["agent_between_template_overhead"] = _summary([a - e for a, e in zip(agent_ms, execute, strict=True)])
    print("\nTENSORRT_LATENCY_BREAKDOWN\n" + json.dumps(result, indent=2))
    assert len(agent_ms) == runs
    assert len(agent_runtime_ms) == len(agent_template_ms) == iterations, "Unexpected number of inference invocations"
    assert len(agent_load_ms) == 1, "ForLoop should keep one loaded TensorRT runtime for the complete benchmark"
