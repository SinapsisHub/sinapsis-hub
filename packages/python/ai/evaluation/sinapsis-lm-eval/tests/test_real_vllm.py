"""Optional real backend test. No downloads/compute in the default test suite."""

import os
from pathlib import Path

import pytest
from sinapsis.data_transport import DataContainer
from sinapsis.template import TemplateMetadata

from sinapsis_lm_eval.reports import read_report
from sinapsis_lm_eval.templates import LMEvalVLLM


@pytest.mark.integration
def test_real_vllm(tmp_path: Path) -> None:
    """Run one real held-out example per task on a specified checkpoint."""
    model = os.getenv("SINAPSIS_LM_EVAL_MODEL")
    if not model:
        pytest.skip("Set SINAPSIS_LM_EVAL_MODEL to a local HF checkpoint (GPU and task data needed)")
    output = tmp_path / "result.json"
    template = LMEvalVLLM({
        "metadata": TemplateMetadata(template_instance_name="Evaluate", agent_name="integration"),
        "model_path": model,
        "output_path": str(output),
        "tasks": ["gsm8k", "arc_easy", "ifeval"],
        "limit": 2,
        "dtype": "bfloat16",
        "vllm": {"gpu_memory_utilization": 0.5, "batch_size": 2},
    })
    container = template.execute(DataContainer())
    assert container.files[-1].content == str(output)
    report = read_report(output)
    assert set(report.tasks) == {"gsm8k", "arc_easy", "ifeval"}
    assert all(task.sample_count == 2 and task.metrics for task in report.tasks.values())
