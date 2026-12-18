"""Pure report and backend translation tests; no Sinapsis, CUDA or network needed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from sinapsis_lm_eval.backend import VLLMOptions, evaluation_kwargs
from sinapsis_lm_eval.reports import (
    EvaluationSettings,
    build_report,
    compare_reports,
    ensure_output,
    read_report,
    write_report,
)


def settings() -> EvaluationSettings:
    """A minimal reproducible native harness run."""
    return EvaluationSettings(
        tasks=["arc_easy"], limit=2, num_fewshot=0, seed=0,
        apply_chat_template=True, fewshot_as_multiturn=False,
        max_model_len=4096, dtype="bfloat16", bootstrap_iters=1000,
    )


def native_report(value: float = 0.5) -> dict:
    """Represent documented native lm-eval task result and sample fields."""
    return {
        "results": {
            "arc_easy": {"alias": "arc_easy", "acc,none": value, "acc_stderr,none": 0.1,
                         "acc_norm,none": 0.75, "acc_norm_stderr,none": "N/A"},
        },
        "versions": {"arc_easy": 1},
        "n-shot": {"arc_easy": 0},
        "higher_is_better": {"arc_easy": {"acc": True, "acc_norm": True}},
        "n-samples": {"arc_easy": {"original": 100, "effective": 2}},
        "samples": {
            "arc_easy": [
                {"doc_id": i, "filter": "none", "doc_hash": f"d{i}",
                 "prompt_hash": f"p{i}", "target_hash": f"t{i}"}
                for i in range(2)
            ],
        },
    }


def make_report(native: dict | None = None, model: str = "reference"):
    """Build a report from the controlled native result fixture."""
    return build_report(
        native if native is not None else native_report(),
        model=model, backend_version="0.15.1", harness_version="0.4.11",
        settings=settings(), elapsed_seconds=1.0,
        runtime_options=VLLMOptions().model_dump(),
    )


class ReportTests(unittest.TestCase):
    """Exercise output integrity and mismatch handling."""

    def test_metrics_and_stderr(self):
        report = make_report()
        task = report.tasks["arc_easy"]
        self.assertEqual(task.sample_count, 2)
        self.assertEqual(task.metrics["acc,none"].value, 0.5)
        self.assertEqual(task.metrics["acc,none"].stderr, 0.1)
        self.assertIsNone(task.metrics["acc_norm,none"].stderr)
        self.assertTrue(task.metrics["acc,none"].higher_is_better)

    def test_matched_comparison_and_sample_order(self):
        candidate_native = native_report(0.4)
        candidate_native["samples"]["arc_easy"].reverse()
        comparison = compare_reports(make_report(), make_report(candidate_native, "candidate"))
        self.assertAlmostEqual(comparison.metrics[0].delta, -0.1)
        self.assertEqual(comparison.metrics[0].sample_count, 2)
        self.assertEqual(comparison.metrics[1].delta, 0.0)

    def test_multiple_filters_count_unique_documents(self):
        native = native_report()
        for sample in list(native["samples"]["arc_easy"]):
            native["samples"]["arc_easy"].append(dict(sample, filter="alternate"))
        self.assertEqual(make_report(native).tasks["arc_easy"].sample_count, 2)

    def test_metric_direction_mismatch(self):
        native = native_report()
        native["higher_is_better"]["arc_easy"]["acc"] = False
        with self.assertRaisesRegex(ValueError, "direction"):
            compare_reports(make_report(), make_report(native))

    def test_mismatched_prompt(self):
        modified = native_report()
        modified["samples"]["arc_easy"][0]["prompt_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "sample_fingerprint"):
            compare_reports(make_report(), make_report(modified))

    def test_mismatched_settings(self):
        baseline = make_report()
        modified = baseline.model_copy(update={"settings": settings().model_copy(update={"limit": 1})})
        with self.assertRaisesRegex(ValueError, "settings"):
            compare_reports(baseline, modified)

    def test_mismatched_versions(self):
        baseline = make_report()
        modified = baseline.model_copy(update={"harness_version": "different"})
        with self.assertRaisesRegex(ValueError, "harness_version"):
            compare_reports(baseline, modified)

    def test_mismatched_runtime_options(self):
        baseline = make_report()
        modified = baseline.model_copy(update={"runtime_options": {"batch_size": 1}})
        with self.assertRaisesRegex(ValueError, "runtime_options"):
            compare_reports(baseline, modified)

    def test_mismatched_metric_set(self):
        modified = native_report()
        del modified["results"]["arc_easy"]["acc_norm,none"]
        with self.assertRaisesRegex(ValueError, "metric sets"):
            compare_reports(make_report(), make_report(modified))

    def test_missing_evidence(self):
        modified = native_report()
        del modified["samples"]["arc_easy"][0]["target_hash"]
        with self.assertRaisesRegex(ValueError, "sample identity"):
            make_report(modified)

    def test_duplicate_sample(self):
        modified = native_report()
        modified["samples"]["arc_easy"].append(copy.deepcopy(modified["samples"]["arc_easy"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            make_report(modified)

    def test_count_mismatch(self):
        modified = native_report()
        modified["n-samples"]["arc_easy"]["effective"] = 3
        with self.assertRaisesRegex(ValueError, "sample count"):
            make_report(modified)

    def test_nonfinite_metric(self):
        modified = native_report(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            make_report(modified)

    def test_report_roundtrip_and_exclusive_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "evaluation.json"
            report = make_report()
            write_report(report, path, overwrite=False)
            self.assertEqual(read_report(path), report)
            with self.assertRaises(FileExistsError):
                ensure_output(str(path), False)
            with self.assertRaises(FileExistsError):
                write_report(make_report(model="other"), path, overwrite=False)
            self.assertEqual(read_report(path), report)
            write_report(make_report(model="other"), path, overwrite=True)
            self.assertEqual(json.loads(path.read_text())["model"], "other")

    def test_vllm_arguments(self):
        args = evaluation_kwargs(Path("/checkpoint"), settings(), VLLMOptions())
        self.assertEqual(args["model"], "vllm")
        self.assertEqual(args["model_args"]["pretrained"], "/checkpoint")
        self.assertEqual(args["model_args"]["gpu_memory_utilization"], 0.5)
        self.assertEqual(args["model_args"]["max_model_len"], 4096)
        self.assertEqual(args["model_args"]["max_num_seqs"], 16)
        self.assertEqual(args["batch_size"], 16)
        self.assertTrue(args["log_samples"])
        self.assertEqual(args["limit"], 2)
        self.assertFalse(args["confirm_run_unsafe_code"])
        self.assertFalse(args["model_args"]["trust_remote_code"])
        self.assertFalse(args["model_args"]["enable_prefix_caching"])
