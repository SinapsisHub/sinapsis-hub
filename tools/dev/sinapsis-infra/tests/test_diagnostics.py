"""Unexpected launch errors preserve safe, actionable diagnostics."""

import unittest

from sinapsis_infra.core.errors import exception_frames, exception_summary


class DiagnosticTests(unittest.TestCase):
    def test_missing_module_name_is_visible(self) -> None:
        exc = ModuleNotFoundError("No module named 'sinapsis_sdk'", name="sinapsis_sdk")
        self.assertEqual(exception_summary(exc), "ModuleNotFoundError: No module named 'sinapsis_sdk'")

    def test_missing_import_name_is_visible(self) -> None:
        exc = ImportError("cannot import name 'AgentConfigRequest' from 'sinapsis_contracts.local_api.models'")
        self.assertIn("AgentConfigRequest", exception_summary(exc))

    def test_verbose_frames_do_not_expose_raw_values(self) -> None:
        def failing() -> None:
            raise ValueError("credential=secret-test-value")

        try:
            failing()
        except ValueError as exc:
            summary = exception_summary(exc)
            frames = exception_frames(exc)
        self.assertIn("failing", summary)
        self.assertIn("ValueError", summary)
        self.assertIn("test_diagnostics.py", "\n".join(frames))
        self.assertNotIn("secret-test-value", "\n".join(frames))
