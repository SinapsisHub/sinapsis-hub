"""Regression checks for local-wheel discovery and credential-safe diagnostics."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sinapsis_infra.launch.processes import failure_detail


class Registration(unittest.TestCase):
    def test_installed_registration_and_private_diagnostics(self):
        from sinapsis_infra.core.errors import InfraError
        from sinapsis_infra.launch.services import registration_command, registration_result

        command = registration_command("router", 30)
        self.assertIn("sinapsis_sdk.local_api.runtime", command)
        self.assertNotIn("-c", command)
        with self.assertRaisesRegex(InfraError, "HTTP 422") as error:
            registration_result(1, b"secret", b"secret=hidden\nSINX-ERROR APIError | HTTP 422\n")
        self.assertNotIn("hidden", str(error.exception))

    def test_router_trace(self):
        container = Mock(attrs={"State": {}})
        container.logs.return_value = (
            b'  File "/app/agent_worker.py", line 131, in build_agent\n'
            b"    print(secret)\nModuleNotFoundError: No module named 'missing_package'\n"
            b"Authorization: Bearer HIDDEN\n"
        )
        self.assertEqual(
            failure_detail(container, "router"), "agent_worker.py:131 build_agent | missing module missing_package"
        )

    def test_docker_build_defaults(self):
        from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target
        from sinapsis_infra.provisioning.backends import docker

        plan = ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CPU,
            Target("linux", "amd64"),
            "3.13",
            "0.10.0",
            "recipe",
            python_image="python:3.13-slim",
            uv_image="uv:0.10.0",
        )

        def check(runner, args, **kwargs):
            if args[1:] == ("context", "show"):
                return "desktop-linux"
            self.assertEqual(args[args.index("--builder") + 1], "desktop-linux")
            recipe = (Path(args[-1]) / "Dockerfile").read_text()
            for name in ("PYTHON_IMAGE=python:3.13-slim", "UV_IMAGE=uv:0.10.0"):
                self.assertIn(name, args)
                self.assertIn(f"ARG {name}\n", recipe)

        with patch.object(docker, "checked", side_effect=check):
            docker.build_image(Mock(), plan, "staging")


def test_structured_registration_diagnostic() -> None:
    """The SDK's typed result crosses the subprocess boundary without raw logs."""
    from sinapsis_contracts.local_api.diagnostics import (
        REGISTRATION_FAILURE_PREFIX,
        RegistrationFailure,
        RegistrationStage,
        ValidationFailure,
        ValidationIssue,
    )
    from sinapsis_infra.core.errors import InfraError
    from sinapsis_infra.launch.services import registration_result

    failure = RegistrationFailure(
        stage=RegistrationStage.START_AGENT,
        http_status=422,
        error=ValidationFailure(
            error_type="APIError", issues=(ValidationIssue(location="body.agent", code="missing"),)
        ),
    )
    logs = f"unrelated secret\nINFO | {REGISTRATION_FAILURE_PREFIX}{failure.model_dump_json()}\n"
    with unittest.TestCase().assertRaisesRegex(InfraError, "start_agent.*HTTP 422.*body.agent: missing") as result:
        registration_result(1, b"", logs.encode())
    assert "secret" not in str(result.exception)
