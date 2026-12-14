"""Check the generated sync command with a local wheel, without Docker or a network."""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target
from sinapsis_infra.provisioning.recipes import (
    CONSTRAINTS_FILE,
    LOCK_FILE,
    RUNTIME_PYTHON,
    UV_CACHE_MOUNT,
    docker_recipe,
    write_lock_files,
)


class DockerHashSync(unittest.TestCase):
    def test_application_inherits_protection_after_sync(self):
        plan = ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CPU,
            Target("linux", "amd64"),
            "3.13",
            "0.10.0",
            "recipe",
            lock="demo==1 --hash=sha256:" + "1" * 64,
        )
        self.assertIn("UV_CONSTRAINT=/opt/sinx/constraints.txt", docker_recipe(plan))
        self.assertNotIn("env -u UV_CONSTRAINT", docker_recipe(plan))
        recipe = docker_recipe(plan, application=True)
        self.assertIn("ARG SINX_BASE_IMAGE=scratch\nFROM ${SINX_BASE_IMAGE}", recipe)
        self.assertIn("env -u UV_CONSTRAINT uv --no-config pip sync", recipe)
        self.assertIn("--require-hashes", recipe)
        self.assertLess(recipe.index(" pip sync "), recipe.index("COPY --chown=10001:10001 constraints.txt"))

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("uv"), "requires Linux and uv")
    def test_real_uv_hash_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheel = root / "probe-1.0-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("probe-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: probe\nVersion: 1.0\n")
                archive.writestr(
                    "probe-1.0.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
                )
                archive.writestr("probe-1.0.dist-info/RECORD", "")
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            plan = ProvisionPlan(
                Backend.DOCKER,
                Acceleration.CPU,
                Target("linux", "amd64"),
                "3.13",
                "0.10.0",
                "recipe",
                lock=f"probe==1.0 --hash=sha256:{digest}\n",
            )
            write_lock_files(root, plan)
            constraints = root / CONSTRAINTS_FILE
            self.assertIn("nvidia-cublas<0", constraints.read_text())
            env = {**os.environ, "UV_CONSTRAINT": str(constraints), "UV_OFFLINE": "1", "UV_CACHE_DIR": tmp}
            subprocess.run(
                ["uv", "--no-config", "venv", "--python", sys.executable, str(root / "venv")],
                check=True,
                env=env,
                capture_output=True,
            )
            line = next(row for row in docker_recipe(plan, application=True).splitlines() if " pip sync " in row)
            args = shlex.split(line.removeprefix(f"RUN {UV_CACHE_MOUNT} "))[1:]
            args[args.index(RUNTIME_PYTHON)] = str(root / "venv/bin/python")
            args[args.index(f"/opt/sinx/{LOCK_FILE}")] = str(root / LOCK_FILE)
            args.extend(["--no-index", "--find-links", tmp])
            # A wrong digest must still fail before any installation.
            lock = root / LOCK_FILE
            lock.write_text(plan.lock.replace(digest, "0" * 64))
            bad = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(digest, bad.stderr)
            lock.write_text(plan.lock)
            good = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
