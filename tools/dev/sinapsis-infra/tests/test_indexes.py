"""Registry policy and on-demand credentials are independent of resolution."""

import base64
import json
import os
import unittest
from collections.abc import Mapping
from unittest.mock import AsyncMock, patch

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import MetadataError, RegistryAuthenticationError
from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, ProvisionRequest, Target
from sinapsis_infra.provisioning.indexes import (
    INDEX_ENV,
    REGISTRY,
    auth_challenge,
    credential_indexes,
    credential_names,
    effective_indexes,
    index_arguments,
    index_url,
    plan_indexes,
    registry_command,
    registry_credentials,
)


class RegistryPolicyTests(unittest.TestCase):
    def test_defaults_and_extra_priority(self) -> None:
        request = ProvisionRequest(extra_index_urls=("https://example.com/simple/", "https://other.example/simple"))
        entries = effective_indexes(request)
        self.assertEqual(
            [entry["name"] for entry in entries],
            [REGISTRY.dependencies, REGISTRY.pypi, REGISTRY.community, "user-1", "user-2"],
        )
        self.assertEqual(entries[-1]["url"], "https://other.example/simple/")
        self.assertEqual(index_arguments(entries)[0:2], ("--index", f"{REGISTRY.dependencies}={entries[0]['url']}"))

    def test_legacy_index_alias_keeps_explicit_source_binding(self) -> None:
        settings = {
            "index": [
                {"name": "legacy", "url": "https://pypi.sinapsis.tech/", "explicit": True},
                {"name": "restricted", "url": "https://private.pypi.sinapsis.tech/", "explicit": True},
            ],
            "sources": {"patched": {"index": "legacy"}},
        }
        entries = effective_indexes(ProvisionRequest(), settings)
        self.assertEqual(settings["sources"]["patched"]["index"], REGISTRY.dependencies)
        self.assertEqual(entries[0]["url"], "https://pypi.sinapsis.tech/simple/")
        self.assertNotIn("explicit", entries[0])
        self.assertNotIn(REGISTRY.private, [entry["name"] for entry in entries])
        self.assertEqual(settings["index-strategy"], "first-index")

    def test_restricted_opt_in_does_not_force_auth(self) -> None:
        entries = effective_indexes(
            ProvisionRequest(internal_indexes=True, extra_index_urls=("https://pypi.org/simple",))
        )
        self.assertEqual(
            [entry["name"] for entry in entries],
            [REGISTRY.dependencies, REGISTRY.pypi, REGISTRY.community, REGISTRY.internal, REGISTRY.private],
        )
        self.assertTrue(all("authenticate" not in entry for entry in entries))

    def test_reject_credentials_and_insecure_transport(self) -> None:
        for value in (
            "http://example.com/simple",
            "https://user:password@example.com/",
            "https://example.com/simple?token=secret",
            "https://example.com/#secret",
        ):
            with self.subTest(value=value), self.assertRaises(MetadataError):
                index_url(value)

    def test_install_only_considers_locked_registry_origins(self) -> None:
        entries = effective_indexes(ProvisionRequest(internal_indexes=True))
        manifest = "[tool.uv]\n" + "".join(
            f"[[tool.uv.index]]\nname={json.dumps(entry['name'])}\nurl={json.dumps(entry['url'])}\n"
            for entry in entries
        )
        lock = '[[package]]\nname="polyfuzz"\nsource={registry="https://pypi.sinapsis.tech/simple"}\n'
        plan = ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CPU,
            Target("linux", "amd64"),
            "3.13",
            "uv",
            "recipe",
            project_manifest=manifest,
            project_lock=lock,
        )
        self.assertEqual([entry["name"] for entry in plan_indexes(plan)], [REGISTRY.dependencies])
        self.assertEqual(credential_indexes(plan_indexes(plan)), ())

    def test_legacy_origin_filtering(self) -> None:
        entries = effective_indexes(ProvisionRequest(internal_indexes=True))
        lock = "polyfuzz==1 --hash=sha256:" + "a" * 64 + "\n    # from https://pypi.sinapsis.tech/simple/\n"
        plan = ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CPU,
            Target("linux", "amd64"),
            "3.13",
            "uv",
            "recipe",
            lock=lock,
            index_options=index_arguments(entries),
        )
        self.assertEqual([entry["name"] for entry in plan_indexes(plan)], [REGISTRY.dependencies])


class ScriptedRunner:
    """Capture process-local settings without invoking real credential services."""

    def __init__(self, *results: CommandResult) -> None:
        self.results = iter(results)
        self.calls: list[tuple[tuple[str, ...], Mapping[str, str | None], bool]] = []

    def run(
        self, args: tuple[str, ...], *, timeout: int, live: bool, environment: Mapping[str, str | None] | None = None
    ) -> CommandResult:
        assert environment is not None
        self.calls.append((args, environment, live))
        return next(self.results)


def unauthorized(url: str) -> CommandResult:
    return CommandResult(1, "", f"HTTP status client error (401 Unauthorized) for url\n  ({url})")


class RegistryAuthenticationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.token = AsyncMock(return_value="test-token")
        self.token_patch = patch("sinapsis_infra.provisioning.indexes.cloud_token", new=self.token)
        self.token_patch.start()
        self.addCleanup(self.token_patch.stop)
        self.entries = effective_indexes(ProvisionRequest(internal_indexes=True))

    def test_success_never_reads_cloud_keyring_even_with_private_indexes_enabled(self) -> None:
        runner = ScriptedRunner(CommandResult(0, "ok", ""))
        self.assertEqual(registry_command(runner, ("uv", "lock"), self.entries, timeout=1).stdout, "ok")
        self.token.assert_not_called()

    def test_public_rejection_does_not_retry_or_read_keyring(self) -> None:
        runner = ScriptedRunner(unauthorized("https://pypi.sinapsis.tech/files/polyfuzz/pkg.whl"))
        with self.assertRaisesRegex(RegistryAuthenticationError, "no cloud credential retry"):
            registry_command(runner, ("uv", "lock"), self.entries, timeout=1)
        self.assertEqual(len(runner.calls), 1)
        self.token.assert_not_called()

    def test_only_challenged_registry_gets_token(self) -> None:
        runner = ScriptedRunner(
            unauthorized("https://community.pypi.sinapsis.tech/simple/restricted/"), CommandResult(0, "ok", "")
        )
        registry_command(runner, ("uv", "lock"), self.entries, timeout=1)
        self.token.assert_awaited_once()
        _, initial, _ = runner.calls[0]
        _, retry, _ = runner.calls[1]
        username, password = credential_names((self.entries[2],))
        self.assertNotIn(password, initial)
        self.assertEqual(retry[username], "__token__")
        self.assertEqual(retry[password], "test-token")
        self.assertTrue(set(credential_names(self.entries[:2] + self.entries[3:])).isdisjoint(retry))

    def test_private_rejection_uses_existing_token_once_and_fails_actionably(self) -> None:
        error = unauthorized("https://internal.pypi.sinapsis.tech/simple/restricted/")
        runner = ScriptedRunner(error, error)
        with self.assertRaisesRegex(RegistryAuthenticationError, "sinx-cloud configure"):
            registry_command(runner, ("uv", "lock"), self.entries, timeout=1)
        self.token.assert_awaited_once()
        self.assertEqual(len(runner.calls), 2)

    def test_missing_cloud_auth_only_errors_when_challenged(self) -> None:
        self.token.return_value = None
        runner = ScriptedRunner(unauthorized("https://private.pypi.sinapsis.tech/files/package/pkg.whl"))
        with self.assertRaisesRegex(RegistryAuthenticationError, "sinx-cloud configure"):
            registry_command(runner, ("uv", "lock"), self.entries, timeout=1)
        self.token.assert_awaited_once()

    def test_missing_sdk_reported_only_when_needed(self) -> None:
        self.token.side_effect = ModuleNotFoundError("No module named 'sinapsis_sdk'", name="sinapsis_sdk")
        runner = ScriptedRunner(unauthorized("https://internal.pypi.sinapsis.tech/simple/pkg/"))
        with self.assertRaisesRegex(RegistryAuthenticationError, "sinapsis_sdk"):
            registry_command(runner, ("uv", "lock"), self.entries, timeout=1)

    def test_buildkit_only_receives_challenged_secret_names_on_retry(self) -> None:
        runner = ScriptedRunner(
            unauthorized("https://private.pypi.sinapsis.tech/files/package/pkg.whl"), CommandResult(0, "", "")
        )
        args = ("docker", "buildx", "build", ".")
        registry_command(runner, args, self.entries, timeout=1, live=True, buildkit=True)
        self.assertEqual(runner.calls[0][0], args)
        retry, env, live = runner.calls[1]
        username, password = credential_names((self.entries[4],))
        self.assertIn(f"id={password},env={password}", retry)
        self.assertIn(f"id={username},env={username}", retry)
        self.assertEqual(retry[-1], ".")
        self.assertNotIn("test-token", " ".join(retry))
        self.assertEqual(env[password], "test-token")
        self.assertFalse(live)

    def test_explicit_public_uv_credentials_are_not_propagated(self) -> None:
        username, password = credential_names((self.entries[0],))
        os.environ[username] = "__token__"
        os.environ[password] = "invalid-test-value"
        runner = ScriptedRunner(CommandResult(0, "ok", ""))
        registry_command(runner, ("uv", "sync"), self.entries, timeout=1)
        self.assertIsNone(runner.calls[0][1][username])
        self.assertIsNone(runner.calls[0][1][password])
        self.assertEqual(registry_credentials(self.entries), {})
        self.token.assert_not_called()

    def test_custom_credentials_and_untrusted_override_do_not_read_keyring(self) -> None:
        entries = [
            {"name": REGISTRY.community, "url": "https://not-sinapsis.example/simple/"},
            {"name": "user-1", "url": "https://user.example/simple/"},
        ]
        username, password = credential_names((entries[1],))
        os.environ[username] = "user"
        os.environ[password] = "custom-password"
        self.assertEqual(registry_credentials(entries), {username: "user", password: "custom-password"})
        self.assertIsNone(auth_challenge("401 Unauthorized for https://not-sinapsis.example/simple/pkg/", entries))
        self.token.assert_not_called()

    def test_ambiguous_auth_errors_do_not_choose_an_identity(self) -> None:
        detail = (
            "401 Unauthorized for https://pypi.sinapsis.tech/files/package/pkg.whl\n"
            "403 Forbidden for https://internal.pypi.sinapsis.tech/simple/pkg/"
        )
        self.assertIsNone(auth_challenge(detail, self.entries))

    def test_error_redaction_and_index_environment(self) -> None:
        token = "secret/token"
        basic = base64.b64encode(f"__token__:{token}".encode()).decode()
        username, password = credential_names((self.entries[2],))
        os.environ[username] = "__token__"
        os.environ[password] = token
        runner = ScriptedRunner(
            CommandResult(
                1,
                "",
                f"401 Unauthorized for https://community.pypi.sinapsis.tech/files/pkg.whl\n"
                f"{token} secret%2Ftoken {basic}",
            )
        )
        with self.assertRaises(RegistryAuthenticationError) as error:
            registry_command(runner, ("uv", "lock"), self.entries, timeout=1, live=True)
        args, env, live = runner.calls[0]
        self.assertTrue(all(env[name] is None for name in INDEX_ENV))
        self.assertFalse(live)
        self.assertNotIn(token, " ".join(args))
        for secret in (token, "secret%2Ftoken", basic):
            self.assertNotIn(secret, str(error.exception))
        self.token.assert_not_called()
