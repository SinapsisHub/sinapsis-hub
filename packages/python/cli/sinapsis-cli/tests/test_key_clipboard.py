import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import typer
from sinapsis_cli.commands.cloud import api_keys


class KeyClipboard(unittest.IsolatedAsyncioTestCase):
    async def test_secret_never_printed(self):
        secret = "SENSITIVE_UNIT_TEST_VALUE"
        client = AsyncMock()
        client.api_keys.generate.return_value = SimpleNamespace(
            api_key_name="example", api_key=secret, metadata=SimpleNamespace(id=123, expires_at=None)
        )
        client.api_keys.list_all.return_value = SimpleNamespace(
            keys=[SimpleNamespace(name="example", api_key=secret, id=123, scopes=[], expires_at=None)]
        )
        with (
            patch.object(api_keys, "create_api_client") as create,
            patch.object(api_keys.pyperclip, "copy") as copy,
            patch.object(api_keys.pyperclip, "paste", return_value=secret) as paste,
        ):
            create.return_value.__aenter__.return_value = client
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                await api_keys._create_key(None, "example")
                copy.assert_called_once_with(secret)
                await api_keys._list_keys(None)
                # A successful return from copy does not guarantee that a
                # backend actually updated the clipboard.
                paste.return_value = "previous clipboard content"
                with self.assertRaises(typer.Exit):
                    await api_keys._create_key(None, "example")
                copy.side_effect = api_keys.pyperclip.PyperclipException(secret)
                with self.assertRaises(typer.Exit):
                    await api_keys._create_key(None, "example")
            self.assertNotIn(secret, output.getvalue())
            self.assertIn("Revoke key ID 123", output.getvalue())
