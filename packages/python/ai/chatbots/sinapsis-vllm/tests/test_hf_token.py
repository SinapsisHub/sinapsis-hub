"""Prevent Hugging Face credentials from entering printable vLLM arguments."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("token, expected", [("not-a-real-token", True), ("", None)])
def test_sync_engine_receives_auth_flag(monkeypatch: pytest.MonkeyPatch, token: str, expected: bool | None) -> None:
    """A configured token must never be forwarded as a string."""
    pytest.importorskip("vllm")
    from sinapsis_vllm.templates import vllm_text_completion as mod

    engine = Mock()
    monkeypatch.setattr(mod, "HF_TOKEN", token)
    monkeypatch.setattr(mod, "LLM", engine)
    instance = SimpleNamespace(attributes=SimpleNamespace(
        init_args=mod.vLLMInitArgs(llm_model_name="local-model")
    ))
    mod.vLLMTextCompletion.init_llm_model(instance)
    assert engine.call_args.kwargs["hf_token"] is expected


@pytest.mark.parametrize("token, expected", [("not-a-real-token", True), ("", None)])
def test_stream_engine_receives_auth_flag(monkeypatch: pytest.MonkeyPatch, token: str, expected: bool | None) -> None:
    """The streaming engine must use the same boolean authentication policy."""
    pytest.importorskip("vllm")
    from sinapsis_vllm.templates import vllm_streaming_text_completion as mod
    from sinapsis_vllm.helpers.schemas import vLLMInitArgs

    args = Mock()
    monkeypatch.setattr(mod, "HF_TOKEN", token)
    monkeypatch.setattr(mod, "AsyncEngineArgs", args)
    monkeypatch.setattr(mod, "AsyncLLMEngine", Mock())
    instance = SimpleNamespace(attributes=SimpleNamespace(
        init_args=vLLMInitArgs(llm_model_name="local-model")
    ))
    mod.vLLMStreamingTextCompletion.init_llm_model(instance)
    assert args.call_args.kwargs["hf_token"] is expected
