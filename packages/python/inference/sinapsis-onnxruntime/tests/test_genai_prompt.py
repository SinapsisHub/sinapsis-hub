"""Regression tests for native ORT GenAI chat template arguments."""
import json
import sys
from types import SimpleNamespace

from sinapsis_onnxruntime.templates.genai_text_generation import ORTGenAITextGeneration


def test_chat_template_uses_named_messages_and_template(monkeypatch):
    """The native tokenizer accepts messages followed by keyword-only options."""
    messages = [{"role": "user", "content": "What is the capital of France?"}]

    class Tokenizer:
        def apply_chat_template(self, messages, *, template_str, add_generation_prompt):
            assert json.loads(messages) == [{"role": "user", "content": "What is the capital of France?"}]
            assert template_str == "fixture-template"
            assert add_generation_prompt is True
            return "formatted"

        def encode(self, prompt):
            assert prompt == "formatted"
            return [1, 2, 3]

        def create_stream(self):
            return SimpleNamespace(decode=lambda token: "Paris" if token == 4 else "")

    class Params:
        def __init__(self, model):
            self.model = model

        def set_search_options(self, **options):
            assert options == {"max_length": 5, "do_sample": False}

    class Generator:
        def __init__(self, model, params):
            self.generated = False

        def append_tokens(self, tokens):
            assert tokens == [1, 2, 3]

        def is_done(self):
            return self.generated

        def generate_next_token(self):
            self.generated = True

        def get_next_tokens(self):
            return [4]

    monkeypatch.setitem(
        sys.modules, "onnxruntime_genai", SimpleNamespace(GeneratorParams=Params, Generator=Generator)
    )
    instance = SimpleNamespace(
        llm=(object(), Tokenizer(), "fixture-template"),
        attributes=SimpleNamespace(completion_args=SimpleNamespace(max_tokens=2, temperature=0.0)),
    )
    events = list(ORTGenAITextGeneration.events(instance, messages))
    assert events[0].text == "Paris"
    assert events[-1].input_tokens == 3
    assert events[-1].output_tokens == 1
