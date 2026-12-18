"""Run a preconverted CPU ONNX Runtime GenAI directory using its native tokenizer."""

import json
from collections.abc import Generator
from typing import Any, ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_inference_base.text import LocalTextGeneration, LocalTextStream, TextResult, model_directory


class ORTGenAITextGeneration(LocalTextGeneration):
    """Generate from a local GenAI model without loading PyTorch or Transformers."""

    provider: ClassVar[str] = "onnxruntime_genai"
    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT, tags=["LLM", "ONNX"])

    def init_llm_model(self) -> Any:
        """Open the already-converted CPU model and its native chat tokenizer."""
        import onnxruntime_genai as og

        path = model_directory(self.attributes.init_args.llm_model_name, "genai_config.json")
        config = og.Config(str(path))
        config.clear_providers()  # explicit CPU; no silent GPU fallback
        model = og.Model(config)
        tokenizer = og.Tokenizer(model)
        template_path = path / "chat_template.jinja"
        if template_path.is_file():
            template = template_path.read_text(encoding="utf-8")
        else:
            template = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError("GenAI artifact requires a string chat template")
        return model, tokenizer, template

    def events(self, messages: list[dict[str, Any]]) -> Generator[TextResult, None, None]:
        """Allocate a fresh generator and KV cache per packet, reusing model weights."""
        import onnxruntime_genai as og

        if self.llm is None:
            raise RuntimeError("GenAI model is closed")
        model, tokenizer, template = self.llm
        prompt = tokenizer.apply_chat_template(
            messages=json.dumps(messages), template_str=template, add_generation_prompt=True
        )
        tokens = tokenizer.encode(prompt)
        args = self.attributes.completion_args
        options = {"max_length": len(tokens) + args.max_tokens, "do_sample": bool(args.temperature)}
        if args.temperature:
            options["temperature"] = args.temperature
            if args.top_p is not None:
                options["top_p"] = args.top_p
            if args.top_k:
                options["top_k"] = args.top_k
        params = og.GeneratorParams(model)
        params.set_search_options(**options)
        generator = og.Generator(model, params)
        stream = tokenizer.create_stream()
        count = 0
        try:
            generator.append_tokens(tokens)
            while not generator.is_done() and count < args.max_tokens:
                generator.generate_next_token()
                token = int(generator.get_next_tokens()[0])
                count += 1
                yield TextResult(stream.decode(token))
            yield TextResult("", len(tokens), count)
        finally:
            del generator

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Collect a complete native generation."""
        text = []
        final = TextResult("")
        for final in self.events(messages):
            text.append(final.text)
        return TextResult("".join(text), final.input_tokens, final.output_tokens)


class ORTGenAIStreamingTextGeneration(LocalTextStream, ORTGenAITextGeneration):
    """Stream actual tokenizer deltas through the framework streaming base."""

    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT,
                                        tags=["LLM", "ONNX", "Streaming"])

    def events(self, messages: list[dict[str, Any]]) -> Generator[TextResult, None, None]:
        """Use the native per-request token generator."""
        yield from ORTGenAITextGeneration.events(self, messages)
