"""Optional Optimum ONNX causal generation (not the native GenAI format)."""

from typing import Any, ClassVar

from sinapsis.template import OutputTypes, UIPropertiesMetadata

from sinapsis_inference_base.text import LocalTextGeneration, TextResult, model_directory


class ONNXOptimumTextGeneration(LocalTextGeneration):
    """Use an exported Transformers causal ONNX graph and its tokenizer on CPU."""

    provider: ClassVar[str] = "onnxruntime_optimum"
    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT, tags=["LLM", "ONNX"])

    def init_llm_model(self) -> Any:
        """Load an existing ONNX checkpoint; prohibit runtime export."""
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer

        path = model_directory(self.attributes.init_args.llm_model_name, "*.onnx")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model = ORTModelForCausalLM.from_pretrained(str(path), export=False, local_files_only=True,
                                                  trust_remote_code=False, provider="CPUExecutionProvider")
        return model, tokenizer

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Generate new tokens; never return the original prompt as an answer."""
        if self.llm is None:
            raise RuntimeError("ONNX model is closed")
        model, tokenizer = self.llm
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = int(inputs["input_ids"].shape[-1])
        args = self.attributes.completion_args
        options = {"max_new_tokens": args.max_tokens, "do_sample": bool(args.temperature)}
        if args.temperature:
            options["temperature"] = args.temperature
            if args.top_p is not None:
                options["top_p"] = args.top_p
            if args.top_k:
                options["top_k"] = args.top_k
        output = model.generate(**inputs, **options)[0, length:]
        return TextResult(tokenizer.decode(output, skip_special_tokens=True), length, int(output.shape[-1]))
