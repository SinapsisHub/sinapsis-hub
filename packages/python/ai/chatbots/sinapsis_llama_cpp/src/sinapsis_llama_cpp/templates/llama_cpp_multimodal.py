"""Local multimodal GGUF inference on image and conversation packets."""

from pathlib import Path
from typing import Any

from llama_cpp import Llama
from sinapsis.data_transport import DataContainer
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.llm_image_methods import image_array_to_data_uri
from sinapsis_chatbots_base.templates.llm_multimodal_base import LLMMultimodalTemplateBase

from sinapsis_llama_cpp.helpers.schemas import LLaMACPPInitArgs
from sinapsis_llama_cpp.templates.llama_cpp_text_completion import LLaMACPPTextCompletion, LLaMACPPTextCompletionAttributes


class LLaMACPPMultimodalInitArgs(LLaMACPPInitArgs):
    """Local Qwen2.5-VL model and matching vision projector."""

    mmproj_file: str


class LLaMACPPMultiModal(LLMMultimodalTemplateBase, LLaMACPPTextCompletion):
    """Generate an answer from image packets and a canonical conversation."""

    class AttributesBaseModel(LLaMACPPTextCompletionAttributes):
        """Multimodal runtime arguments."""

        init_args: LLaMACPPMultimodalInitArgs

    UIProperties = UIPropertiesMetadata(
        category="LLaMA.cpp", output_type=OutputTypes.TEXT, tags=["LLM", "Multimodal", "Image-to-text"]
    )

    def init_llm_model(self) -> Llama:
        """Load a local language model and matching Qwen2.5-VL projector."""
        from llama_cpp.llama_chat_format import Qwen25VLChatHandler

        args = self.attributes.init_args
        root = Path(args.llm_model_name).expanduser().resolve(strict=True)
        model, projector = ((root / name).resolve(strict=True) for name in (args.llm_model_file, args.mmproj_file))
        if not root.is_dir() or any(not p.is_relative_to(root) or not p.is_file() or p.suffix != ".gguf"
                                   for p in (model, projector)) or model == projector:
            raise ValueError("Specify distinct local language and projector GGUF files")
        handler = Qwen25VLChatHandler(clip_model_path=str(projector), verbose=args.verbose)
        try:
            llm = Llama(model_path=str(model), chat_handler=handler, **args.model_dump(
                exclude_none=True, exclude={"llm_model_name", "llm_model_file", "mmproj_file", "chat_format"}
            ))
        except BaseException:
            close = getattr(handler, "close", None)
            if callable(close):
                close()
            raise
        self._vision_handler = handler
        return llm

    def extract_additional_content(self, container: DataContainer) -> list[dict[str, Any]]:
        """Encode existing image packets without modifying them."""
        if not container.images:
            raise ValueError("Multimodal generation requires at least one image packet")
        return [{"type": "image_url", "image_url": {"url": image_array_to_data_uri(packet.content)}}
                for packet in container.images]

    @staticmethod
    def build_text_content_part(text: str) -> dict[str, str]:
        """Create the text part of the current multimodal user turn."""
        return {"type": "text", "text": text}

    def clear_model(self) -> None:
        """Release both model and projector resources."""
        try:
            super().clear_model()
        finally:
            handler = getattr(self, "_vision_handler", None)
            if handler is not None:
                self._vision_handler = None
                close = getattr(handler, "close", None)
                if callable(close):
                    close()

    def _shut_down(self) -> None:
        self.clear_model()
        self.clear_memory()
