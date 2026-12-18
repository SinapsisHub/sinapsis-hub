from typing import Any

from sinapsis.data_transport import DataContainer
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.llm_image_methods import image_array_to_data_uri
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_multimodal_base import LLMMultimodalTemplateBase
from typing_extensions import override

from sinapsis_vllm.helpers.schemas import vLLMMultimodalInitArgs
from sinapsis_vllm.helpers.vllm_keys import vLLMMultiModalKeys
from sinapsis_vllm.templates.vllm_text_completion import vLLMTextCompletion, vLLMTextCompletionAttributes


class vLLMMultiModal(LLMMultimodalTemplateBase, vLLMTextCompletion):
    """Template for multimodal (text + image) completion using vLLM.

    Usage example:
        agent:
          name: my_test_agent
        templates:
        - template_name: InputTemplate
          class_name: InputTemplate
          attributes: {}
        - template_name: vLLMMultiModal
          class_name: vLLMMultiModal
          template_input: InputTemplate
          attributes:
            init_args:
              llm_model_name: Qwen/Qwen2.5-VL-3B-Instruct
              max_model_len: 4096
              trust_remote_code: false
            completion_args:
              temperature: 0.2
              max_tokens: 512
    """

    UIProperties = UIPropertiesMetadata(
        category="vLLM",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.MULTIMODAL, Tags.IMAGE_TO_TEXT],
    )

    class AttributesBaseModel(vLLMTextCompletionAttributes):
        """Attributes for vLLM multimodal templates.

        Attributes:
            init_args (vLLMMultimodalInitArgs): vLLM multimodal engine arguments.
        """

        init_args: vLLMMultimodalInitArgs

    @override
    def extract_additional_content(self, container: DataContainer) -> list[dict[str, Any]]:
        """Extract image packets from the container as OpenAI-compatible image parts.

        Args:
            container (DataContainer): Container holding image packets.

        Returns:
            list[dict[str, Any]]: Encoded image content parts.
        """
        return [
            {
                vLLMMultiModalKeys.type: vLLMMultiModalKeys.image_url,
                vLLMMultiModalKeys.image_url: {vLLMMultiModalKeys.url: image_array_to_data_uri(image_packet.content)},
            }
            for image_packet in container.images
        ]

    @staticmethod
    def build_text_content_part(text: str) -> dict[str, str]:
        """Build a vLLM-compatible text content part.

        Args:
            text (str): Text content.

        Returns:
            dict[str, str]: Text content part.
        """
        return {vLLMMultiModalKeys.type: vLLMMultiModalKeys.text, vLLMMultiModalKeys.text: text}
