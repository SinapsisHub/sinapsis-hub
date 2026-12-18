from sinapsis.data_transport import DataContainer

from sinapsis_vllm.helpers.requests import pending_packets, paired_outputs
from sinapsis_vllm.templates.vllm_text_completion import vLLMTextCompletion


class vLLMBatchTextCompletion(vLLMTextCompletion):
    """Template for batched text completion using vLLM's continuous batching engine.

    Usage example:
        agent:
          name: my_test_agent
        templates:
        - template_name: InputTemplate
          class_name: InputTemplate
          attributes: {}
        - template_name: vLLMBatchTextCompletion
          class_name: vLLMBatchTextCompletion
          template_input: InputTemplate
          attributes:
            init_args:
              llm_model_name: Qwen/Qwen3-1.7B
              max_model_len: 4096
            completion_args:
              temperature: 0.7
              max_tokens: 512
    """

    def execute(self, container: DataContainer) -> DataContainer:
        """Process all conversation packets in a single batched vLLM call.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: Updated container with batched responses.
        """
        if not container.llm_conversations:
            self.logger.debug("Container has no llm conversations to process. Returning.")
            return container

        packets = pending_packets(container.llm_conversations)
        if not packets:
            return container
        if self.llm is None:
            raise RuntimeError("vLLM engine is not initialized")
        all_conversations = [self.build_backend_payload(packet, container=container) for packet in packets]
        outputs = self.llm.chat(messages=all_conversations, sampling_params=self.sampling_params, use_tqdm=False)
        for llm_conversation, request_output in paired_outputs(packets, outputs):
            self.update_packet_from_request_output(llm_conversation, request_output)
            self.postprocess_llm_conversation(llm_conversation)
        return container
