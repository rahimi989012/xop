from dataclasses import dataclass


@dataclass(frozen=True)
class ControlTokens:
    endoftext: str = "<|endoftext|>"
    im_start: str = "<|im_start|>"
    im_end: str = "<|im_end|>"
    tool_call_start: str = "<tool_call>"
    tool_call_end: str = "</tool_call>"
    think_start: str = "<|think|>"
    think_end: str = "</|think|>"
    tool_response_start: str = "<|tool_response|>"
    tool_response_end: str = "</|tool_response|>"

    pad_id: int = 151643
    sos_id: int = 151644
    eos_id: int = 151645
    im_start_id: int = 151644
    im_end_id: int = 151645
    tool_call_start_id: int = 151657
    tool_call_end_id: int = 151658
    think_start_id: int = 151665
    think_end_id: int = 151666
    tool_response_start_id: int = 151667
    tool_response_end_id: int = 151668

    @property
    def all_special_tokens(self):
        return (
            self.endoftext,
            self.im_start,
            self.im_end,
            self.tool_call_start,
            self.tool_call_end,
            self.think_start,
            self.think_end,
            self.tool_response_start,
            self.tool_response_end,
        )

    @property
    def stop_ids(self):
        return {self.pad_id, self.eos_id, self.im_end_id}

    @property
    def control_id_set(self):
        return {
            self.pad_id,
            self.im_start_id,
            self.im_end_id,
            self.tool_call_start_id,
            self.tool_call_end_id,
            self.think_start_id,
            self.think_end_id,
            self.tool_response_start_id,
            self.tool_response_end_id,
        }


DEFAULT_CONTROL_TOKENS = ControlTokens()
