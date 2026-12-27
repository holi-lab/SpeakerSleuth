"""
NVIDIA AudioFlamingo3 evaluator
"""

from typing import List, Dict
from .base import BaseEvaluator

# Content loop of the stock template: it emits a single <sound> for the whole message,
# followed by all of its text
_STOCK_CONTENT = (
    "{% set audio = namespace(found=False) %}"
    "{% set text_buf = namespace(v='') %}"
    "{% for c in m['content'] %}"
    "{% if c.get('type') == 'audio' or 'audio' in c %}{% set audio.found = True %}"
    "{% elif c.get('type') == 'text' or 'text' in c %}{% set text_buf.v = text_buf.v + c['text'] %}"
    "{% endif %}{% endfor %}"
    "{% if audio.found %}{{ '<sound>' }}{% endif %}"
    "{{ text_buf.v }}"
)
# Replacement: one <sound> per audio block, all of them ahead of the text, so that the model
# receives the clips in prompt order and then the complete text
_MULTI_AUDIO_CONTENT = (
    "{% set audio_count = namespace(n=0) %}"
    "{% set text_buf = namespace(v='') %}"
    "{% for c in m['content'] %}"
    "{% if c.get('type') == 'audio' or 'audio' in c %}{% set audio_count.n = audio_count.n + 1 %}"
    "{% elif c.get('type') == 'text' or 'text' in c %}{% set text_buf.v = text_buf.v + c['text'] %}"
    "{% endif %}{% endfor %}"
    "{% for _ in range(audio_count.n) %}{{ '<sound>' }}{% endfor %}"
    "{{ text_buf.v }}"
)


def patch_chat_template(template: str) -> str:
    """Chat template that renders one <sound> per audio block."""
    if _STOCK_CONTENT not in template:
        raise ValueError("Unexpected AudioFlamingo3 chat template: cannot place one <sound> per audio")
    return template.replace(_STOCK_CONTENT, _MULTI_AUDIO_CONTENT)


class AudioFlamingo3Evaluator(BaseEvaluator):
    """Evaluator for nvidia/audio-flamingo-3-hf"""

    def __init__(self, model_name: str = "nvidia/audio-flamingo-3-hf", device: str = "auto", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.load_model()

    def load_model(self):
        """Load AudioFlamingo3 model and processor"""
        print(f"Loading {self.model_name}...")

        try:
            from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
                self.model_name,
                device_map=self.device,
            )

            self.processor.chat_template = patch_chat_template(self.processor.chat_template)

            print(f"✓ {self.model_name} loaded successfully!")

        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def _prepare_inputs(self, conversation: List[Dict]):
        """Model inputs for a prompt with several audio clips.

        The processor of transformers 5.1.0 accepts one audio per text. The clips are
        therefore passed to it one per text, which gives their features and the number of
        <sound> tokens each of them takes; the n-th <sound> of the prompt is then expanded
        to the n-th number before the prompt is tokenized.
        """
        from transformers.audio_utils import load_audio

        processor = self.processor
        sound = processor.audio_token
        prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        paths = [block["audio"] for message in conversation if isinstance(message.get("content"), list)
                 for block in message["content"] if block.get("type") == "audio"]
        pieces = prompt.split(sound)
        if len(pieces) != len(paths) + 1:
            raise ValueError(f"Prompt has {len(pieces) - 1} <sound> placeholders for {len(paths)} audio clips")
        if not paths:
            return processor.tokenizer(prompt, return_tensors="pt")

        sampling_rate = processor.feature_extractor.sampling_rate
        clips = processor(text=[sound] * len(paths),
                          audio=[load_audio(path, sampling_rate=sampling_rate) for path in paths])
        counts = (clips["input_ids"] == processor.audio_token_id).sum(-1).tolist()
        expanded = "".join(piece + sound * n for piece, n in zip(pieces, counts)) + pieces[-1]

        inputs = processor.tokenizer(expanded, return_tensors="pt")
        inputs["input_features"] = clips["input_features"]
        inputs["input_features_mask"] = clips["input_features_mask"]
        return inputs

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with AudioFlamingo3"""
        inputs = self._prepare_inputs(conversation).to(self.model.device)

        outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)

        response = self.processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )[0]

        return response

    def chat_batch(self, conversations: List[List[Dict]]) -> List[str]:
        """Run batch inference with AudioFlamingo3 (one prompt at a time)"""
        return [self.chat(conv) for conv in conversations]
