"""
Qwen2.5-Omni and Qwen3-Omni evaluator
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from .base import BaseEvaluator


class QwenOmniEvaluator(BaseEvaluator):
    """Evaluator for Qwen Omni models (2.5 and 3)"""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-Omni-7B-Instruct", device: str = "auto", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.load_model()
        

    def load_model(self):
        """Load Qwen Omni model"""
        print(f"Loading {self.model_name}...")

        try:
            from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
            from qwen_omni_utils import process_mm_info

            model_kwargs = {"device_map": self.device, "torch_dtype": "auto"}

            self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                self.model_name,
                attn_implementation="flash_attention_2",
                **model_kwargs
            )

            self.processor = Qwen2_5OmniProcessor.from_pretrained(self.model_name)
            self.model.disable_talker()
            self.process_mm_info = process_mm_info

            print(f"✓ {self.model_name} loaded successfully!")

        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with Qwen Omni"""
        # Apply chat template
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False
        )

        # Process audio inputs (Qwen2.5 style)
        audios = []
        for message in conversation:
            if isinstance(message["content"], list):
                for block in message["content"]:
                    if block["type"] == "audio":
                        import librosa
                        # Load and append
                        audio, _ = librosa.load(block["audio"], sr=16000)
                        audios.append(audio)

        # Prepare inputs
        if audios:
            inputs = self.processor(
                text=[text],
                audio=audios,
                return_tensors="pt",
                padding=True
            )
        else:
            inputs = self.processor(
                text=[text],
                return_tensors="pt",
                padding=True
            )
            
        inputs = inputs.to(self.model.device)

        # Generate
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False
        )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]

        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return response

    def chat_batch(self, conversations: List[List[Dict]]) -> List[str]:
        """
        Run batch inference with Qwen Omni
        Note: Qwen Omni doesn't support batch decoding well, so we use serial inference.
        """

        text = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=False
        )

        audios, _, _ = self.process_mm_info(conversations, use_audio_in_video=False)
        inputs = self.processor(text=text, audio=audios, return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(self.model.device).to(self.model.dtype)

        # Generate
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False
        )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]

        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        return response




