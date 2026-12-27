
import torch
from typing import List, Dict
from .base import BaseEvaluator
from .qwen_omni_utils import process_mm_info

class Qwen3OmniEvaluator(BaseEvaluator):
    """Evaluator specifically for Qwen3-Omni models"""

    def __init__(self, model_name: str, device: str = "auto", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.load_model()

    def load_model(self):
        """Load Qwen3 Omni model using specific classes"""
        print(f"Loading {self.model_name}...")

        try:
            try:
                from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
                
                if self.device == "auto":
                    device_map = "auto"
                else:
                    device_map = self.device

                self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                    self.model_name,
                    device_map=device_map,
                    dtype='auto',
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                )
                self.processor = Qwen3OmniMoeProcessor.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                )
                
            except ImportError:
                print("Warning: Qwen3OmniMoe classes not found. using AutoModel with trust_remote_code=True")
                from transformers import AutoModelForCausalLM, AutoProcessor, AutoModel
                 
                if self.device == "auto":
                    device_map = "auto"
                else:
                    device_map = self.device
                    
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    device_map=device_map,
                    torch_dtype="auto",
                    trust_remote_code=True
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )

            print(f"✓ {self.model_name} loaded successfully!")

        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with Qwen3 Omni"""
        
        # 1. Apply template
        text = self.processor.apply_chat_template(
            conversation, 
            add_generation_prompt=True, 
            tokenize=False
        )
        
        # 2. Extract media inputs using utility
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
        
        # 3. Process inputs
        inputs = self.processor(
            text=text, 
            audio=audios, 
            images=images, 
            videos=videos, 
            return_tensors="pt", 
            padding=True, 
            use_audio_in_video=True
        )
        
        # Move to device and cast dtype
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        
        # 4. Generate
        # Qwen3-Omni specific generation args
        with torch.inference_mode():
            text_ids, audio_output = self.model.generate(
                **inputs,
                thinker_return_dict_in_generate=True,
                thinker_max_new_tokens=8192,
                thinker_do_sample=False,
                speaker="Ethan",
                use_audio_in_video=True,
                return_audio=False 
            )
            
        # Decode response
        # Format: text_ids.sequences
        input_len = inputs["input_ids"].shape[1]
        response = self.processor.batch_decode(
            text_ids.sequences[:, input_len:], 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        return response
    
    def chat_batch(self, conversations: List[List[Dict]]) -> List[str]:
        """
        Run batch inference with Qwen Omni
        Note: Qwen Omni doesn't support batch decoding well, so we use serial inference.
        """
        return [self.chat(c) for c in conversations]
