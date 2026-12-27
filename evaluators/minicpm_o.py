"""
MiniCPM-o evaluator
"""

from pathlib import Path
from typing import List, Dict
import librosa
import numpy as np
from .base import BaseEvaluator


class MiniCPMOEvaluator(BaseEvaluator):
    """Evaluator for MiniCPM-o-2.6"""

    def __init__(self, model_name: str = "openbmb/MiniCPM-o-2_6", device: str = "cuda", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        """Load MiniCPM-o model"""
        print(f"Loading {self.model_name}...")

        try:
            from transformers import AutoModel, AutoTokenizer
            import torch

            self.model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            if self.device != "cpu":
                self.model = self.model.to(device=self.device)

            self.model.eval()
            print(f"✓ {self.model_name} loaded successfully!")

        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            print("Note: MiniCPM-o requires specific dependencies. Check the model card.")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with MiniCPM-o"""
        try:
            # Build messages in MiniCPM-o format
            msgs = []

            # System prompt (use default omni mode)
            sys_msg = self.model.get_sys_prompt(mode='omni', language='en')
            msgs.append(sys_msg)

            for msg in conversation:
                role = msg.get('role', 'user')
                content_list = msg.get('content', [])

                # Build content array
                content = []

                for item in content_list:
                    item_type = item.get('type')

                    if item_type == 'text':
                        # Add text
                        content.append(item.get('text', ''))

                    elif item_type == 'audio':
                        # Load and add audio
                        audio_path = item.get('audio')
                        audio_np, sr = librosa.load(audio_path, sr=16000, mono=True)
                        
                        # Pad with 1 s of silence, then up to a whole number of audio tokens
                        # (640 samples). The model encodes the clips of a message as one
                        # stream, and the token counts of the clips only add up to the
                        # stream's when every clip is a whole number of tokens
                        if len(audio_np) > 0:
                            pad_size = int(sr * 1.0)
                            pad_size += -(len(audio_np) + pad_size) % 640
                            audio_np = np.pad(audio_np, (0, pad_size), mode='constant')
                            
                        content.append(audio_np)

                msgs.append({
                    "role": role,
                    "content": content
                })

            # Generate response. Greedy decoding (temperature 0, Appendix B.1): with
            # sampling=False the remote code uses beam search (num_beams=3) and a repetition
            # penalty of 1.2 unless these two are overridden
            response = self.model.chat(
                msgs=msgs,
                tokenizer=self.tokenizer,
                sampling=False,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=512,
                omni_input=True,  # Enable omni input
                use_tts_template=False,  # We don't need TTS output
                generate_audio=False,  # No audio generation
                max_slice_nums=1,
                use_image_id=False,
                return_dict=True
            )

            # Extract text response
            if isinstance(response, dict):
                return response.get('text', str(response))
            else:
                return str(response)

        except Exception as e:
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            return None  # failed call, counted as a failed sample
