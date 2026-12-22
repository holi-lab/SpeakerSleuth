"""
NVIDIA Omnivinci evaluator
"""

from pathlib import Path
from typing import List, Dict
from .base import BaseEvaluator
import torch


class OmnivinciEvaluator(BaseEvaluator):
    """Evaluator for NVIDIA Omnivinci"""

    def __init__(self, model_name: str = "nvidia/omnivinci", device: str = "cuda:0", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.generation_config = None
        self.load_model()

    def load_model(self):
        """Load Omnivinci model"""
        print(f"Loading {self.model_name}...")

        try:
            from transformers import AutoProcessor, AutoModel, AutoConfig
            import torch

            config = AutoConfig.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )


            self.model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )

            # Move the sub-modules to the device explicitly: the remote code can leave them
            # behind when device_map is a dict, and flash attention needs them on the GPU
            if self.device != "auto":
                target_device = torch.device(self.device)
                
                if hasattr(self.model, "sound_tower") and self.model.sound_tower:
                    self.model.sound_tower.to(target_device)
                if hasattr(self.model, "vision_tower") and self.model.vision_tower:
                    self.model.vision_tower.to(target_device)
                if hasattr(self.model, "mm_projector") and self.model.mm_projector:
                    self.model.mm_projector.to(target_device)
                if hasattr(self.model, "speech_tower") and self.model.speech_tower:
                    self.model.speech_tower.to(target_device)
                if hasattr(self.model, "sound_mm_projector") and self.model.sound_mm_projector:
                    self.model.sound_mm_projector.to(target_device)
                if hasattr(self.model, "speech_mm_projector") and self.model.speech_mm_projector:
                    self.model.speech_mm_projector.to(target_device)

            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            # Configure for audio processing
            self.generation_config = self.model.default_generation_config
            self.generation_config.update(max_new_tokens=512, max_length=99999999)

            # Audio processing settings
            load_audio_in_video = True
            num_video_frames = 128
            audio_length = "max_3600"

            self.model.config.load_audio_in_video = load_audio_in_video
            self.processor.config.load_audio_in_video = load_audio_in_video

            if num_video_frames > 0:
                self.model.config.num_video_frames = num_video_frames
                self.processor.config.num_video_frames = num_video_frames

            if audio_length != -1:
                self.model.config.audio_chunk_length = audio_length
                self.processor.config.audio_chunk_length = audio_length

            print(f"✓ {self.model_name} loaded successfully!")

        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with Omnivinci"""
        try:
            # Apply chat template (the conversation is already in the processor's format)
            text = self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Process inputs: the processor loads the audio files named in the prompt
            inputs = self.processor([text])

            # Read media and media_config before moving the inputs to the device
            media = getattr(inputs, 'media', None)
            media_config = getattr(inputs, 'media_config', None)

            # Target device
            target_device = self.device
            
            if target_device == "auto":
                if hasattr(self.model, "device"):
                    target_device = self.model.device
                else:
                    target_device = next(self.model.parameters()).device
            
            # Move input_ids
            input_ids = inputs.input_ids.to(target_device)

            # Handle media movement
            if media is not None:
                if isinstance(media, torch.Tensor):
                    media = media.to(target_device)
                elif isinstance(media, list):
                    media = [m.to(target_device) if isinstance(m, torch.Tensor) else m for m in media]
                elif isinstance(media, dict):
                     # Move dict values (tensors, lists of tensors, nested lists)
                     for k, v in media.items():
                         if isinstance(v, list):
                             new_list = []
                             for item in v:
                                 if isinstance(item, torch.Tensor):
                                     new_list.append(item.to(target_device))
                                 elif isinstance(item, list):
                                     # Nested list (e.g. [[s1, s2]])
                                     new_sub = [sub.to(target_device) if isinstance(sub, torch.Tensor) else sub for sub in item]
                                     new_list.append(new_sub)
                                 else:
                                     # Other types (Sound objects, numpy arrays): convert to a tensor on
                                     # the target device so that the remote code computes there
                                     try:
                                         import numpy as np
                                         tensor_item = torch.tensor(np.array(item))
                                         # Cast to the model dtype used for feature extraction
                                         dtype = self.model.dtype if hasattr(self.model, "dtype") else torch.float16
                                         new_list.append(tensor_item.to(device=target_device, dtype=dtype))
                                     except Exception:
                                         new_list.append(item)
                             media[k] = new_list
                         elif isinstance(v, torch.Tensor):
                             dtype = self.model.dtype if hasattr(self.model, "dtype") else torch.float16
                             media[k] = v.to(device=target_device, dtype=dtype)
            
            # One audio_info entry per clip: the processor returns a single entry holding
            # all clips, while the model's remote code indexes audio_info by clip
            if isinstance(media, dict) and len(media.get("audio_info") or []) == 1:
                media["audio_info"] = [[info] for info in media["audio_info"][0]]

            # Generate
            output_ids = self.model.generate(
                input_ids=input_ids,
                media=media,
                media_config=media_config,
                generation_config=self.generation_config,
            )

            # Decode output
            response = self.processor.tokenizer.batch_decode(
                output_ids,
                skip_special_tokens=True
            )

            return response[0] if response else ""

        except Exception as e:
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            return None  # failed call, counted as a failed sample
