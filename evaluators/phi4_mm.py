
import torch
import librosa
import re
from typing import List, Dict, Any
from .base import BaseEvaluator
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

class Phi4MultiModalEvaluator(BaseEvaluator):
    """Evaluator for Phi-4-Multimodal-Instruct"""

    def __init__(self, model_name: str = "microsoft/Phi-4-multimodal-instruct", device: str = "auto", **kwargs):
        # Filter out kwargs not relevant to this evaluator
        kwargs.pop('extractor_model', None)
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.generation_config = None
        self.load_model()

    def load_model(self):
        """Load Phi-4-MM model"""
        print(f"Loading {self.model_name}...")
        
        try:
            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Load model
            model_kwargs = {
                "trust_remote_code": True, 
                "torch_dtype": "auto",
                "attn_implementation": "flash_attention_2", 
            }
            
            # self.kwargs holds CLI options (e.g. api_key) and is not passed to from_pretrained
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            ).to(device)
            
            # Load generation config
            try:
                self.generation_config = GenerationConfig.from_pretrained(self.model_name, 'generation_config.json')
            except:
                self.generation_config = GenerationConfig.from_model_config(self.model.config)

            print(f"✓ {self.model_name} loaded successfully!")
            
        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """
        Run inference with Phi-4-MM
        
        Args:
            conversation: List of message dicts. Content can be list of blocks.
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "..."},
                            {"type": "audio", "audio": "path/to.wav"}
                        ]
                    }
                ]
        """
        
        # 1. Parse conversation to build text prompt and load audios
        processed_chat = []
        audios = []
        audio_count = 0
        
        for turn in conversation:
            role = turn['role']
            content_blocks = turn['content']
            
            text_content = ""
            
            # Handle if content is just a string (fallback)
            if isinstance(content_blocks, str):
                text_content = content_blocks
            else:
                for block in content_blocks:
                    if block['type'] == 'text':
                        text_content += block['text']
                    elif block['type'] == 'audio':
                        audio_path = block['audio']
                        
                        # The processor expects 16 kHz input
                        wav, sr = librosa.load(audio_path, sr=16000, mono=True)
                        audios.append((wav, sr))
                        
                        audio_count += 1
                        # Insert audio token
                        text_content += f"<|audio_{audio_count}|>"
            
            processed_chat.append({
                'role': role,
                'content': text_content
            })
            
        # 2. Apply chat template
        prompt = self.processor.tokenizer.apply_chat_template(
            processed_chat, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Remove a trailing <|endoftext|>, as in the model card example
        if prompt.endswith('<|endoftext|>'):
            prompt = prompt.removesuffix('<|endoftext|>')

        # 3. Process inputs
        inputs = self.processor(
            text=prompt, 
            audios=audios if audios else None, 
            return_tensors='pt'
        ).to(self.model.device)
        
        # 4. Generate
        generate_ids = self.model.generate(
            **inputs,
            max_new_tokens=1000,
            generation_config=self.generation_config
        )
        
        # 5. Decode
        generate_ids = generate_ids[:, inputs['input_ids'].shape[1] :]
        response = self.processor.batch_decode(
            generate_ids, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        return response
