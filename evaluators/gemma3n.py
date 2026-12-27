
import torch
from typing import List, Dict, Any
from .base import BaseEvaluator
from transformers import AutoProcessor, AutoModelForCausalLM

class Gemma3NEvaluator(BaseEvaluator):
    """Evaluator for Gemma-3n-e4b-it"""

    def __init__(self, model_name: str = "google/gemma-3n-e4b-it", device: str = "auto", **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.model = None
        self.processor = None
        self.load_model()

    def load_model(self):
        """Load Gemma-3n model"""
        print(f"Loading {self.model_name}...")
        
        try:
            try:
                from transformers import Gemma3nForConditionalGeneration
            except ImportError:
                # Older transformers versions: load through the Auto class
                print("Gemma3nForConditionalGeneration not found in transformers, trying AutoModel...")
                Gemma3nForConditionalGeneration = None

            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Load model
            model_class = Gemma3nForConditionalGeneration if Gemma3nForConditionalGeneration else AutoModelForCausalLM
            
            self.model = model_class.from_pretrained(
                self.model_name,
                device_map=self.device,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            ).eval()

            print(f"✓ {self.model_name} loaded successfully!")
            
        except Exception as e:
            print(f"Error loading {self.model_name}: {e}")
            raise

    def chat(self, conversation: List[Dict]) -> str:
        """
        Run inference with Gemma-3n
        """
        # Convert internal conversation format to Gemma messages
        messages = []
        
        # Gemma enforces user/model alternation and has no separate system role, so the
        # system prompt is merged into the first user message.
        system_text = "You are a helpful assistant."
        
        for i, turn in enumerate(conversation):
            role = turn['role']
            content_blocks = turn['content']
            
            gemma_content = []
            
            # Prepend the system prompt to the first message
            if i == 0:
                gemma_content.append({"type": "text", "text": system_text + "\n\n"})
            
            if isinstance(content_blocks, str):
                gemma_content.append({"type": "text", "text": content_blocks})
            else:
                for block in content_blocks:
                    if block['type'] == 'text':
                        gemma_content.append({"type": "text", "text": block['text']})
                    elif block['type'] == 'audio':
                        gemma_content.append({"type": "audio", "audio": block['audio']})
                    elif block['type'] == 'image':
                        gemma_content.append({"type": "image", "image": block['image']})
            
            # The chat template reads only the first block of a system message
            if role == 'system':
                gemma_content = [{"type": "text", "text": "".join(b["text"] for b in gemma_content)}]

            messages.append({
                "role": role,
                "content": gemma_content
            })
            
        # Inference
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = self.model.generate(
                **inputs, 
                max_new_tokens=1000, 
                do_sample=False
            )
            generation = generation[0][input_len:]

        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return decoded
