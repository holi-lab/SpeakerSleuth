"""
GPT-4o-audio evaluator using OpenAI API
"""

import json
import base64
from pathlib import Path
from typing import List, Dict, Any
from .base import BaseEvaluator


class GPT4OAudioEvaluator(BaseEvaluator):
    """Evaluator for GPT-4o with audio capabilities"""

    def __init__(self, model_name: str = "gpt-4o-audio-preview", device: str = "auto", api_key: str = None, **kwargs):
        super().__init__(model_name, device, **kwargs)
        self.api_key = api_key
        self.client = None
        self.load_model()

    def load_model(self):
        """Initialize OpenAI client"""
        print(f"Initializing {self.model_name}...")

        try:
            from openai import OpenAI
            import os

            api_key = self.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY or pass api_key parameter.")

            self.client = OpenAI(api_key=api_key)
            print(f"✓ OpenAI client initialized for {self.model_name}")

        except Exception as e:
            print(f"Error initializing OpenAI client: {e}")
            raise

    def encode_audio_base64(self, audio_path: str) -> str:
        """Encode audio file to base64"""
        with open(audio_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with GPT-4o-audio"""
        # Convert conversation format to OpenAI API format
        messages = []

        for msg in conversation:
            role = msg.get('role', 'user')
            content_list = msg.get('content', [])

            # Build content array
            formatted_content = []

            for item in content_list:
                item_type = item.get('type')

                if item_type == 'text':
                    formatted_content.append({
                        "type": "text",
                        "text": item.get('text', '')
                    })

                elif item_type == 'audio':
                    audio_path = item.get('audio')
                    audio_b64 = self.encode_audio_base64(audio_path)
                    formatted_content.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_b64,
                            "format": "wav"
                        }
                    })

            messages.append({
                "role": role,
                "content": formatted_content
            })

        # Call OpenAI API
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=512,
                temperature=0.0
            )

            return response.choices[0].message.content

        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return None

