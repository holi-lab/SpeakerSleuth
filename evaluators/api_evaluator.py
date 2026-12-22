"""
Unified API evaluator supporting multiple providers (OpenAI, OpenRouter, etc.)
Supports async batch processing for faster inference
"""

import json
import base64
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from .base import BaseEvaluator


class APIResponse(str):
    """Response text with the API's finish_reason (None if the API reports none).
    The evaluation code stores finish_reason next to the raw response."""

    def __new__(cls, text: Optional[str], finish_reason: Optional[str] = None):
        obj = super().__new__(cls, text or "")
        obj.finish_reason = finish_reason
        return obj


def _to_response(response) -> APIResponse:
    """Text and finish_reason of a chat completion. A reply without content (e.g. cut off
    by max_tokens) is an empty answer, not a failed call."""
    choice = response.choices[0]
    return APIResponse(choice.message.content, getattr(choice, "finish_reason", None))


class APIEvaluator(BaseEvaluator):
    """Unified evaluator for API-based models with audio capabilities"""

    # Provider configurations
    PROVIDERS = {
        'openai': {
            'base_url': None,  # Use default OpenAI endpoint
            'api_key_env': 'OPENAI_API_KEY',
            'default_model': 'gpt-4o-audio-preview',
        },
        'openrouter': {
            'base_url': 'https://openrouter.ai/api/v1',
            'api_key_env': 'OPENROUTER_API_KEY',
            'default_model': 'openai/gpt-4o-audio-preview',
        },
        'azure': {
            'base_url': None,  # Must be provided by user
            'api_key_env': 'AZURE_OPENAI_API_KEY',
            'default_model': 'gpt-4o-audio-preview',
        },
    }

    def __init__(
        self,
        model_name: str = None,
        device: str = "auto",
        api_key: str = None,
        provider: str = 'openai',
        base_url: str = None,
        **kwargs
    ):
        """
        Initialize API evaluator

        Args:
            model_name: Model identifier (if None, uses provider default)
            device: unused (API models run remotely)
            api_key: API key (if None, reads from environment)
            provider: Provider name ('openai', 'openrouter', 'azure')
            base_url: Custom base URL (overrides provider default)
            **kwargs: Additional arguments passed to API client
        """
        # Set provider configuration
        if provider not in self.PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}. Supported: {list(self.PROVIDERS.keys())}")

        self.provider = provider
        self.provider_config = self.PROVIDERS[provider]

        # Set model name
        if model_name is None:
            model_name = self.provider_config['default_model']

        super().__init__(model_name, device, **kwargs)

        self.api_key = api_key
        self.base_url = base_url or self.provider_config['base_url']
        self.client = None
        self.async_client = None
        self.extra_kwargs = kwargs

        self.load_model()

    def load_model(self):
        """Initialize API client (both sync and async)"""
        print(f"Initializing {self.provider} client for {self.model_name}...")

        try:
            from openai import OpenAI, AsyncOpenAI
            import os

            # Get API key
            api_key = self.api_key or os.getenv(self.provider_config['api_key_env'])
            if not api_key:
                raise ValueError(
                    f"API key not provided. Set {self.provider_config['api_key_env']} "
                    f"environment variable or pass api_key parameter."
                )

            # Initialize client with optional base_url
            client_kwargs = {'api_key': api_key}
            if self.base_url:
                client_kwargs['base_url'] = self.base_url
                print(f"  Using custom base URL: {self.base_url}")

            # Create both sync and async clients
            self.client = OpenAI(**client_kwargs)
            self.async_client = AsyncOpenAI(**client_kwargs)
            print(f"✓ {self.provider.capitalize()} client initialized (sync + async) for {self.model_name}")

        except Exception as e:
            print(f"Error initializing {self.provider} client: {e}")
            raise

    def encode_audio_base64(self, audio_path: str) -> str:
        """Encode audio file to base64"""
        with open(audio_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def chat(self, conversation: List[Dict]) -> str:
        """Run inference with API"""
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

        # Call API
        try:
            # Build API call parameters
            api_params = {
                'model': self.model_name,
                'messages': messages,
                'max_tokens': self.extra_kwargs.get('max_tokens', 512),
                'temperature': self.extra_kwargs.get('temperature', 0.0),
            }

            # Add OpenRouter specific headers if using OpenRouter
            if self.provider == 'openrouter':
                # OpenRouter supports extra_headers for features like prompt caching
                extra_headers = self.extra_kwargs.get('extra_headers', {})
                if extra_headers:
                    api_params['extra_headers'] = extra_headers

            response = self.client.chat.completions.create(**api_params)

            return _to_response(response)

        except Exception as e:
            print(f"Error calling {self.provider} API: {e}")
            return None

    async def chat_async(self, conversation: List[Dict]) -> str:
        """Run async inference with API"""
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

        # Call API asynchronously
        try:
            # Build API call parameters
            api_params = {
                'model': self.model_name,
                'messages': messages,
                'max_tokens': self.extra_kwargs.get('max_tokens', 512),
                'temperature': self.extra_kwargs.get('temperature', 0.0),
            }

            # Add OpenRouter specific headers if using OpenRouter
            if self.provider == 'openrouter':
                extra_headers = self.extra_kwargs.get('extra_headers', {})
                if extra_headers:
                    api_params['extra_headers'] = extra_headers

            response = await self.async_client.chat.completions.create(**api_params)

            return _to_response(response)

        except Exception as e:
            print(f"Error calling {self.provider} API (async): {e}")
            return None

    def chat_batch(self, conversations: List[List[Dict]]) -> List[str]:
        """
        Run batch inference with async parallel processing
        Falls back to sync if async fails
        """
        try:
            # Try to get or create event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_closed():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            # Run all conversations concurrently
            tasks = [self.chat_async(conv) for conv in conversations]
            results = loop.run_until_complete(asyncio.gather(*tasks))
            return results

        except Exception as e:
            print(f"Warning: Async batch failed ({e}), falling back to sync processing")
            # Fallback to sequential processing
            return [self.chat(c) for c in conversations]

