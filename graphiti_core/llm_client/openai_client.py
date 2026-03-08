"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import typing

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from .config import DEFAULT_MAX_TOKENS, LLMConfig
from .openai_base_client import DEFAULT_REASONING, DEFAULT_VERBOSITY, BaseOpenAIClient


class OpenAIClient(BaseOpenAIClient):
    """
    OpenAIClient is a client class for interacting with OpenAI's language models.

    This class extends the BaseOpenAIClient and provides OpenAI-specific implementation
    for creating completions.

    Attributes:
        client (AsyncOpenAI): The OpenAI client used to interact with the API.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: bool = False,
        client: typing.Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning: str = DEFAULT_REASONING,
        verbosity: str = DEFAULT_VERBOSITY,
    ):
        """
        Initialize the OpenAIClient with the provided configuration, cache setting, and client.

        Args:
            config (LLMConfig | None): The configuration for the LLM client, including API key, model, base URL, temperature, and max tokens.
            cache (bool): Whether to use caching for responses. Defaults to False.
            client (Any | None): An optional async client instance to use. If not provided, a new AsyncOpenAI client is created.
        """
        super().__init__(config, cache, max_tokens, reasoning, verbosity)

        if config is None:
            config = LLMConfig()

        if client is None:
            self.client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        else:
            self.client = client

    async def _create_structured_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel],
        reasoning: str | None = None,
        verbosity: str | None = None,
    ):
        """Create a structured completion.

        For official OpenAI reasoning models (gpt-5/o1/o3), use the Responses API parse endpoint.
        For OpenAI-compatible endpoints (e.g. Ollama), fall back to Chat Completions JSON output.
        """
        is_reasoning_model = model.startswith(('gpt-5', 'o1', 'o3'))

        base_url = (getattr(self.config, 'base_url', None) or '').lower()
        is_official_openai = (not base_url) or ('api.openai.com' in base_url)

        # Only try Responses API parsing when it's likely supported.
        if is_reasoning_model and is_official_openai:
            request_kwargs = {
                'model': model,
                'input': messages,  # type: ignore
                'max_output_tokens': max_tokens,
                'text_format': response_model,  # type: ignore
            }

            if temperature is not None:
                # Reasoning models typically ignore temperature; OpenAI SDK handles this.
                request_kwargs['temperature'] = temperature

            if reasoning is not None:
                request_kwargs['reasoning'] = {'effort': reasoning}  # type: ignore

            if verbosity is not None:
                request_kwargs['text'] = {'verbosity': verbosity}  # type: ignore

            return await self.client.responses.parse(**request_kwargs)

        # Try OpenAI's structured output parse API for non-reasoning models.
        # This may fail on OpenAI-compatible endpoints; we'll fall back if it does.
        try:
            request_kwargs = {
                'model': model,
                'messages': messages,
                'max_tokens': max_tokens,
                'response_format': response_model,  # type: ignore[arg-type]
            }
            if temperature is not None:
                request_kwargs['temperature'] = temperature

            return await self.client.beta.chat.completions.parse(**request_kwargs)
        except Exception:
            # Fallback: prompt-inject schema and request a JSON object via chat.completions.
            serialized_schema = json.dumps(response_model.model_json_schema())
            schema_instruction = (
                f'\n\nRespond with a JSON object in the following format:\n\n{serialized_schema}'
            )

            fallback_messages: list[ChatCompletionMessageParam] = []
            appended = False
            for m in messages:
                if (
                    not appended
                    and m.get('role') == 'user'
                    and isinstance(m.get('content'), str)
                ):
                    fallback_messages.append(
                        {'role': 'user', 'content': f'{m["content"]}{schema_instruction}'}
                    )
                    appended = True
                else:
                    fallback_messages.append(m)

            if not appended and fallback_messages:
                last = fallback_messages[-1]
                if last.get('role') == 'system' and isinstance(last.get('content'), str):
                    fallback_messages[-1] = {
                        'role': 'system',
                        'content': f'{last["content"]}{schema_instruction}',
                    }

            return await self.client.chat.completions.create(
                model=model,
                messages=fallback_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={'type': 'json_object'},
            )

    async def _create_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel] | None = None,
        reasoning: str | None = None,
        verbosity: str | None = None,
    ):
        """Create a regular completion with JSON format."""
        # Reasoning models (gpt-5 family) don't support temperature
        is_reasoning_model = (
            model.startswith('gpt-5') or model.startswith('o1') or model.startswith('o3')
        )

        return await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature if not is_reasoning_model else None,
            max_tokens=max_tokens,
            response_format={'type': 'json_object'},
        )
