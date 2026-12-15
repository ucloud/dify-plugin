import base64
import json
import logging
import uuid
from collections.abc import Generator
from typing import Optional, Union, cast

import httpx
import openai
import tiktoken
from dify_plugin import LargeLanguageModel
from dify_plugin.entities import I18nObject
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeError,
)
from dify_plugin.entities.model import (
    AIModelEntity,
    FetchFrom,
    ModelType,
    PriceConfig,
)
from dify_plugin.entities.model.llm import (
    LLMResult,
    LLMResultChunk,
    LLMResultChunkDelta,
    LLMUsage,
)
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    ImagePromptMessageContent,
    PromptMessage,
    PromptMessageContentType,
    PromptMessageTool,
    SystemPromptMessage,
    TextPromptMessageContent,
    ToolPromptMessage,
    UserPromptMessage,
)

# Gemini-protocol models (for example gemini-nano-banana-3) are served by
# ModelVerse on the /v1beta Gemini-compatible endpoint instead of the
# OpenAI-compatible /v1 endpoint.
GEMINI_BASE_URL = "https://api.modelverse.cn/v1beta"
GEMINI_TIMEOUT_SECONDS = 600.0
GEMINI_CONNECT_TIMEOUT_SECONDS = 30.0


class UcloudMaasLargeLanguageModel(LargeLanguageModel):
    """
    Model class for ucloud-maas large language model.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._client_cache = {}

    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: Optional[list[PromptMessageTool]] = None,
        stop: Optional[list[str]] = None,
        stream: bool = True,
        user: Optional[str] = None,
    ) -> Union[LLMResult, Generator]:
        """
        Invoke large language model using OpenAI SDK

        :param model: model name
        :param credentials: model credentials
        :param prompt_messages: prompt messages
        :param model_parameters: model parameters
        :param tools: tools for tool calling
        :param stop: stop words
        :param stream: is stream response
        :param user: unique user id
        :return: full response or stream response chunk generator result
        """
        key = credentials.get("openai_api_key")
        if not key:
            raise CredentialsValidateFailedError("API Key is required")

        if self._is_gemini_model(model):
            return self._invoke_gemini(model, credentials, prompt_messages, model_parameters, stream)

        client = self._get_client(key)

        messages = [self._convert_prompt_message_to_dict(m) for m in prompt_messages]

        # Thinking-mode switches are not part of the OpenAI SDK signature, so
        # they must be sent through `extra_body`.
        extra_body: dict = {}
        thinking = model_parameters.pop("thinking", None)
        if thinking is not None:
            extra_body["thinking"] = thinking if isinstance(thinking, dict) else {"type": thinking}
        for key in ("enable_thinking", "thinking_enabled"):
            value = model_parameters.pop(key, None)
            if value is not None:
                extra_body[key] = value

        request_params = {
            "model": model,
            "messages": messages,
            "stream": stream,
            **model_parameters
        }

        if extra_body:
            request_params["extra_body"] = extra_body

        if tools:
            # Dify uses the current tool-calling message format (assistant
            # `tool_calls` followed by `role=tool` messages).  Sending those
            # messages together with the deprecated `functions` parameter is
            # rejected by OpenAI-compatible gateways.
            request_params.pop("functions", None)
            request_params.pop("function_call", None)
            request_params["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
        
        if stop:
            request_params["stop"] = stop

        try:
            if stream:
                return self._invoke_stream(client, request_params, prompt_messages, credentials)
            else:
                return self._invoke_sync(client, request_params, prompt_messages, credentials)
        except openai.AuthenticationError:
            raise CredentialsValidateFailedError("Invalid API Key")
        except openai.PermissionDeniedError:
            raise CredentialsValidateFailedError("API Key access denied")
        except openai.RateLimitError:
            raise InvokeError("Rate limit exceeded")
        except openai.APIError as e:
            raise InvokeError(f"API error: {str(e)}")
        except Exception as e:
            raise InvokeError(f"Unknown error: {str(e)}")

    def _get_client(self, api_key: str) -> openai.OpenAI:
        """Get cached OpenAI client or create new one"""
        if api_key not in self._client_cache:
            self._client_cache[api_key] = openai.OpenAI(
                api_key=api_key,
                base_url="https://api.modelverse.cn/v1"
            )
        return self._client_cache[api_key]

    @staticmethod
    def _is_gemini_model(model: str) -> bool:
        return (model or "").lower().startswith("gemini-")

    @staticmethod
    def _gemini_supports_image_output(model: str) -> bool:
        name = (model or "").lower()
        return "banana" in name or "image" in name

    @staticmethod
    def _gemini_headers(api_key: str) -> dict:
        return {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _gemini_model_url(model: str, action: str) -> str:
        model_name = (model or "").removeprefix("models/")
        return f"{GEMINI_BASE_URL}/models/{model_name}:{action}"

    @staticmethod
    def _gemini_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except Exception:
            return response.text[:500] if response.text else f"HTTP {response.status_code}"
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            return error.get("message") or json.dumps(error, ensure_ascii=False)
        if error:
            return str(error)
        return json.dumps(payload, ensure_ascii=False)[:500]

    def _raise_gemini_error(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        if response.status_code in (401, 403):
            raise CredentialsValidateFailedError("Invalid API Key")
        message = self._gemini_error_message(response)
        if response.status_code == 429:
            raise InvokeError(f"Rate limit exceeded: {message}")
        raise InvokeError(f"Gemini API error ({response.status_code}): {message}")

    def _to_gemini_inline_data(self, content: ImagePromptMessageContent) -> dict:
        data = content.data or ""
        if data.startswith("data:"):
            header, _, base64_data = data.partition(",")
            mime_type = header[5:].split(";")[0] or "image/png"
            return {"mimeType": mime_type, "data": base64_data}
        if data.startswith(("http://", "https://")):
            try:
                response = httpx.get(data, timeout=GEMINI_CONNECT_TIMEOUT_SECONDS, follow_redirects=True)
                response.raise_for_status()
            except httpx.HTTPError as e:
                raise InvokeError(f"Failed to download image for Gemini input: {str(e)}")
            mime_type = response.headers.get("content-type", "image/png").split(";")[0]
            return {"mimeType": mime_type, "data": base64.b64encode(response.content).decode()}
        image_format = getattr(content, "format", None) or "png"
        return {"mimeType": f"image/{image_format}", "data": data}

    def _build_gemini_request(
        self,
        model: str,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
    ) -> dict:
        contents: list[dict] = []
        system_texts: list[str] = []

        for message in prompt_messages:
            if isinstance(message, SystemPromptMessage):
                if message.content:
                    system_texts.append(message.content)
                continue

            role = "model" if isinstance(message, AssistantPromptMessage) else "user"
            parts: list[dict] = []
            if isinstance(message.content, list):
                for content in message.content:
                    if content.type == PromptMessageContentType.TEXT:
                        text_content = cast(TextPromptMessageContent, content)
                        if text_content.data:
                            parts.append({"text": text_content.data})
                    elif content.type == PromptMessageContentType.IMAGE:
                        image_content = cast(ImagePromptMessageContent, content)
                        parts.append({"inlineData": self._to_gemini_inline_data(image_content)})
            elif isinstance(message.content, str) and message.content:
                parts.append({"text": message.content})

            if not parts:
                continue
            contents.append({"role": role, "parts": parts})

        if system_texts:
            system_text = "\n\n".join(system_texts)
            if contents:
                contents[0]["parts"].insert(0, {"text": system_text})
            else:
                contents.append({"role": "user", "parts": [{"text": system_text}]})

        generation_config: dict = {
            "responseModalities": ["TEXT", "IMAGE"] if self._gemini_supports_image_output(model) else ["TEXT"]
        }
        image_config: dict = {}
        if model_parameters.get("aspect_ratio"):
            image_config["aspectRatio"] = str(model_parameters["aspect_ratio"])
        if model_parameters.get("image_size"):
            image_config["imageSize"] = str(model_parameters["image_size"])
        if image_config:
            generation_config["imageConfig"] = image_config
        if model_parameters.get("thinking_level"):
            generation_config["thinkingConfig"] = {
                "thinkingLevel": str(model_parameters["thinking_level"])
            }

        return {"contents": contents, "generationConfig": generation_config}

    def _gemini_parts_to_content(self, parts: list[dict]) -> str:
        chunks: list[str] = []
        for part in parts:
            if part.get("thought"):
                continue
            text = part.get("text")
            if text:
                chunks.append(text)
            inline_data = part.get("inlineData") or part.get("inline_data")
            if inline_data and inline_data.get("data"):
                mime_type = inline_data.get("mimeType") or inline_data.get("mime_type") or "image/png"
                chunks.append(f"data:{mime_type};base64,{inline_data['data']}")
        return "\n".join(chunk for chunk in chunks if chunk)

    @staticmethod
    def _map_gemini_finish_reason(finish_reason: Optional[str]) -> str:
        if finish_reason == "MAX_TOKENS":
            return "length"
        if finish_reason in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
            return "content_filter"
        return "stop"

    def _gemini_finish_reason(self, data: dict) -> str:
        candidates = data.get("candidates") or []
        finish_reason = candidates[0].get("finishReason") if candidates else None
        return self._map_gemini_finish_reason(finish_reason)

    def _gemini_usage(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        usage_metadata: dict,
    ) -> LLMUsage:
        prompt_tokens = int(usage_metadata.get("promptTokenCount") or 0)
        completion_tokens = int(usage_metadata.get("candidatesTokenCount") or 0) + int(
            usage_metadata.get("thoughtsTokenCount") or 0
        )
        if not prompt_tokens:
            prompt_tokens = self._num_tokens_from_messages(model, prompt_messages)
        return self._calc_response_usage(model, credentials, prompt_tokens, completion_tokens)

    def _invoke_gemini(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        stream: bool,
    ) -> Union[LLMResult, Generator]:
        payload = self._build_gemini_request(model, prompt_messages, model_parameters)
        if stream:
            return self._invoke_gemini_stream(model, credentials, payload, prompt_messages)
        return self._invoke_gemini_sync(model, credentials, payload, prompt_messages)

    def _invoke_gemini_sync(
        self,
        model: str,
        credentials: dict,
        payload: dict,
        prompt_messages: list[PromptMessage],
    ) -> LLMResult:
        try:
            response = httpx.post(
                self._gemini_model_url(model, "generateContent"),
                headers=self._gemini_headers(credentials.get("openai_api_key")),
                json=payload,
                timeout=httpx.Timeout(GEMINI_TIMEOUT_SECONDS, connect=GEMINI_CONNECT_TIMEOUT_SECONDS),
            )
        except httpx.HTTPError as e:
            raise InvokeError(f"Gemini request failed: {str(e)}")

        self._raise_gemini_error(response)
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback")
            raise InvokeError(
                f"Gemini API returned no candidates: {json.dumps(feedback, ensure_ascii=False)}"
                if feedback
                else "Gemini API returned no candidates"
            )

        content = self._gemini_parts_to_content((candidates[0].get("content") or {}).get("parts") or [])
        finish_reason = self._gemini_finish_reason(data)
        if not content:
            raise InvokeError(f"Gemini API returned empty content (finishReason: {finish_reason})")

        usage = self._gemini_usage(model, credentials, prompt_messages, data.get("usageMetadata") or {})
        return LLMResult(
            model=model,
            prompt_messages=[],
            message=AssistantPromptMessage(content=content),
            usage=usage,
        )

    def _invoke_gemini_stream(
        self,
        model: str,
        credentials: dict,
        payload: dict,
        prompt_messages: list[PromptMessage],
    ) -> Generator:
        finish_reason = "stop"
        usage_metadata: dict = {}
        url = self._gemini_model_url(model, "streamGenerateContent") + "?alt=sse"

        try:
            with httpx.Client(
                timeout=httpx.Timeout(GEMINI_TIMEOUT_SECONDS, connect=GEMINI_CONNECT_TIMEOUT_SECONDS)
            ) as client:
                with client.stream(
                    "POST",
                    url,
                    headers=self._gemini_headers(credentials.get("openai_api_key")),
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        response.read()
                        self._raise_gemini_error(response)

                    for line in response.iter_lines():
                        if not line or not line.strip().startswith("data:"):
                            continue
                        data_str = line.strip()[len("data:"):].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue
                        if event.get("error"):
                            error = event["error"]
                            message = error.get("message") if isinstance(error, dict) else str(error)
                            raise InvokeError(f"Gemini API error: {message}")
                        if event.get("usageMetadata"):
                            usage_metadata = event["usageMetadata"]

                        for candidate in event.get("candidates") or []:
                            chunk_content = self._gemini_parts_to_content(
                                (candidate.get("content") or {}).get("parts") or []
                            )
                            if chunk_content:
                                yield LLMResultChunk(
                                    model=model,
                                    prompt_messages=[],
                                    delta=LLMResultChunkDelta(
                                        index=0,
                                        message=AssistantPromptMessage(content=chunk_content),
                                    ),
                                )
                            if candidate.get("finishReason"):
                                finish_reason = self._map_gemini_finish_reason(candidate["finishReason"])
        except httpx.HTTPError as e:
            raise InvokeError(f"Gemini request failed: {str(e)}")

        usage = self._gemini_usage(model, credentials, prompt_messages, usage_metadata)
        yield LLMResultChunk(
            model=model,
            prompt_messages=[],
            delta=LLMResultChunkDelta(
                index=0,
                message=AssistantPromptMessage(content=""),
                usage=usage,
                finish_reason=finish_reason,
            ),
        )

    def _validate_gemini_credentials(self, model: str, api_key: str) -> None:
        try:
            response = httpx.get(
                f"{GEMINI_BASE_URL}/models",
                headers=self._gemini_headers(api_key),
                timeout=GEMINI_CONNECT_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as e:
            raise CredentialsValidateFailedError(f"API error: {str(e)}")

        if response.status_code in (401, 403):
            raise CredentialsValidateFailedError("Invalid API Key")
        if response.status_code >= 400:
            raise CredentialsValidateFailedError(
                f"API error ({response.status_code}): {self._gemini_error_message(response)}"
            )

        model_name = (model or "").removeprefix("models/")
        available_models = {
            (item.get("name") or "").removeprefix("models/")
            for item in (response.json().get("models") or [])
            if isinstance(item, dict)
        }
        if model_name not in available_models:
            raise CredentialsValidateFailedError(f"Model {model} is not available for this API Key")

    def _update_usage_with_details(self, usage: LLMUsage, chunk_usage) -> LLMUsage:
        """
        Update usage object with detailed token information from OpenAI API response
        
        :param usage: Current LLMUsage object
        :param chunk_usage: Usage information from OpenAI API response
        :return: Updated LLMUsage object
        """
        usage.prompt_tokens = (
            chunk_usage.prompt_tokens or 0
        )
        usage.completion_tokens = (
            chunk_usage.completion_tokens or 0
        )
        usage.total_tokens = (
            chunk_usage.total_tokens or 0
        )
        
     
        return usage

    def _invoke_stream(self, client: openai.OpenAI, request_params: dict, prompt_messages: list[PromptMessage], credentials: dict) -> Generator:
        """Handle streaming invocation using OpenAI SDK"""
        try:
            stream = client.chat.completions.create(**request_params)
            is_reasoning_started = False
            full_assistant_content = ""
            tool_call_storage: dict[int, AssistantPromptMessage.ToolCall] = {}
            prompt_tokens = 0
            completion_tokens = 0
            
            usage = LLMUsage(
                prompt_tokens=0, prompt_unit_price=0.0, prompt_price_unit="0", prompt_price=0.0,
                completion_tokens=0, completion_unit_price=0.0, completion_price_unit="0", completion_price=0.0,
                total_tokens=0, total_price=0.0, currency="USD", latency=0.0
            )
            
            for chunk in stream:
                if not chunk.choices:
                    if hasattr(chunk, 'usage') and chunk.usage:
                        chunk_usage = chunk.usage
                        prompt_tokens = (
                            chunk_usage.prompt_tokens or 0
                        )
                        completion_tokens = (
                            chunk_usage.completion_tokens or 0
                        )
                    continue
                    
                choice = chunk.choices[0]
                delta = choice.delta
                finish_reason = getattr(choice, 'finish_reason', None)
                
                if hasattr(chunk, 'usage') and chunk.usage:
                    chunk_usage = chunk.usage
                    prompt_tokens = (
                        chunk_usage.prompt_tokens or 0
                    )
                    completion_tokens = (
                        chunk_usage.completion_tokens or 0
                    )

                response_tool_calls = getattr(delta, "tool_calls", None)
                if response_tool_calls:
                    self._merge_response_tool_call_deltas(
                        response_tool_calls, tool_call_storage
                    )
                else:
                    # Keep response compatibility with gateways that still
                    # return the deprecated `function_call` shape.
                    response_function_call = getattr(delta, "function_call", None)
                    if response_function_call:
                        self._merge_response_tool_call_deltas(
                            [response_function_call], tool_call_storage
                        )

                tool_calls = []
                if finish_reason and tool_call_storage:
                    tool_calls = [
                        tool_call_storage[index]
                        for index in sorted(tool_call_storage)
                    ]

                delta_message = {}
                
                if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                    delta_message["reasoning_content"] = delta.reasoning_content
                
                if hasattr(delta, 'content') and delta.content:
                    delta_message["content"] = delta.content
                    full_assistant_content += delta.content
                
                if delta_message.get("reasoning_content") or delta_message.get("content") or tool_calls:
                    processed_content, is_reasoning_started = self._wrap_thinking_by_reasoning_content(
                        delta_message, is_reasoning_started
                    )
                    
                    message = AssistantPromptMessage(content=processed_content or "", tool_calls=tool_calls)
                    
                    if finish_reason:
                        if not prompt_tokens:
                            prompt_tokens = (
                                self._num_tokens_from_messages(request_params.get("model"), prompt_messages)
                            )
                        if not completion_tokens:
                            full_assistant_prompt_message = AssistantPromptMessage(
                                content=full_assistant_content, tool_calls=tool_calls
                            )
                            completion_tokens = (
                                self._num_tokens_from_messages(
                                    request_params.get("model"), [full_assistant_prompt_message]
                                )
                            )
                        usage = self._calc_response_usage(
                            request_params.get("model"), credentials, prompt_tokens, completion_tokens
                        )

                    yield LLMResultChunk(
                        model=chunk.model,
                        prompt_messages=[],
                        delta=LLMResultChunkDelta(
                            index=choice.index,
                            message=message,
                            usage=usage if finish_reason else None,
                            finish_reason=finish_reason
                        )
                    )
                
                elif finish_reason:
                    tool_calls = [
                        tool_call_storage[index]
                        for index in sorted(tool_call_storage)
                    ]
                    if not prompt_tokens:
                        prompt_tokens = (
                            self._num_tokens_from_messages(request_params.get("model"), prompt_messages)
                        )
                    if not completion_tokens:
                        full_assistant_prompt_message = AssistantPromptMessage(
                            content=full_assistant_content, tool_calls=tool_calls
                        )
                        completion_tokens = (
                            self._num_tokens_from_messages(
                                request_params.get("model"), [full_assistant_prompt_message]
                            )
                        )
                    usage = self._calc_response_usage(
                        request_params.get("model"), credentials, prompt_tokens, completion_tokens
                    )
                    yield LLMResultChunk(
                        model=chunk.model,
                        prompt_messages=[],
                        delta=LLMResultChunkDelta(
                            index=choice.index,
                            message=AssistantPromptMessage(
                                content="", tool_calls=tool_calls
                            ),
                            usage=usage,
                            finish_reason=finish_reason
                        )
                    )
                    
        except Exception as e:
            raise InvokeError(f"Streaming error: {str(e)}")

    def _invoke_sync(self, client: openai.OpenAI, request_params: dict, prompt_messages: list[PromptMessage], credentials: dict) -> LLMResult:
        """Handle synchronous invocation using OpenAI SDK"""
        try:
            response = client.chat.completions.create(**request_params)
            
            if not response.choices:
                raise InvokeError("No choices in response")
            
            choice = response.choices[0]
            message = choice.message
            
            message_dict = {}
            
            if hasattr(message, 'reasoning_content') and message.reasoning_content:
                content = f"<think>\n{message.reasoning_content}\n</think>"
                if hasattr(message, 'content') and message.content:
                    content += message.content
                message_dict["content"] = content
            elif hasattr(message, 'content') and message.content:
                message_dict["content"] = message.content
            
            response_tool_calls = getattr(message, "tool_calls", None)
            if response_tool_calls:
                tool_calls = self._extract_response_tool_calls(response_tool_calls)
            else:
                # Keep response compatibility with legacy gateways.
                function_call = self._extract_response_function_call(
                    getattr(message, "function_call", None)
                )
                tool_calls = [function_call] if function_call else []
            
            assistant_message = AssistantPromptMessage(
                content=message_dict.get("content"),
                tool_calls=tool_calls
            )

            prompt_tokens = 0
            completion_tokens = 0
            
            if response.usage:
                prompt_tokens = (
                    response.usage.prompt_tokens
                )
                completion_tokens = (
                    response.usage.completion_tokens
                )
            else:
                prompt_tokens = (
                    self._num_tokens_from_messages(request_params.get("model"), prompt_messages)
                )
                completion_tokens = (
                    self._num_tokens_from_messages(request_params.get("model"), [assistant_message])
                )

            usage = self._calc_response_usage(
                request_params.get("model"), credentials, prompt_tokens, completion_tokens
            )

            return LLMResult(
                model=response.model,
                prompt_messages=[],
                message=assistant_message,
                usage=usage
            )
            
        except Exception as e:
            raise InvokeError(f"Sync error: {str(e)}")

    def get_num_tokens(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        tools: Optional[list[PromptMessageTool]] = None,
    ) -> int:
        """
        Get number of tokens for given prompt messages using tiktoken
        
        :param model: model name
        :param credentials: model credentials  
        :param prompt_messages: prompt messages
        :param tools: tools for tool calling
        :return: token count
        """
        return self._num_tokens_from_messages(model, prompt_messages, tools)



    def _num_tokens_from_messages(
        self,
        model: str,
        messages: list[PromptMessage],
        tools: Optional[list[PromptMessageTool]] = None,
    ) -> int:
        encoding = tiktoken.get_encoding("cl100k_base")
        
        tokens_per_message = 3
        tokens_per_name = 1

        num_tokens = 0
        messages_dict = [self._convert_prompt_message_to_dict(m) for m in messages]
        for message in messages_dict:
            num_tokens += tokens_per_message
            for key, value in message.items():
                if isinstance(value, list):
                    text = ""
                    for item in value:
                        if isinstance(item, dict) and item["type"] == "text":
                            text += item["text"]
                    value = text

                if key == "tool_calls":
                    for tool_call in value:
                        for t_key, t_value in tool_call.items():
                            num_tokens += len(encoding.encode(t_key))
                            if t_key == "function":
                                for f_key, f_value in t_value.items():
                                    num_tokens += len(encoding.encode(f_key))
                                    num_tokens += len(encoding.encode(f_value))
                            else:
                                num_tokens += len(encoding.encode(t_key))
                                num_tokens += len(encoding.encode(t_value))
                else:
                    num_tokens += len(encoding.encode(str(value)))

                if key == "name":
                    num_tokens += tokens_per_name

        num_tokens += 3

        if tools:
            num_tokens += self._num_tokens_for_tools(encoding, tools)

        return num_tokens

    def _num_tokens_for_tools(
        self, encoding: tiktoken.Encoding, tools: list[PromptMessageTool]
    ) -> int:
        """
        Calculate num tokens for tool calling with tiktoken package.
        """
        num_tokens = 0
        for tool in tools:
            num_tokens += len(encoding.encode("type"))
            num_tokens += len(encoding.encode("function"))
            num_tokens += len(encoding.encode("name"))
            num_tokens += len(encoding.encode(tool.name))
            num_tokens += len(encoding.encode("description"))
            num_tokens += len(encoding.encode(tool.description))
            parameters = tool.parameters
            num_tokens += len(encoding.encode("parameters"))
            if "title" in parameters:
                num_tokens += len(encoding.encode("title"))
                num_tokens += len(encoding.encode(parameters.get("title")))
            num_tokens += len(encoding.encode("type"))
            num_tokens += len(encoding.encode(parameters.get("type")))
            if "properties" in parameters:
                num_tokens += len(encoding.encode("properties"))
                for key, value in parameters.get("properties").items():
                    num_tokens += len(encoding.encode(key))
                    for field_key, field_value in value.items():
                        num_tokens += len(encoding.encode(field_key))
                        if field_key == "enum":
                            for enum_field in field_value:
                                num_tokens += 3
                                num_tokens += len(encoding.encode(enum_field))
                        else:
                            num_tokens += len(encoding.encode(str(field_value)))
            if "required" in parameters:
                num_tokens += len(encoding.encode("required"))
                for required_field in parameters["required"]:
                    num_tokens += 3
                    num_tokens += len(encoding.encode(required_field))
        return num_tokens

    def _convert_prompt_message_to_dict(self, message: PromptMessage) -> dict:
        """
        Convert PromptMessage to dict for OpenAI API
        """
        if isinstance(message, UserPromptMessage):
            if isinstance(message.content, str):
                message_dict = {"role": "user", "content": message.content}
            else:
                sub_messages = []
                for message_content in message.content:
                    if message_content.type == PromptMessageContentType.TEXT:
                        message_content = cast(
                            TextPromptMessageContent, message_content
                        )
                        sub_message_dict = {
                            "type": "text",
                            "text": message_content.data,
                        }
                        sub_messages.append(sub_message_dict)
                    elif message_content.type == PromptMessageContentType.IMAGE:
                        message_content = cast(
                            ImagePromptMessageContent, message_content
                        )
                        sub_message_dict = {
                            "type": "image_url",
                            "image_url": {
                                "url": message_content.data,
                                "detail": message_content.detail.value,
                            },
                        }
                        sub_messages.append(sub_message_dict)
                message_dict = {"role": "user", "content": sub_messages}
        elif isinstance(message, AssistantPromptMessage):
            message_dict = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                message_dict["tool_calls"] = [
                    {
                        "id": tool_call.id,
                        "type": tool_call.type or "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in message.tool_calls
                ]
        elif isinstance(message, ToolPromptMessage):
            message_dict = {
                "role": "tool",
                "content": message.content,
                "tool_call_id": message.tool_call_id,
            }
        else:
            message_dict = {
                "role": message.role.value,
                "content": message.content
            }

        if message.name and message_dict.get("role") != "tool":
            message_dict["name"] = message.name

        return message_dict

    def _extract_response_function_call(
        self, response_function_call
    ) -> Optional[AssistantPromptMessage.ToolCall]:
        """
        Extract function call from response
        """
        tool_call = None
        if response_function_call:
            function = AssistantPromptMessage.ToolCall.ToolCallFunction(
                name=response_function_call.name or "",
                arguments=response_function_call.arguments or "",
            )
            tool_call = AssistantPromptMessage.ToolCall(
                id=response_function_call.name or "", type="function", function=function
            )
        return tool_call

    def _extract_response_tool_calls(
        self, response_tool_calls
    ) -> list[AssistantPromptMessage.ToolCall]:
        """Convert OpenAI SDK tool calls into Dify tool-call entities."""
        tool_calls = []
        for response_tool_call in response_tool_calls or []:
            function = getattr(response_tool_call, "function", None)
            if not function:
                continue
            function_name = getattr(function, "name", "") or ""
            tool_calls.append(
                AssistantPromptMessage.ToolCall(
                    id=(
                        getattr(response_tool_call, "id", "")
                        or f"call_{uuid.uuid4().hex}"
                    ),
                    type=getattr(response_tool_call, "type", "") or "function",
                    function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                        name=function_name,
                        arguments=getattr(function, "arguments", "") or "",
                    ),
                )
            )
        return tool_calls

    def _merge_response_tool_call_deltas(
        self,
        response_tool_calls,
        storage: dict[int, AssistantPromptMessage.ToolCall],
    ) -> None:
        """Merge streamed tool-call fragments, including multiple tool calls."""
        for fallback_index, response_tool_call in enumerate(response_tool_calls):
            index = getattr(response_tool_call, "index", None)
            if index is None:
                index = fallback_index

            function = getattr(response_tool_call, "function", None)
            # Legacy `function_call` deltas have no outer function object.
            if function is None:
                function = response_tool_call

            if index not in storage:
                storage[index] = AssistantPromptMessage.ToolCall(
                    id=getattr(response_tool_call, "id", "") or "",
                    type=getattr(response_tool_call, "type", "") or "function",
                    function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                        name="", arguments=""
                    ),
                )

            tool_call = storage[index]
            tool_call_id = getattr(response_tool_call, "id", None)
            if tool_call_id:
                tool_call.id = tool_call_id
            tool_call_type = getattr(response_tool_call, "type", None)
            if tool_call_type:
                tool_call.type = tool_call_type

            function_name = getattr(function, "name", None)
            if function_name:
                tool_call.function.name = function_name
                if not tool_call.id:
                    tool_call.id = f"call_{uuid.uuid4().hex}"
            function_arguments = getattr(function, "arguments", None)
            if function_arguments:
                tool_call.function.arguments += function_arguments

    def validate_credentials(self, model: str, credentials: dict) -> None:
        """
        Validate model credentials using OpenAI SDK

        :param model: model name
        :param credentials: model credentials
        :return:
        """
        try:
            key = credentials.get("openai_api_key")
            if not key:
                raise CredentialsValidateFailedError("API Key is required")

            if self._is_gemini_model(model):
                self._validate_gemini_credentials(model, key)
                return

            client = self._get_client(key)
            test_response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=1,
                stream=False
            )

            if not test_response:
                raise CredentialsValidateFailedError("Invalid response from API")

        except openai.AuthenticationError:
            raise CredentialsValidateFailedError("Invalid API Key")
        except openai.PermissionDeniedError:
            raise CredentialsValidateFailedError("API Key access denied")
        except openai.NotFoundError:
            raise CredentialsValidateFailedError(f"Model {model} not found")
        except openai.APIError as e:
            raise CredentialsValidateFailedError(f"API error: {str(e)}")
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex))

    def _invoke_error_mapping(self) -> dict:
        """
        Map the invoke error for the model using OpenAI SDK exceptions

        :return: error mapping
        """
        return {
            openai.AuthenticationError: CredentialsValidateFailedError,
            openai.PermissionDeniedError: CredentialsValidateFailedError,
            openai.NotFoundError: InvokeError,
            openai.UnprocessableEntityError: InvokeError,
            openai.RateLimitError: InvokeError,
            openai.InternalServerError: InvokeError,
            openai.BadGatewayError: InvokeError,
            openai.ServiceUnavailableError: InvokeError,
            openai.APITimeoutError: InvokeError,
        }

    def get_customizable_model_schema(
        self, model: str, credentials: dict
    ) -> AIModelEntity:
        """
        If your model supports fine-tuning, this method returns the schema of the base model
        but renamed to the fine-tuned model name.

        :param model: model name
        :param credentials: credentials

        :return: model schema
        """
        if not model.startswith("ft:"):
            base_model = model
        else:
            base_model = model.split(":")[1]

        models = self.predefined_models()
        model_map = {model.model: model for model in models}
        if base_model not in model_map:
            # Manually added Gemini image models share the same capabilities
            # (image input/output) as the predefined Gemini image models.
            fallback_schema = model_map.get("gemini-nano-banana-3") if self._gemini_supports_image_output(model) else None
            if fallback_schema:
                base_model_schema = fallback_schema
            else:
                base_model_schema = AIModelEntity(
                    model=model,
                    label=I18nObject(zh_Hans=model, en_US=model),
                    model_type=ModelType.LLM,
                    features=[],
                    fetch_from=FetchFrom.CUSTOMIZABLE_MODEL,
                    model_properties={},
                    parameter_rules=[],
                )
        else:
            base_model_schema = model_map[base_model]

        base_model_schema_features = base_model_schema.features or []
        base_model_schema_model_properties = base_model_schema.model_properties or {}
        base_model_schema_parameters_rules = base_model_schema.parameter_rules or []

        entity = AIModelEntity(
            model=model,
            label=I18nObject(zh_Hans=model, en_US=model),
            model_type=ModelType.LLM,
            features=list(base_model_schema_features),
            fetch_from=FetchFrom.CUSTOMIZABLE_MODEL,
            model_properties=dict(base_model_schema_model_properties.items()),
            parameter_rules=list(base_model_schema_parameters_rules),
            pricing=base_model_schema.pricing,
        )

        return entity
