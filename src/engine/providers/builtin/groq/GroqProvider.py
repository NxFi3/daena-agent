
"""Groq's OpenAI-compatible streaming API with per-request resources."""
from __future__ import annotations

import asyncio
import json
import os
from typing import ClassVar
from uuid import uuid4

import httpx

from src.engine.providers.ProviderBase import ProviderBase
from src.engine.errors import OutputTokenLimitError
from src.engine.transport import (
    canonical_messages,
    emit,
    remote_options,
    seconds,
    supervise,
)
from src.models.LLMResult import LLMResult


class GroqProvider(ProviderBase):
    name = "groq"
    defaultModel = "openai/gpt-oss-120b"
    studio_output_token_key = "max_tokens"
    studio_native_context = False
    studio_api_key_env = "GROQ_API_KEY"
    defaultConfig: ClassVar[dict] = {
        "temperature": 0.3,
    }

    def generate(self, inputs):
        return asyncio.run(self._request(inputs))

    @staticmethod
    def _parse_tool_arguments(arguments: str) -> dict:
        """Validate and parse tool-call arguments."""
        if not isinstance(arguments, str) or not arguments.strip():
            raise ValueError(
                "Groq returned empty tool-call arguments"
            )

        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Groq returned invalid tool-call JSON"
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError(
                "Tool-call arguments must be a JSON object"
            )

        return parsed

    @staticmethod
    def _normalize_reasoning(options: dict) -> None:
        """Normalize optional reasoning configuration."""
        think = options.pop("think", None)

        if think is False or think == "off":
            options["reasoning"] = {"enabled": False}

        elif think is True:
            options["reasoning"] = {"effort": "medium"}

        elif isinstance(think, str):
            options["reasoning"] = {"effort": think}

    @staticmethod
    def _validate_tool_calls(calls: dict) -> list:
        """Validate and normalize collected tool calls."""
        serialized = []

        for index in sorted(calls):
            call = calls[index]

            function = call.get("function") or {}
            name = function.get("name")
            arguments = function.get("arguments")

            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "Groq returned a tool call without a function name"
                )

            parsed_arguments = GroqProvider._parse_tool_arguments(
                arguments
            )

            call_id = call.get("id") or uuid4().hex

            serialized.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            parsed_arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                }
            )

        return serialized

    async def _request(self, inputs):
        key = os.getenv("GROQ_API_KEY")

        if not key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set"
            )

        options = remote_options(
            {
                **self.defaultConfig,
                **inputs.options,
            }
        )

        total = seconds(options, "total_timeout_seconds")
        read = seconds(options, "request_timeout_seconds")
        connect = seconds(
            options,
            "connect_timeout_seconds",
            10,
        )

        base = options.pop(
            "base_url",
            "https://api.groq.com/openai/v1",
        ).rstrip("/")

        self._normalize_reasoning(options)

        if not inputs.tools:
            options.pop("tool_choice", None)
            options.pop("parallel_tool_calls", None)

        payload = {
            "model": inputs.model_name or self.defaultModel,
            "messages": canonical_messages(inputs.messages),
            "stream": True,
            "stream_options": {
                "include_usage": True,
            },
            **options,
        }

        if inputs.tools:
            payload["tools"] = inputs.tools

        callback = inputs.stream_callback

        async def consume():
            content = []
            reasoning = []
            details = []
            calls = {}

            usage = 0
            prompt_tokens = 0
            finished = None
            marker = False

            emit(
                callback,
                "generation_start",
                model=payload["model"],
                streaming=True,
            )

            timeout = httpx.Timeout(
                read,
                connect=connect,
                write=30,
                pool=10,
            )

            async with httpx.AsyncClient(
                timeout=timeout,
            ) as client:

                async with client.stream(
                    "POST",
                    base + "/chat/completions",
                    json=payload,
                    headers={
                        "Authorization": "Bearer " + key,
                        "Accept": "text/event-stream",
                        "Content-Type": "application/json",
                    },
                ) as response:

                    if response.status_code >= 400:
                        await response.aread()

                        raise RuntimeError(
                            f"Groq HTTP {response.status_code}; "
                            "check credentials, model access and provider quota"
                        )

                    async for line in response.aiter_lines():

                        if not line.startswith("data:"):
                            continue

                        data = line[5:].strip()

                        if data == "[DONE]":
                            marker = True
                            break

                        if not data:
                            continue

                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError as exc:
                            raise RuntimeError(
                                "Groq returned invalid SSE JSON"
                            ) from exc

                        if event.get("error"):
                            raise RuntimeError(
                                "Groq returned a stream error; "
                                "no partial tools executed"
                            )

                        tokens = event.get("usage") or {}

                        usage = tokens.get(
                            "total_tokens",
                            usage,
                        )

                        prompt_tokens = tokens.get(
                            "prompt_tokens",
                            prompt_tokens,
                        )

                        for choice in event.get("choices", []):

                            if choice.get("index", 0) != 0:
                                continue

                            reason = choice.get("finish_reason")

                            if reason is not None:
                                finished = reason

                            delta = choice.get("delta") or {}

                            text = delta.get("content")

                            if isinstance(text, str) and text:
                                content.append(text)

                                emit(
                                    callback,
                                    "content_delta",
                                    text=text,
                                )

                            thought = delta.get("reasoning")

                            if isinstance(thought, str) and thought:
                                reasoning.append(thought)

                                emit(
                                    callback,
                                    "thinking_delta",
                                    text=thought,
                                )

                            new_details = (
                                delta.get("reasoning_details") or []
                            )

                            if isinstance(new_details, list):
                                details.extend(new_details)

                            for tool in delta.get("tool_calls") or []:

                                index = tool.get("index", 0)

                                if not isinstance(index, int):
                                    raise ValueError(
                                        "Invalid tool-call index"
                                    )

                                target = calls.setdefault(
                                    index,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {
                                            "name": "",
                                            "arguments": "",
                                        },
                                    },
                                )

                                if tool.get("id"):
                                    target["id"] = tool["id"]

                                if tool.get("type"):
                                    target["type"] = tool["type"]

                                function = tool.get("function") or {}

                                for field in ("name", "arguments"):

                                    value = function.get(field)

                                    if value is not None:
                                        if not isinstance(value, str):
                                            raise ValueError(
                                                f"Invalid tool-call {field}"
                                            )

                                        target["function"][field] += value

            if finished in {"length", "max_tokens"}:
                raise OutputTokenLimitError(
                    "Groq reached its output-token limit; "
                    "no partial tools were executed.",
                    recovery_hint=(
                        "The previous generation was discarded "
                        "before tool execution. Continue the same "
                        "task with smaller edits/tool calls."
                    ),
                )

            if not marker or finished not in {"stop", "tool_calls"}:
                raise RuntimeError(
                    f"Groq stream incomplete or stopped with "
                    f"{finished!r}; no partial tools executed"
                )

            serialized = self._validate_tool_calls(calls)

            message = {
                "role": "assistant",
                "content": "".join(content),
            }

            if serialized:
                message["tool_calls"] = serialized

            if details:
                message["reasoning_details"] = details

            emit(
                callback,
                "generation_done",
                usage=usage,
            )

            return LLMResult(
                message["content"],
                message,
                serialized,
                "".join(reasoning) or None,
                usage,
                raw={
                    "prompt_eval_count": prompt_tokens,
                },
            )

        return await supervise(
            consume(),
            inputs.stop_event,
            total,
            callback,
        )
