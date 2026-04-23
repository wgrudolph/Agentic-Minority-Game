"""
Provider-native LLM abstraction.

Routing by model prefix:
  anthropic/*  → Anthropic SDK (supports extended thinking)
  openai/*     → OpenAI SDK
  google/*     → Google GenAI SDK

Model names in configs use "provider/model-name" form.
"""
import asyncio
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    tool_calls: list[ToolCall]
    text: str
    reasoning_text: str | None
    input_tokens: int
    output_tokens: int


def _parse_model(model_str: str) -> tuple[str, str]:
    """Split 'provider/model-name' → (provider, model_name)."""
    if "/" in model_str:
        provider, model_name = model_str.split("/", 1)
        return provider.lower(), model_name
    # Guess provider from known prefixes
    if model_str.startswith("claude"):
        return "anthropic", model_str
    if model_str.startswith("gpt") or model_str.startswith("o1") or model_str.startswith("o3"):
        return "openai", model_str
    if model_str.startswith("gemini"):
        return "google", model_str
    return "anthropic", model_str


# ------------------------------------------------------------------ #
# Anthropic                                                            #
# ------------------------------------------------------------------ #

async def _call_anthropic(
    model_name: str,
    messages: list[dict],
    tools: list[dict],
    reasoning_enabled: bool,
    system: str,
) -> LLMResponse:
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    kwargs: dict[str, Any] = {
        "model": model_name,
        "max_tokens": 8192,
        "system": system,
        "messages": messages,
        "tools": tools,
    }
    if reasoning_enabled:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 5000}
        # Extended thinking requires a higher max_tokens ceiling
        kwargs["max_tokens"] = 16000

    response = await client.messages.create(**kwargs)

    tool_calls: list[ToolCall] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []

    for block in response.content:
        if block.type == "tool_use":
            tool_calls.append(ToolCall(
                id=block.id,
                name=block.name,
                arguments=block.input,
            ))
        elif block.type == "text":
            text_parts.append(block.text)
        elif block.type == "thinking":
            reasoning_parts.append(block.thinking)

    return LLMResponse(
        tool_calls=tool_calls,
        text="\n".join(text_parts),
        reasoning_text="\n".join(reasoning_parts) if reasoning_parts else None,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


# ------------------------------------------------------------------ #
# OpenAI                                                               #
# ------------------------------------------------------------------ #

async def _call_openai(
    model_name: str,
    messages: list[dict],
    tools: list[dict],
    reasoning_enabled: bool,
    system: str,
) -> LLMResponse:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    all_messages = [{"role": "system", "content": system}] + messages

    # Convert Anthropic-style tool schemas to OpenAI format
    oai_tools = []
    for t in tools:
        oai_tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t.get("input_schema", t.get("parameters", {})),
            },
        })

    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": all_messages,
        "tools": oai_tools,
        "tool_choice": "auto",
    }

    response = await client.chat.completions.create(**kwargs)

    choice = response.choices[0]
    msg = choice.message

    tool_calls: list[ToolCall] = []
    if msg.tool_calls:
        import json
        for tc in msg.tool_calls:
            tool_calls.append(ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments),
            ))

    reasoning_text = None
    # o-series models expose reasoning_content
    if hasattr(msg, "reasoning_content") and msg.reasoning_content:
        reasoning_text = msg.reasoning_content

    usage = response.usage
    return LLMResponse(
        tool_calls=tool_calls,
        text=msg.content or "",
        reasoning_text=reasoning_text,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
    )


# ------------------------------------------------------------------ #
# Google (Gemini)                                                      #
# ------------------------------------------------------------------ #

async def _call_google(
    model_name: str,
    messages: list[dict],
    tools: list[dict],
    reasoning_enabled: bool,
    system: str,
) -> LLMResponse:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    # Convert message history to Gemini content format
    gemini_contents = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        if isinstance(m["content"], str):
            gemini_contents.append(types.Content(
                role=role,
                parts=[types.Part.from_text(text=m["content"])],
            ))
        elif isinstance(m["content"], list):
            parts = []
            for block in m["content"]:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(types.Part.from_text(text=block["text"]))
            if parts:
                gemini_contents.append(types.Content(role=role, parts=parts))

    # Convert tool schemas to Gemini function declarations
    gemini_tools = []
    for t in tools:
        schema = t.get("input_schema", {})
        props = schema.get("properties", {})
        gemini_props = {}
        for prop_name, prop_def in props.items():
            prop_type = prop_def.get("type", "string").upper()
            gemini_props[prop_name] = types.Schema(
                type=getattr(types.Type, prop_type, types.Type.STRING),
                description=prop_def.get("description", ""),
                enum=prop_def.get("enum"),
            )
        gemini_tools.append(types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties=gemini_props,
                        required=schema.get("required", []),
                    ),
                )
            ]
        ))

    config_kwargs: dict[str, Any] = {
        "system_instruction": system,
        "tools": gemini_tools if gemini_tools else None,
    }
    if reasoning_enabled:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=5000,
        )

    response = await asyncio.to_thread(
        client.models.generate_content,
        model=model_name,
        contents=gemini_contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    tool_calls: list[ToolCall] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []

    for candidate in response.candidates:
        for part in candidate.content.parts:
            if part.function_call:
                tool_calls.append(ToolCall(
                    id=part.function_call.name,
                    name=part.function_call.name,
                    arguments=dict(part.function_call.args),
                ))
            elif part.text:
                text_parts.append(part.text)
            elif hasattr(part, "thought") and part.thought:
                reasoning_parts.append(part.thought)

    usage = response.usage_metadata
    return LLMResponse(
        tool_calls=tool_calls,
        text="\n".join(text_parts),
        reasoning_text="\n".join(reasoning_parts) if reasoning_parts else None,
        input_tokens=usage.prompt_token_count if usage else 0,
        output_tokens=usage.candidates_token_count if usage else 0,
    )


# ------------------------------------------------------------------ #
# Public interface                                                      #
# ------------------------------------------------------------------ #

async def call_llm(
    model: str,
    messages: list[dict],
    tools: list[dict],
    system: str,
    reasoning_enabled: bool = True,
) -> LLMResponse:
    provider, model_name = _parse_model(model)

    if provider == "anthropic":
        return await _call_anthropic(model_name, messages, tools, reasoning_enabled, system)
    elif provider == "openai":
        return await _call_openai(model_name, messages, tools, reasoning_enabled, system)
    elif provider in ("google", "gemini"):
        return await _call_google(model_name, messages, tools, reasoning_enabled, system)
    else:
        raise ValueError(f"Unknown provider '{provider}' in model string '{model}'")
