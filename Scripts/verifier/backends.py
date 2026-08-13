from __future__ import annotations

import os
from collections.abc import Callable


def api_key(env_name: str) -> str:
    key = os.environ.get(env_name)
    if not key:
        raise SystemExit(f"${env_name} is not set")
    return key


def build_call_fn(
    backend: str, model: str, schema: type, base_url: str | None, key: str
) -> Callable[[str], str]:
    if backend == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0,
            service_tier="flex",
            max_output_tokens=32768,
            thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        )

        def call(prompt: str) -> str:
            response = client.models.generate_content(
                model=model, contents=prompt, config=config
            )
            candidates = response.candidates or []
            finish = getattr(candidates[0], "finish_reason", None) if candidates else None
            if finish is not None and str(finish).endswith("MAX_TOKENS"):
                raise RuntimeError("response truncated at max_output_tokens")
            return response.text

        return call

    # UNI-GPT
    if backend == "openai":
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=key)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "verification_result",
                "schema": schema.model_json_schema(),
            },
        }

        def call(prompt: str) -> str:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format=response_format,
            )
            return response.choices[0].message.content

        return call

    raise SystemExit(f"unknown backend: {backend}")
