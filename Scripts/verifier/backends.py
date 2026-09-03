from __future__ import annotations

from collections.abc import Callable


# uniGPT serves these behind vLLM rather than an OpenAI-compatible gateway.
VLLM_SCHEMA_MODELS = ("Llama-", "mistral-")


def build_call_fn(
    backend: str, model: str, schema: type, base_url: str | None, key: str,
    service_tier: str | None = "flex",
) -> Callable[[str], str]:
    """service_tier is Gemini only; None leaves the tier unset (the API default)."""
    if backend == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        config_kwargs = dict(
            response_mime_type="application/json", response_schema=schema, temperature=0,
            max_output_tokens=32768, thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        )
        if service_tier:
            config_kwargs["service_tier"] = service_tier
        config = types.GenerateContentConfig(**config_kwargs)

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

        # No SDK retries: a hung call would otherwise block a worker for many minutes.
        client = OpenAI(
            base_url=base_url,
            api_key=key,
            timeout=300.0,
            max_retries=0,
        )
        json_schema = schema.model_json_schema()
        if model.startswith(VLLM_SCHEMA_MODELS):
            # uniGPT proxies these behind vLLM, which wants the schema under
            # "value" and rejects OpenAI's named json_schema wrapper with 422.
            response_format = {
                "type": "json_schema",
                "value": {"schema": json_schema},
            }
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "verification_result",
                    "schema": json_schema,
                },
            }

        def call(prompt: str) -> str:
            response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0,response_format=response_format)
            return response.choices[0].message.content

        return call

    raise SystemExit(f"unknown backend: {backend}")
