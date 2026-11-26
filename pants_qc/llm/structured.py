"""Structured JSON generation with schema validation and bounded retries."""

import json

from pants_qc.config import qwen_mode
from pants_qc.llm.factory import create_llm_engine
from pants_qc.llm.qwen38_serving import request_options

QWEN38_PREFIX = "vllm-Qwen/Qwen3.8"
THINKING_TOKEN_FACTOR = 2  # Reasoning tokens count against max_tokens, so a thinking request needs more room.


def structured_generate(model_string, schema_name, response_model, data, instructions, *, max_tokens,
                      schema=None, validate=None):
    engine = create_llm_engine(model_string=model_string, is_multimodal=False)
    schema = response_model.model_json_schema() if schema is None else schema
    prompt_data = {**data, "schema": schema}
    options = {"temperature": 0}
    if model_string.startswith("vllm-"):
        options["response_format"] = {"type": "json_object"}
        if model_string.startswith(QWEN38_PREFIX):
            # Without a client mode the server's QWEN_MODE profile supplies every sampling value.
            options.update(temperature=None, top_p=None, presence_penalty=None)
            if (mode := qwen_mode()) is not None:
                options.update(request_options(mode))
                if mode == "thinking":
                    max_tokens *= THINKING_TOKEN_FACTOR
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            }
        else:
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    attempts = 3 if validate is not None else 1
    for attempt in range(1, attempts + 1):
        response = engine(json.dumps(prompt_data, ensure_ascii=False), system_prompt=instructions,
                          max_tokens=max_tokens, **options)
        try:
            result = response_model.model_validate_json(response)
            if validate is not None:
                validate(result)
            return result
        except ValueError as error:
            if attempt == attempts:
                if attempts == 1:
                    raise
                raise ValueError(f"Invalid {schema_name} response after {attempts} attempts: {error}") from error
            prompt_data["validation_feedback"] = {
                "error": str(error), "previous_response": response,
                "instruction": "Correct the validation error and return the complete decision using the supplied evidence.",
            }
