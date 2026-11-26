"""Apply Qwen3.8 sampling defaults to vLLM Chat Completions requests."""

import json
import os


# Official Qwen3.8 recommendations for Chat Completions (https://huggingface.co/Qwen/Qwen3.8-27B#api-usage).
SAMPLING = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "instruct": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 1.5, "repetition_penalty": 1.0},
}
THINKING_EFFORT = "medium"
# Sampling fields that are not OpenAI parameters and must travel in the request body's extra fields.
VLLM_ONLY_FIELDS = ("top_k", "min_p", "repetition_penalty")


def request_options(mode):
    """Client keyword arguments that make one request follow the recommended profile for ``mode``."""
    sampling = SAMPLING[mode]
    extra_body = {key: sampling[key] for key in VLLM_ONLY_FIELDS}
    extra_body["chat_template_kwargs"] = {"enable_thinking": mode == "thinking"}
    if mode == "thinking":
        extra_body["reasoning_effort"] = THINKING_EFFORT
    return {key: sampling[key] for key in ("temperature", "top_p", "presence_penalty")} | {"extra_body": extra_body}


def apply_defaults(request, mode):
    template = request.get("chat_template_kwargs")
    if template is None:
        template = {}
    if not isinstance(template, dict):
        return False

    effort = request.get("reasoning_effort") or template.get("reasoning_effort")
    thinking = template.get("enable_thinking", mode == "thinking" if effort is None else effort != "none")
    if not isinstance(thinking, bool):
        return False

    template.setdefault("enable_thinking", thinking)
    request["chat_template_kwargs"] = template
    if thinking and effort is None:
        request["reasoning_effort"] = THINKING_EFFORT

    for key, value in SAMPLING["thinking" if thinking else "instruct"].items():
        if request.get(key) is None:
            request[key] = value
    return True


class Qwen38Defaults:
    """Set request defaults, including presence_penalty on vLLM versions that require it per request."""

    def __init__(self, app):
        self.app = app
        self.mode = os.environ.get("QWEN_MODE", "instruct")
        if self.mode not in SAMPLING:
            raise ValueError("QWEN_MODE must be thinking or instruct.")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return

        chunks = []
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunks.append(event.get("body", b""))
            if not event.get("more_body", False):
                break
        body = b"".join(chunks)

        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict) and apply_defaults(payload, self.mode):
            body = json.dumps(payload, ensure_ascii=True).encode()
            headers = [(key, value) for key, value in scope["headers"] if key.lower() != b"content-length"]
            scope = {**scope, "headers": [*headers, (b"content-length", str(len(body)).encode())]}

        delivered = False

        async def receive_body():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, receive_body, send)
