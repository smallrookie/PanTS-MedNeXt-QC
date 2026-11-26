"""LLM clients used by report review; model servers are managed externally."""

from importlib import import_module


CLIENTS = {
    "vllm": ("vllm", "ChatVLLM"),
    "gpt": ("openai", "ChatOpenAI"),
    "o1": ("openai", "ChatOpenAI"),
    "o3": ("openai", "ChatOpenAI"),
    "o4": ("openai", "ChatOpenAI"),
    "forge": ("openai", "ChatOpenAI"),
}


def create_llm_engine(model_string, use_cache=False, is_multimodal=True, **kwargs):
    provider = model_string.split("-", 1)[0].split("/", 1)[0]
    module, name = CLIENTS[provider]
    client = getattr(import_module(f".{module}", __package__), name)
    return client(
        model_string=model_string.removeprefix("vllm-"),
        use_cache=use_cache, is_multimodal=is_multimodal, **kwargs,
    )
