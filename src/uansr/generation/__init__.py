from .base import LLMBackend  # noqa: F401
from .simulator import (DEFAULT_PROFILES, SimulatedLLM, SimulatorConfig,  # noqa: F401
                        TaskProfile, make_simulator)


def build_backend(cfg: dict, seed: int) -> LLMBackend:
    """Factory tạo backend từ mục ``backend`` trong config thực nghiệm."""
    kind = cfg.get("type", "simulator")
    if kind == "simulator":
        return make_simulator(seed=seed, scenario=cfg.get("scenario", "pattern"),
                              temperature=cfg.get("temperature", 1.0),
                              top_k_vocab=cfg.get("top_k_vocab", 20),
                              profiles=cfg.get("profiles"),
                              surface_variation=cfg.get("surface_variation", True),
                              greedy_mode=cfg.get("greedy_mode"),
                              greedy_temperature=cfg.get("greedy_temperature", 0.3))
    if kind == "hf":
        from .hf_backend import HFBackend
        return HFBackend(model_name=cfg["model_name"], temperature=cfg.get("temperature", 0.7),
                         top_p=cfg.get("top_p", 1.0), max_new_tokens=cfg.get("max_new_tokens", 12),
                         top_k_vocab=cfg.get("top_k_vocab", 20), seed=seed,
                         device=cfg.get("device"), top_k=cfg.get("top_k", 0),
                         repetition_penalty=cfg.get("repetition_penalty", 1.0))
    if kind == "api":
        from .api_backend import APIBackend
        return APIBackend(base_url=cfg.get("base_url"), model=cfg.get("model"),
                          temperature=cfg.get("temperature", 0.7), top_p=cfg.get("top_p", 1.0),
                          max_tokens=cfg.get("max_tokens", 12),
                          top_logprobs=cfg.get("top_logprobs", 20),
                          logprobs=cfg.get("logprobs", True), seed=seed,
                          api_key_env=cfg.get("api_key_env", "UANSR_API_KEY"),
                          cache_dir=cfg.get("cache_dir", "cache/api"),
                          timeout=cfg.get("timeout", 60.0),
                          system_prompt=cfg.get("system_prompt"),
                          extra_body=cfg.get("extra_body"),
                          concurrency=cfg.get("concurrency", 5))
    raise ValueError(f"unknown backend type: {kind}")
