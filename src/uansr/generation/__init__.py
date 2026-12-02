from .base import LLMBackend  # noqa: F401
from .simulator import (DEFAULT_PROFILES, SimulatedLLM, SimulatorConfig,  # noqa: F401
                        TaskProfile, make_simulator)


def build_backend(cfg: dict, seed: int) -> LLMBackend:
    """Factory from the ``backend`` section of an experiment config."""
    kind = cfg.get("type", "simulator")
    if kind == "simulator":
        return make_simulator(seed=seed, scenario=cfg.get("scenario", "pattern"),
                              temperature=cfg.get("temperature", 1.0),
                              top_k_vocab=cfg.get("top_k_vocab", 20),
                              profiles=cfg.get("profiles"),
                              surface_variation=cfg.get("surface_variation", True))
    if kind == "hf":
        from .hf_backend import HFBackend
        return HFBackend(model_name=cfg["model_name"], temperature=cfg.get("temperature", 0.7),
                         top_p=cfg.get("top_p", 1.0), max_new_tokens=cfg.get("max_new_tokens", 12),
                         top_k_vocab=cfg.get("top_k_vocab", 20), seed=seed,
                         device=cfg.get("device"))
    raise ValueError(f"unknown backend type: {kind}")
