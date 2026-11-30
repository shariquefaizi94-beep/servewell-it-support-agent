"""Central configuration.

Every tunable that affects agent behaviour lives here so it can be versioned,
diffed and logged with each run (observability: "which config produced this
decision?").  Values can be overridden with environment variables prefixed
``SWA_`` (e.g. ``SWA_ESCALATION_THRESHOLD=0.45``).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    raw = os.environ.get(f"SWA_{name}")
    if raw is None:
        return default
    return type(default)(raw) if not isinstance(default, bool) else raw.lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class Settings:
    # ---- paths -----------------------------------------------------------
    dataset_dir: Path = Path(os.environ.get("SWA_DATASET_DIR", ROOT / "dataset"))
    artifacts_dir: Path = Path(os.environ.get("SWA_ARTIFACTS_DIR", ROOT / "artifacts"))
    runs_dir: Path = Path(os.environ.get("SWA_RUNS_DIR", ROOT / "runs"))

    # ---- retrieval -------------------------------------------------------
    chunk_max_words: int = _env("CHUNK_MAX_WORDS", 220)
    chunk_overlap_words: int = _env("CHUNK_OVERLAP_WORDS", 40)
    # "auto" = sentence-transformers if installed, else TF-IDF+SVD (LSA)
    embedding_backend: str = _env("EMBEDDING_BACKEND", "auto")
    st_model_name: str = _env("ST_MODEL", "BAAI/bge-small-en-v1.5")
    lsa_dims: int = _env("LSA_DIMS", 192)
    rrf_k: int = _env("RRF_K", 60)
    first_stage_k: int = _env("FIRST_STAGE_K", 40)
    category_prior_weight: float = _env("CATEGORY_PRIOR_WEIGHT", 0.25)
    # weight of the "which runbook resolved past tickets of this subcategory" prior
    history_prior_weight: float = _env("HISTORY_PRIOR_WEIGHT", 0.45)
    # A runbook whose normalised score is below this is "not confidently relevant"
    retrieval_min_confidence: float = _env("RETRIEVAL_MIN_CONFIDENCE", 0.30)

    # ---- routing ---------------------------------------------------------
    escalation_threshold: float = _env("ESCALATION_THRESHOLD", 0.25)  # chosen on out-of-fold sweep: missing an L2 case costs more than an extra escalation
    # +/- band around the threshold where a human triager should confirm
    uncertainty_band: float = _env("UNCERTAINTY_BAND", 0.10)
    vague_min_words: int = _env("VAGUE_MIN_WORDS", 45)

    # ---- generation ------------------------------------------------------
    # "none" = deterministic extractive composer (fully grounded, no API key)
    # "anthropic" / "openai" = LLM composes guidance; output is validated and
    # falls back to extractive if it fails the grounding check.
    llm_provider: str = _env("LLM_PROVIDER", "none")
    llm_model: str = _env("LLM_MODEL", "claude-sonnet-4-5")
    llm_temperature: float = _env("LLM_TEMPERATURE", 0.0)
    grounding_min_overlap: float = _env("GROUNDING_MIN_OVERLAP", 0.5)
    max_guidance_steps: int = _env("MAX_GUIDANCE_STEPS", 10)

    # versions recorded in every audit trace
    prompt_version: str = "guidance-v3"
    policy_version: str = "action-policy-v2"

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in d.items()}


SETTINGS = Settings()
