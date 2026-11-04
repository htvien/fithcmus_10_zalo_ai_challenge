"""Cấu hình pipeline (YAML + mặc định). Mọi đường dẫn tương đối tính từ thư mục gốc repo."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PipelineConfig:
    # --- các tầng
    use_rules: bool = True
    use_plan: bool = True          # NLU bằng LLM -> QueryPlan -> executor tất định
    use_codegen: bool = True
    # --- code-gen
    n_samples: int = 4
    temperature: float = 0.6
    max_tokens: int = 700
    max_repair: int = 1
    workers: int = 4
    exec_timeout: float = 45.0
    exec_mem_gb: float = 24.0
    n_shots: int = 4
    n_rules: int = 10
    # --- bỏ phiếu / abstain
    weight_rule: float = 3.5   # Nâng trọng số luật tất định (chính xác ~97.3%) để không bị 1-2 mẫu code ồn ào outvote
    weight_plan: float = 2.5   # Plan LLM có cấu trúc
    threshold: Optional[float] = None       # None = lấy từ calibration.json (mặc định 0.58)
    unans_threshold: Optional[float] = None
    # --- tài nguyên
    calibration: str = "artifacts/calibration.json"
    fewshot: str = "artifacts/fewshot.jsonl"
    fewshot_exclude_biz: list = field(default_factory=list)
    time_budget_s: float = 5.5 * 3600       # luật: toàn bộ <= 6h kể cả nạp model
    chunk: int = 150
    seed: int = 0
    llm: dict = field(default_factory=lambda: {"backend": "none"})

    @classmethod
    def load(cls, path: Optional[str | Path] = None, **over) -> "PipelineConfig":
        d: dict = {}
        if path:
            import yaml
            d = yaml.safe_load(Path(path).read_text(encoding="utf8")) or {}
        d.update({k: v for k, v in over.items() if v is not None})
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else ROOT / q
