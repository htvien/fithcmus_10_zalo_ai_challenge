"""Đếm tham số model (ràng buộc cuộc thi: tổng <= 15B, MoE tính đủ). Đọc từ safetensors/config, KHÔNG cần nạp model."""
from __future__ import annotations

import json
from pathlib import Path

LIMIT = 15_000_000_000


def _count_one(path: Path) -> int:
    idx = path / "model.safetensors.index.json"
    total = 0
    try:
        from safetensors import safe_open
        files = sorted(path.glob("*.safetensors"))
        for f in files:
            with safe_open(str(f), "pt") as sf:
                for k in sf.keys():
                    n = 1
                    for d in sf.get_slice(k).get_shape():
                        n *= d
                    total += n
        if total:
            return total
    except Exception:
        pass
    if idx.exists():
        meta = json.loads(idx.read_text()).get("metadata", {})
        if "total_parameters" in meta:
            return int(meta["total_parameters"])
        if "total_size" in meta:
            return int(meta["total_size"]) // 2     # ước lượng bf16
    raise RuntimeError(f"không đếm được tham số của {path}")


def count_params(models: list[str]) -> dict:
    per = {m: _count_one(Path(m)) for m in models}
    tot = sum(per.values())
    return {"per_model": per, "total": tot, "limit": LIMIT, "ok": tot <= LIMIT,
            "note": "Với base+LoRA: cộng tham số base + adapter (đã merge thì chỉ tính model đã merge). Quantization không làm giảm số tham số."}
