"""Thẻ schema (text gọn) của một doanh nghiệp để đưa vào prompt LLM. Mục tiêu <= ~1500 token."""
from __future__ import annotations

import pandas as pd

from .canon import Canon


def schema_card(cn: Canon, max_notes: int = 12, max_conv: int = 14) -> str:
    out = [f"# Doanh nghiệp {cn.biz_id}"]
    if cn.data_start:
        out.append(f"Dữ liệu bán hàng: {cn.data_start} .. {cn.data_end} (README ghi đến hết {cn.readme.data_until}).")
    out.append("Năng lực dữ liệu: " + ", ".join(f"{k}={'có' if v else 'KHÔNG'}" for k, v in cn.caps.items()))
    if cn.readme.notes:
        out.append("Quy ước trong README:")
        out += [f"- {n[:220]}" for n in cn.readme.notes[:max_notes] if not n.lower().startswith("**quy đổi")]
    if cn.readme.conversions:
        out.append("Quy đổi đơn vị (mẫu): " + "; ".join(f"{a}: 1 {b}={c:g} {d}" for a, b, c, d in cn.readme.conversions[:max_conv]))
    if cn.lines is not None:
        L = cn.lines
        out.append(f"Bảng chuẩn `lines` ({len(L)} dòng, {L['order_id'].nunique()} đơn) cột: " + ", ".join(
            f"{c}:{str(L[c].dtype)[:7]}" for c in L.columns if not c.startswith("_")))
        out.append("Trạng thái đơn: " + str(L["status"].value_counts().to_dict()))
        if "payment_method" in L.columns:
            out.append("Hình thức thanh toán (raw): " + str(L["payment_method"].value_counts().head(8).to_dict()))
        out.append("Mẫu 3 dòng:\n" + L.head(3).drop(columns=[c for c in L.columns if c.startswith("_")]).to_string(max_colwidth=26))
    out.append("Các bảng thô (cho code-gen): " + "; ".join(f"`{n}`[{len(d)}x{d.shape[1]}]: {', '.join([c for c in d.columns if not c.startswith('__')][:10])}"
                                                    for n, d in list(cn.logical.items())[:14]))
    if cn.warnings:
        out.append("Cảnh báo ánh xạ: " + " | ".join(cn.warnings[:4]))
    return "\n".join(out)
