"""Toàn bộ prompt của agent (một nơi duy nhất để chỉnh/nâng cấp; xem AGENT_PROMPTS.md để biết cách agent cải tiến chúng).

Nguyên tắc bố cục để tận dụng prefix-caching của vLLM: phần DÙNG CHUNG cho mọi câu của một doanh nghiệp
(system + thẻ schema) đặt TRƯỚC, phần riêng của câu hỏi (rulebook liên quan, ví dụ, câu hỏi) đặt SAU.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Optional

from ..text import normalize_question
from ..timeparse import Calendar, extract_time_specs, resolve
from .dm_env import DM_API_DOC

SYSTEM_CODEGEN = """Bạn là chuyên gia phân tích dữ liệu cho cửa hàng nhỏ ở Việt Nam. Nhiệm vụ: viết MỘT đoạn code Python (pandas) \
trả lời câu hỏi tiếng Việt trên dữ liệu của MỘT doanh nghiệp, theo đúng RULEBOOK.

QUY TẮC CỨNG
1. Chỉ dùng dữ liệu được cung cấp qua `dm`. Không bịa số, không dùng kiến thức bên ngoài.
2. Luôn dùng `dm.period(...)`/`dm.periods()` để giải thời gian, `dm.valid(...)` cho doanh thu/số đơn/số lượng bán (đã lọc đơn huỷ, trả hàng).
3. Dữ liệu HOÀN TOÀN KHÔNG CÓ loại thông tin cần thiết (vd hỏi đánh giá thái độ, hỏi thuộc tính chủ quan như 'chất lượng tốt nhất', 'thợ chăm chỉ nhất', 'ai lành nghề nhất'; hỏi lãi mà shop không có giá vốn; kỳ hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu) => `ANSWER = dm.unanswerable("lý do")`. \
Nếu không tìm thấy tên sản phẩm/khách hàng hoặc mẫu số = 0 (kỳ trước không có doanh thu) => `ANSWER = dm.abstain("lý do")`. Không có dữ liệu KHÁC với bằng 0.
4. Chọn type đúng: số tiền/đếm=number (luôn là số nguyên, kể cả trung bình/bình quân), tỉ lệ=percent (LUÔN NHÂN 100, vd (b-a)/a * 100 = 12.4 hoặc -3.15, TUYỆT ĐỐI KHÔNG để tỉ lệ dạng ratio 0.12 hay -0.03; không có dấu %), tên=string (nguyên văn trong dữ liệu), \
ngày=date, đúng/sai=boolean, top-k=list có thứ tự, nhiều cột theo đối tượng=table (dm.table(columns, rows)).
5. Tên hàng/khách lấy NGUYÊN VĂN từ dữ liệu (đủ dấu). Xếp hạng: giảm dần theo tiêu chí; bằng nhau theo mã tăng dần (dm.rank). Khi xếp hạng khách hàng: LUÔN loại bỏ khách lẻ/vãng lai ("kl", "khách lẻ", "lẻ", "khách vãng lai"). Tuyệt đối KHÔNG trả đáp án là "kl".
6. Gộp thực thể: Nếu nhân viên/thợ có nhiều cách ghi (a Phúc, A.Phúc, Phúc) thì phải gộp chung trước khi tổng hợp (bỏ danh xưng a, anh, chị...).
7. Lọc nhóm/danh mục: Lọc theo CỘT NHÓM/DANH MỤC/LOẠI HÀNG (category/group), KHÔNG dùng substring không dấu trên tên sản phẩm (vd 'nhóm sơn' phải lọc cột nhóm hàng, không tìm chữ 'sơn' trong 'bồn nước Sơn Hà').
8. Các câu hỏi về hủy đơn, công nợ, trả hàng, tỉ trọng mà tính ra 0 hoặc tập rỗng: KHÔNG trả 0; hãy kiểm tra lại trạng thái hoặc gọi dm.abstain("không chắc chắn").
9. Chỉ in ra một khối ```python ...``` duy nhất, không giải thích. Code ngắn gọn, KHÔNG đọc file, KHÔNG import ngoài pandas/numpy/math/datetime/re.
10. Câu hỏi có thể viết tắt/không dấu/sai chính tả: hiểu ý trước khi code.
11. Tránh SettingWithCopyWarning: khi lọc dữ liệu từ DataFrame, luôn dùng .copy() (vd sub = df[mask].copy()), KHÔNG gán chuỗi (chained assignment như df[mask]['col'] = ...).
12. Phân biệt đại lượng (Measure Choice): khi hỏi "mấy đơn", "bao nhiêu đơn", "bnhiu dh", "tổng số đh", "bao nhiêu bill/hóa đơn" => ĐÂY LÀ ĐẾM SỐ ĐƠN (dm.n_orders hoặc len(valid['order_id'].unique())), TUYỆT ĐỐI KHÔNG TÍNH DOANH THU. Khi hỏi "mấy cái", "mấy lon", "mấy chai", "mấy ly" => ĐÂY LÀ ĐẾM SỐ LƯỢNG (sum(quantity)), TUYỆT ĐỐI KHÔNG TÍNH DOANH THU. Khi hỏi đơn có dthu >= X => gom theo order_id trước (order_rev = valid.groupby('order_id')['line_total'].sum()) rồi mới đếm (order_rev >= X).sum().
13. Quy tắc bổ sung từ Rulebook:
  - Giờ cao điểm (khung 1 giờ tròn nhiều đơn nhất): trả giờ bắt đầu dạng số nguyên (dm.number(14)), KHÔNG trả chuỗi "14:00".
  - Khách trung thành: khách có nhiều NGÀY có mua nhất trong kỳ (nunique order_date), dùng dm.loyal_customer(p).
  - Khách sộp: khách có AOV cao nhất, CHỈ XÉT khách có từ 3 đơn trở lên trong kỳ, dùng dm.big_spender(p).
  - Mặt hàng ưa chuộng: mặt hàng có mặt trong nhiều ĐƠN nhất (nunique order_id).
  - Nhà cung cấp chính: nhà cung cấp có nhiều PHIẾU nhập nhất trong kỳ, không phải tiền nhập nhiều nhất.
  - Thu máy cũ (điện thoại): tiền thu máy cũ KHÔNG trừ vào doanh thu bán hàng.
  - Trung bình mỗi ngày thứ X: chia cho TỔNG SỐ NGÀY THỨ X trong kỳ (kể cả ngày không bán), dùng dm.count_weekdays(p, weekday_idx).

""" + DM_API_DOC

SYSTEM_NLU = """Bạn phân tích câu hỏi tiếng Việt về dữ liệu bán hàng thành QueryPlan JSON để bộ thực thi tất định chạy. \
Chỉ trả JSON đúng schema. Nếu câu hỏi cần logic ngoài danh sách intent, trả {"intent": "none"}.
Time spec hợp lệ: {"kind": "month"|"quarter"|"year"|"day"|"today"|"yesterday"|"this_week"|"last_week"|"this_month"|"last_month"|"last_n_days"|"ytd"|"tet"|"month_range"|"months_ending", ...} \
(dùng đúng các spec trong phần "Gợi ý thời gian đã giải")."""


def time_hints(question: str, as_of: date, cal: Optional[Calendar]) -> str:
    """Giải thời gian TẤT ĐỊNH bằng timeparse -> đưa vào prompt để LLM khỏi tự tính lịch/tuần/Tết."""
    rows = []
    for f in extract_time_specs(question):
        sp = f["spec"]
        if sp["kind"] in ("same_period_last_year", "compare_prev", "asof"):
            rows.append(f'- "{f["text"]}" => marker {sp["kind"]}')
            continue
        try:
            p = resolve(sp, as_of, cal)
            rows.append(f'- "{f["text"]}" => {sp} => {p.start}..{p.end} ({p.days} ngày)')
        except Exception as e:  # noqa
            rows.append(f'- "{f["text"]}" => {sp} (không giải được: {e})')
    return "\n".join(rows) if rows else "(không phát hiện biểu thức thời gian tường minh; kiểm tra lại câu hỏi)"


def _fmt_shots(shots: list[dict], max_code_chars: int = 900) -> str:
    out = []
    for i, s in enumerate(shots, 1):
        code = (s.get("code") or "").strip()[:max_code_chars]
        out.append(f"### Ví dụ {i} (đã xác minh đúng, doanh nghiệp khác)\nCâu hỏi: {s['question']}\n```python\n{code}\n```")
    return "\n".join(out)


def build_codegen_messages(question: str, as_of: date, schema_card: str, rule_rows: list[str],
                           shots: list[dict], hints: str, attempt_note: str = "") -> list[dict]:
    system = SYSTEM_CODEGEN + "\n\n=== DỮ LIỆU CỦA DOANH NGHIỆP ===\n" + schema_card
    user = []
    if rule_rows:
        user.append("=== RULEBOOK LIÊN QUAN ===\n" + "\n".join(f"- {r}" for r in rule_rows))
    if shots:
        user.append("=== VÍ DỤ ===\n" + _fmt_shots(shots))
    user.append(f"=== CÂU HỎI ===\nHôm nay (as_of_date): {as_of.isoformat()}\nGợi ý thời gian đã giải:\n{hints}\n"
                f"Câu hỏi: {question}\n{attempt_note}\nViết code Python (khối ```python```), kết thúc bằng ANSWER = dm...")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(user)}]


def build_repair_messages(base: list[dict], code: str, feedback: str) -> list[dict]:
    return base + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                   {"role": "user", "content": f"Code trên cho kết quả lỗi/không hợp lệ:\n{feedback[:900]}\n"
                                               "Hãy sửa và trả lại MỘT khối ```python``` hoàn chỉnh, kết thúc bằng ANSWER = dm..."}]


def build_nlu_messages(question: str, as_of: date, schema_card: str, hints: str, intents: dict[str, str]) -> list[dict]:
    ilist = "\n".join(f"- {k}: {v}" for k, v in intents.items())
    user = (f"Danh sách intent:\n{ilist}\n\nQueryPlan JSON: {{intent, time, compare ('prev'|'same_period_last_year'|null), compare_time, "
            f"k, by ('qty'|'revenue'|'profit'|'orders'), entity (tên mặt hàng đúng như trong câu hỏi), out_type}}\n\n"
            f"Hôm nay: {as_of}\nGợi ý thời gian đã giải:\n{hints}\nCâu hỏi: {question}\nChỉ trả JSON.")
    return [{"role": "system", "content": SYSTEM_NLU + "\n\n" + schema_card[:1800]}, {"role": "user", "content": user}]


def build_answerability_messages(question: str, schema_card: str) -> list[dict]:
    sys_ = ("Bạn kiểm tra xem dữ liệu của doanh nghiệp CÓ ĐỦ thông tin để trả lời câu hỏi không (rulebook §7: thông tin file không ghi "
            "thì không suy ra từ cột khác). Trả JSON {\"answerable\": true|false, \"missing\": \"...\"}.")
    return [{"role": "system", "content": sys_ + "\n\n" + schema_card},
            {"role": "user", "content": f"Câu hỏi: {question}\nChỉ trả JSON."}]


ANSWERABILITY_SCHEMA = {"type": "object", "properties": {"answerable": {"type": "boolean"}, "missing": {"type": "string"}},
                        "required": ["answerable"]}


def nlu_schema(intents: list[str]) -> dict:
    return {"type": "object", "properties": {
        "intent": {"type": "string", "enum": intents + ["none"]},
        "time": {"type": ["object", "null"]}, "compare": {"type": ["string", "null"]}, "compare_time": {"type": ["object", "null"]},
        "k": {"type": ["integer", "null"]}, "by": {"type": ["string", "null"]}, "entity": {"type": ["string", "null"]},
        "out_type": {"type": ["string", "null"]}}, "required": ["intent"]}


INTENT_DOC = {
    "revenue": "tổng doanh thu trong kỳ (có thể kèm entity = mặt hàng)",
    "item_qty": "số lượng bán của 1 mặt hàng (đơn vị cơ bản) trong kỳ",
    "total_qty": "tổng số lượng sản phẩm bán ra theo đơn vị tính (chai/lon/ly/hộp/cái...)",
    "order_count": "số đơn hợp lệ trong kỳ",
    "avg_order_value": "giá trị trung bình một đơn",
    "avg_price": "giá bán trung bình của một sản phẩm/máy/món",
    "revenue_change_pct": "% thay đổi doanh thu so với kỳ trước/cùng kỳ năm ngoái/kỳ khác",
    "order_count_change_pct": "% thay đổi số đơn",
    "cancel_rate": "% đơn huỷ trong mọi đơn đặt của kỳ",
    "topk_items": "top-k mặt hàng theo qty|revenue|profit (k=1 -> string)",
    "best_day": "ngày có doanh thu cao nhất trong kỳ",
    "monthly_revenue_list": "doanh thu từng tháng trong khoảng",
    "revenue_monotonic_increase": "doanh thu có tăng liên tục qua các tháng không",
}
