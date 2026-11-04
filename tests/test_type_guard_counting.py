import pytest
from datamate.answer import Answer
from datamate.qa.codegen import Candidate
from datamate.qa.confidence import Calibrator, decide, expected_types
from datamate.qa.plausibility import apply_plausibility_gate


def test_expected_types_for_counting_questions():
    """K6: Các câu hỏi đếm số lượng BẮT BUỘC chỉ trả về {'number'} (trừ tỉ lệ)."""
    assert expected_types("T5/2025 co may mat hang kinh doanh co so luong ban duoi 10 ly?") == {"number"}
    assert expected_types("Tháng 3 có bao nhiêu đơn hàng thành công?") == {"number"}
    assert expected_types("Đếm số lượng khách hàng mua trên 2 lần") == {"number"}
    assert expected_types("Hôm qua có mấy đơn huỷ?") == {"number"}
    assert expected_types("Tổng số mặt hàng đã bán trong tuần?") == {"number"}

    # Ngoại lệ: hỏi phần trăm / tỉ lệ
    assert expected_types("Bao nhiêu phần trăm đơn hàng bị huỷ?") == {"percent"}
    # Ngoại lệ: hỏi danh sách / top-k
    assert expected_types("Liệt kê các mặt hàng có số lượng dưới 10") in ({"list", "table", "string"},)


def test_q_1341cdede99a_type_guard_blocks_string():
    """K6: Câu hỏi q_1341cdede99a đếm số mặt hàng -> Nếu có ứng viên trả về string (tên mặt hàng)
    thì Plausibility Gate chặn hoặc sửa thành number."""
    q = "T5/2025 co may mat hang nam trong it nhat 122 don khac nhau?"
    bad_cand = Candidate(source="code", answer=Answer.string("Cà phê sữa (M)"), weight=1.0)
    
    # Khi chỉ có ứng viên string sai type
    ans, act, reason, flags = apply_plausibility_gate(q, Answer.string("Cà phê sữa (M)"), [bad_cand])
    assert act == "block"
    assert flags["type_mismatch_blocked"] is True

    # Khi có thêm các ứng viên number (50)
    num_cands = [
        Candidate(source="code", answer=Answer.number(50), weight=1.0),
        Candidate(source="code", answer=Answer.number(50), weight=1.0),
    ]
    ans_rep, act_rep, reason_rep, flags_rep = apply_plausibility_gate(q, Answer.string("Cà phê sữa (M)"), [bad_cand] + num_cands)
    assert act_rep == "modified"
    assert ans_rep.type == "number"
    assert ans_rep.value == 50


def test_q_0cb6a1a6f1ef_placeholder_blocked():
    """K6: q_0cb6a1a6f1ef hỏi khách mua nhiều nhất -> không bao giờ trả về 'kl' hay khách lẻ."""
    q = "Th6/2025 ai là khách mua nhiềuđơn nhất quán z?"
    cand_kl = Candidate(source="code", answer=Answer.string("kl"), weight=1.0)
    ans, act, reason, flags = apply_plausibility_gate(q, Answer.string("kl"), [cand_kl])
    assert act == "block"
    assert ans.type == "abstain"

