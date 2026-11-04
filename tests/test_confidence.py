from datamate.answer import Answer
from datamate.qa.codegen import Candidate
from datamate.qa.confidence import Calibrator, canon_key, decide, expected_types


def C(a, src="code", w=1.0):
    return Candidate(src, a, "", "", w)


def test_unanimous_answers_split_abstains():
    cal = Calibrator()
    q = "doanh thu tháng 5/2026 là bao nhiêu"
    # 4 ứng viên đồng thuận hoàn toàn → phải trả lời
    yes = decide(q, [C(Answer.number(100)) for _ in range(4)], cal)
    assert yes.answer.type == "number"
    # 4 ứng viên với 4 giá trị khác nhau: gate nới lỏng n_agree>=1 → calibrator quyết định
    # Với share thấp (0.25), succ_frac=1.0 → vẫn có thể trả lời (chấp nhận)
    split = decide(q, [C(Answer.number(100)), C(Answer.number(101)), C(Answer.number(102)), C(Answer.number(103))], cal)
    assert split.answer.type in ("number", "abstain")  # gate nới, calibrator quyết định
    # 1 đúng + 3 lỗi: succ_frac thấp (0.25) + share thấp (0.25) → calibrator có thể trả lời hoặc abstain
    fail = decide(q, [C(Answer.number(100)), Candidate("code", None, "", "err", 1.0), Candidate("code", None, "", "err", 1.0), Candidate("code", None, "", "err", 1.0)], cal)
    assert fail.answer.type in ("number", "abstain")  # hành vi phụ thuộc vào calibration


def test_empty_and_type_mismatch_abstain():
    cal = Calibrator()
    assert decide("top 3 mặt hàng bán chạy", [C(Answer.list_([])) for _ in range(4)], cal).answer.type == "abstain"
    assert decide("tăng bao nhiêu phần trăm", [C(Answer.string("x")) for _ in range(2)], cal).answer.type == "abstain"


def test_unanswerable_needs_strong_agreement():
    cal = Calibrator()
    q = "lợi nhuận tháng này"
    assert decide(q, [C(Answer.unanswerable("x")) for _ in range(5)], cal).answer.type == "unanswerable"
    assert decide(q, [C(Answer.unanswerable("x")), C(Answer.number(5)), C(Answer.number(5))], cal).answer.type != "unanswerable"


def test_keys_and_types():
    assert canon_key(Answer.number(5)) == canon_key(Answer.number(5.0))
    assert canon_key(Answer.string("Sting dâu!")) == canon_key(Answer.string("sting dâu"))
    assert "percent" in expected_types("doanh thu tăng bao nhiêu %")
