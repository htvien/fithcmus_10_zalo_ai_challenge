from datamate.answer import Answer, validate_row
from datamate.scoring import is_correct, penalized_accuracy
from datamate.text import norm_answer


def test_rows_format():
    assert Answer.number(1234.5).to_row("a")["answer"] == 1235
    assert Answer.percent(-12.4549).value == -12.45
    assert Answer.percent(-0.0315).value == -3.15      # auto-scale ratio sang % (tránh lỗi chia 100)
    assert Answer.percent(0.07).value == 7.0
    assert Answer.percent(12.4).value == 12.4
    assert Answer.percent(0.0).value == 0.0
    assert Answer.abstain().to_row("a") == {"id": "a", "type": "abstain"}
    assert validate_row({"id": "a", "type": "number", "answer": "12"})        # chuỗi là sai format
    assert not validate_row(Answer.table(["a", "b"], [["x", 1]]).to_row("a"))
    assert validate_row({"id": "a", "type": "unanswerable", "reason": 5})


def test_norm_keeps_diacritics():
    assert norm_answer("Sting dâu 330ml!") == "sting dâu 330ml"
    assert norm_answer("Sting dầu 330ml") != norm_answer("Sting dâu 330ml")


def test_scoring_rules():
    ref = {"id": "1", "type": "string", "answer": "Sting dâu 330ml", "alias": ["SP0042"]}
    assert is_correct({"type": "string", "answer": "sp0042"}, ref)
    assert not is_correct({"type": "number", "answer": 1}, ref)
    lst = {"type": "list", "answer": ["a", "b"], "alias": []}
    assert not is_correct({"type": "list", "answer": ["b", "a"]}, lst)          # thứ tự quan trọng
    r = penalized_accuracy({"1": {"type": "unanswerable"}, "2": {"type": "abstain"}, "3": {"type": "number", "answer": 5}},
                           {"1": {"type": "number", "answer": 1}, "2": {"type": "number", "answer": 1}, "3": {"type": "number", "answer": 5}})
    assert r["PA"] == (-1 + 0 + 1) / 3
