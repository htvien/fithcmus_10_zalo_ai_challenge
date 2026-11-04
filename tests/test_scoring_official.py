import pytest
from datamate.scoring import is_correct, penalized_accuracy, score_one
from datamate.text import norm_answer


def test_string_scoring_cases():
    # 1. Exact match with accents
    ref = {"type": "string", "answer": "Xi măng Hà Tiên PCB40 bao 50kg", "alias": []}
    assert is_correct({"type": "string", "answer": "Xi măng Hà Tiên PCB40 bao 50kg"}, ref)
    # 2. Case insensitive
    assert is_correct({"type": "string", "answer": "xi măng hà tiên pcb40 bao 50kg"}, ref)
    # 3. Punctuation stripped
    assert is_correct({"type": "string", "answer": "Xi măng Hà Tiên PCB40 (bao 50kg)!"}, ref)
    # 4. Extra whitespace
    assert is_correct({"type": "string", "answer": "   Xi   măng   Hà Tiên  PCB40 bao 50kg  "}, ref)
    # 5. Wrong accents must fail
    assert not is_correct({"type": "string", "answer": "Xi mang Ha Tien PCB40 bao 50kg"}, ref)
    # 6. Alias code match
    ref_with_alias = {"type": "string", "answer": "Xi măng Hà Tiên PCB40 bao 50kg", "alias": ["SP0001", "XM_HT"]}
    assert is_correct({"type": "string", "answer": "SP0001"}, ref_with_alias)
    assert is_correct({"type": "string", "answer": "sp0001"}, ref_with_alias)
    assert is_correct({"type": "string", "answer": "XM_HT"}, ref_with_alias)
    # 7. Nested alias list
    ref_nested = {"type": "string", "answer": "Trà sữa", "alias": [["SP0010"], ["Trà sữa truyền thống"]]}
    assert is_correct({"type": "string", "answer": "SP0010"}, ref_nested)
    assert is_correct({"type": "string", "answer": "Trà sữa truyền thống"}, ref_nested)
    # 8. Mismatched string
    assert not is_correct({"type": "string", "answer": "Xi măng Nghi Sơn"}, ref)


def test_number_scoring_cases():
    ref = {"type": "number", "answer": 200556}
    # 9. Exact int match
    assert is_correct({"type": "number", "answer": 200556}, ref)
    # 10. Float close to int
    assert is_correct({"type": "number", "answer": 200556.0}, ref)
    # 11. Wrong number
    assert not is_correct({"type": "number", "answer": 200555}, ref)
    # 12. Zero match
    assert is_correct({"type": "number", "answer": 0}, {"type": "number", "answer": 0})
    # 13. Boolean cannot match number
    assert not is_correct({"type": "number", "answer": True}, {"type": "number", "answer": 1})
    assert not is_correct({"type": "number", "answer": 1}, {"type": "number", "answer": True})


def test_percent_scoring_cases():
    ref = {"type": "percent", "answer": 15.65}
    # 14. Exact percent
    assert is_correct({"type": "percent", "answer": 15.65}, ref)
    # 15. Floating point rounding 2 decimals
    assert is_correct({"type": "percent", "answer": 15.651}, ref)
    # 16. Negative percent
    ref_neg = {"type": "percent", "answer": -12.45}
    assert is_correct({"type": "percent", "answer": -12.45}, ref_neg)
    assert not is_correct({"type": "percent", "answer": 12.45}, ref_neg)
    # 17. Zero percent / -0.0
    ref_zero = {"type": "percent", "answer": 0.0}
    assert is_correct({"type": "percent", "answer": 0.0}, ref_zero)
    assert is_correct({"type": "percent", "answer": -0.0}, ref_zero)


def test_list_scoring_cases():
    ref = {
        "type": "list",
        "answer": ["Cà phê sữa (M)", "Trà đào cam sả (M)"],
        "alias": [["SP0003"], ["SP0017"]]
    }
    # 18. Exact list match
    assert is_correct({"type": "list", "answer": ["Cà phê sữa (M)", "Trà đào cam sả (M)"]}, ref)
    # 19. Match with alias in one or all elements
    assert is_correct({"type": "list", "answer": ["SP0003", "Trà đào cam sả (M)"]}, ref)
    assert is_correct({"type": "list", "answer": ["sp0003", "sp0017"]}, ref)
    # 20. List order matters (swapped order fails)
    assert not is_correct({"type": "list", "answer": ["Trà đào cam sả (M)", "Cà phê sữa (M)"]}, ref)
    # 21. Different length fails
    assert not is_correct({"type": "list", "answer": ["Cà phê sữa (M)"]}, ref)
    assert not is_correct({"type": "list", "answer": ["Cà phê sữa (M)", "Trà đào cam sả (M)", "Bạc xỉu"]}, ref)
    # 22. List of numbers
    ref_nums = {"type": "list", "answer": [10, 20, 30], "alias": []}
    assert is_correct({"type": "list", "answer": [10.0, 20.0, 30.0]}, ref_nums)
    assert not is_correct({"type": "list", "answer": [30, 20, 10]}, ref_nums)


def test_table_scoring_cases():
    ref = {
        "type": "table",
        "answer": {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [
                ["Đỗ Đức An", 404500],
                ["Dương Tâm Bích", 158600]
            ]
        },
        "alias": [["KH0124"], ["KH0233"]]
    }
    # 23. Exact table match
    assert is_correct({
        "type": "table",
        "answer": {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["Đỗ Đức An", 404500], ["Dương Tâm Bích", 158600]]
        }
    }, ref)
    # 24. Rows permuted (multiset match)
    assert is_correct({
        "type": "table",
        "answer": {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["Dương Tâm Bích", 158600], ["Đỗ Đức An", 404500]]
        }
    }, ref)
    # 25. Columns permuted
    assert is_correct({
        "type": "table",
        "answer": {
            "columns": ["so_tien_no", "khach_hang"],
            "rows": [[404500, "Đỗ Đức An"], [158600, "Dương Tâm Bích"]]
        }
    }, ref)
    # 26. Table with row alias (customer code KH0124)
    assert is_correct({
        "type": "table",
        "answer": {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["KH0124", 404500], ["KH0233", 158600]]
        }
    }, ref)
    # 27. Table wrong value
    assert not is_correct({
        "type": "table",
        "answer": {
            "columns": ["khach_hang", "so_tien_no"],
            "rows": [["Đỗ Đức An", 999999], ["Dương Tâm Bích", 158600]]
        }
    }, ref)


def test_unanswerable_date_boolean_cases():
    # 28. Unanswerable match
    ref_unans = {"type": "unanswerable", "reason": "Không có dữ liệu"}
    assert is_correct({"type": "unanswerable", "reason": "kỳ ngoài dữ liệu"}, ref_unans)
    # 29. Unanswerable mismatch
    assert not is_correct({"type": "number", "answer": 0}, ref_unans)
    assert not is_correct({"type": "unanswerable"}, {"type": "number", "answer": 100})
    # 30. Date match
    ref_date = {"type": "date", "answer": "2026-05-15"}
    assert is_correct({"type": "date", "answer": "2026-05-15"}, ref_date)
    assert not is_correct({"type": "date", "answer": "2026-05-16"}, ref_date)
    # 31. Boolean match
    ref_bool = {"type": "boolean", "answer": True}
    assert is_correct({"type": "boolean", "answer": True}, ref_bool)
    assert not is_correct({"type": "boolean", "answer": False}, ref_bool)
    # 32. Type mismatch
    assert not is_correct({"type": "string", "answer": "True"}, ref_bool)


def test_penalized_accuracy_rules():
    # 33. PA calculation: correct (+1), wrong (-1), abstain (0)
    refs = {
        "q1": {"type": "number", "answer": 10},
        "q2": {"type": "number", "answer": 20},
        "q3": {"type": "number", "answer": 30},
        "q4": {"type": "unanswerable"}
    }
    preds = {
        "q1": {"type": "number", "answer": 10},       # correct (+1)
        "q2": {"type": "number", "answer": 999},      # wrong (-1)
        "q3": {"type": "abstain"},                    # abstain (0)
        "q4": {"type": "number", "answer": 0}         # answering unanswerable is wrong (-1)
    }
    res = penalized_accuracy(preds, refs)
    assert res["correct"] == 1
    assert res["wrong"] == 2
    assert res["abstain"] == 1
    assert res["PA"] == (1 - 2) / 4 == -0.25

