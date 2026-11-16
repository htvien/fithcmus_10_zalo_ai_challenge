"""Code-generation sandbox: execution on a real canonical business, blocked constructs, result formatting."""
import datetime as dt
import glob
import os
import sys

import signal

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datamate import codegen as CG  # noqa: E402


@pytest.mark.parametrize("code", ["import os\nresult=1", "result = open('/etc/passwd').read()", "result = ().__class__",
                                  "result = eval('1')", "result = pd.read_csv('/data/x.csv')", "result = getattr(pd, 'x')"])
def test_forbidden(code):
    with pytest.raises(PermissionError):
        CG.run_code(code, None, dt.date(2026, 1, 1))


def test_format_result():
    assert CG.format_result(1234.5, "number", "money") == {"type": "number", "answer": 1235}
    assert CG.format_result(12.345, "percent", None) == {"type": "percent", "answer": 12.35}
    assert CG.format_result(dt.date(2025, 9, 1), "date", None) == {"type": "date", "answer": "2025-09-01"}
    assert CG.format_result(["a", 2.0], "list", "count") == {"type": "list", "answer": ["a", 2]}
    with pytest.raises(ValueError):
        CG.format_result(float("nan"), "number", None)
    with pytest.raises(ValueError):
        CG.format_result(True, "number", None)


def test_runs_on_canonical_business(tmp_path):
    from test_synthetic import ORD, TRUTH, write_business
    from datamate.canon import build_business
    d = str(tmp_path / "b")
    write_business(d, ORD)
    B = build_business(d, "syn")
    code = ("a, b = period(kind='month', y=2025, m=3)\n"
            "x = lines[(lines['_d'] >= pd.Timestamp(a)) & (lines['_d'] <= pd.Timestamp(b)) & lines['valid']]\n"
            "result = x['line_amount'].sum()")
    v = CG.run_code(code, B, dt.date(2025, 4, 14))
    assert CG.format_result(v, "number", "money")["answer"] == TRUTH["revenue"]
    n_before = len(B.lines)
    CG.run_code("lines.drop(lines.index, inplace=True)\nresult = 0", B, dt.date(2025, 4, 14))
    assert len(B.lines) == n_before  # generated code works on copies


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="SIGALRM requires Unix/Linux")
def test_timeout():
    with pytest.raises(CG.Timeout):
        CG.run_code("x = 0\nwhile True:\n    x += 1", None, dt.date(2026, 1, 1), timeout_s=1)
