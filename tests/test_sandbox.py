from datamate.qa.sandbox import run_code


def test_ok_and_blocked_import():
    assert run_code("ANSWER = 1 + 1", {}, timeout=10) == ("ok", 2)
    st, msg = run_code("import os\nANSWER = 1", {}, timeout=10)
    assert st == "err" and "không được phép" in msg
    st, _ = run_code("ANSWER = open('/etc/passwd').read()", {}, timeout=10)
    assert st == "err"


def test_timeout():
    st, _ = run_code("while True: pass", {}, timeout=1.5)
    assert st in ("timeout", "err")
