"""Chạy code do LLM sinh ra trong tiến trình con (fork) có giới hạn thời gian/bộ nhớ và allowlist import.

Container Docker đã cô lập mạng + dữ liệu mount read-only (luật cuộc thi), nên đây là lớp bảo vệ thứ hai chống
vòng lặp vô hạn / ăn RAM / import nguy hiểm — KHÔNG phải sandbox bảo mật tuyệt đối.
Code sinh ra dùng biến `dm` (xem `qa/codegen.py: DM_API_DOC`) và PHẢI gán `ANSWER = {...}`.
"""
from __future__ import annotations

import builtins
import multiprocessing as mp
try:
    import resource
except ImportError:
    resource = None
import traceback
from typing import Any, Optional

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "datetime", "re", "collections", "itertools", "statistics", "unicodedata",
                   "json", "functools", "decimal", "fractions", "calendar", "operator", "typing", "warnings"}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import '{name}' không được phép")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _child(code: str, env: dict, conn, mem_gb: float, cpu_s: int):
    warn_msgs: list[str] = []
    try:
        import warnings
        try:
            import pandas as pd
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pd.options.mode.copy_on_write = True
        except Exception:
            pass

        if resource is not None:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (int(mem_gb * 2**30),) * 2)
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
            except Exception:
                pass

        # Mỗi lần exec nhận bản .copy() của các bảng dm để đảm bảo cô lập tuyệt đối (Yêu cầu 1)
        dm = env.get("dm")
        if dm is not None:
            if getattr(dm, "lines", None) is not None:
                dm.lines = dm.lines.copy()
            if getattr(dm, "orders", None) is not None:
                dm.orders = dm.orders.copy()
            if getattr(dm, "tables", None):
                dm.tables = {k: v.copy() for k, v in dm.tables.items()}

        b = dict(vars(builtins))
        b["__import__"] = _safe_import
        for bad in ("open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit"):
            b.pop(bad, None)
        g = {"__builtins__": b, **env}

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            exec(compile(code, "<llm-code>", "exec"), g)
            ans = g.get("ANSWER")
            for w in captured:
                cat = w.category.__name__ if hasattr(w, "category") else "Warning"
                warn_msgs.append(f"{cat}: {w.message}")

        conn.send(("ok", ans, warn_msgs))
    except BaseException as e:  # noqa
        conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}", warn_msgs))
    finally:
        conn.close()


def _run_in_thread(code: str, env: dict, timeout: float, mem_gb: float) -> tuple[str, Any, list[str]]:
    import threading
    class _Conn:
        def __init__(self):
            self.res = ("err", "no result", [])
        def send(self, val):
            self.res = val
        def close(self):
            pass
    conn = _Conn()
    t = threading.Thread(target=_child, args=(code, env, conn, mem_gb, int(timeout) + 5), daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        return ("timeout", None, [])
    return conn.res


def run_code(code: str, env: dict, timeout: float = 60.0, mem_gb: float = 24.0, return_warnings: bool = False):
    """Trả ("ok", ANSWER) hoặc ("ok", ANSWER, warnings) nếu return_warnings=True. `env` được kế thừa qua fork."""
    import os
    if os.name == "nt":
        res = _run_in_thread(code, env, timeout, mem_gb)
    else:
        try:
            ctx = mp.get_context("fork")
            parent, child = ctx.Pipe(duplex=False)
            pr = ctx.Process(target=_child, args=(code, env, child, mem_gb, int(timeout) + 5), daemon=True)
            pr.start()
        except Exception:
            # Fallback an toàn khi os.fork bị chặn (vd Python 3.13 + filelock hook hoặc đa luồng)
            res = _run_in_thread(code, env, timeout, mem_gb)
        else:
            child.close()
            if parent.poll(timeout):
                try:
                    res = parent.recv()
                except EOFError:
                    res = ("err", "child died (OOM?)", [])
            else:
                res = ("timeout", None, [])
            if pr.is_alive():
                pr.kill()
            pr.join(1)

    st = res[0]
    val = res[1] if len(res) > 1 else None
    warns = res[2] if len(res) > 2 else []
    return (st, val, warns) if return_warnings else (st, val)
