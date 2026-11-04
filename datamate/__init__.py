"""DataMate — Vietnamese tabular QA agent (Zalo AI Challenge 2026)."""
__version__ = "0.1.0"

import sys

# 1. Tránh xung đột CUDA giữa torch và torchaudio trên Kaggle/Colab
try:
    import torchaudio  # noqa
except Exception:
    sys.modules["torchaudio"] = None

# 2. Vô hiệu hóa audit hook của filelock gây RuntimeError khi fork() trên Python 3.12/3.13
_orig_addaudithook = getattr(sys, "addaudithook", None)
if _orig_addaudithook:
    def _safe_addaudithook(hook):
        name = getattr(hook, "__name__", "")
        mod = getattr(hook, "__module__", "")
        if "fork" in name or "filelock" in mod:
            return
        return _orig_addaudithook(hook)
    try:
        sys.addaudithook = _safe_addaudithook
    except Exception:
        pass

try:
    import filelock._api as _fl_api
    if hasattr(_fl_api, "_audit_fork_safety"):
        _fl_api._audit_fork_safety.__code__ = (lambda *a, **kw: None).__code__
except Exception:
    pass


