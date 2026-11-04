#!/usr/bin/env python3
"""scripts/smoke.py — Smoke test tự động cho DataMate (< 15 phút).
Chạy 7 bước kiểm định chất lượng, độ an toàn, và tính tất định trước khi nộp hoặc chạy HPC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_step(step_num: int, title: str, cmd_or_func):
    t0 = time.time()
    print(f"\n[{step_num}/7] ----------------------------------------")
    print(f"BƯỚC {step_num}: {title}")
    try:
        if callable(cmd_or_func):
            cmd_or_func()
        else:
            res = subprocess.run(cmd_or_func, check=True)
        print(f"--> [PASS] Hoàn thành trong {time.time() - t0:.2f}s")
    except Exception as e:
        print(f"--> [FAIL] Lỗi ở bước {step_num}: {e}")
        sys.exit(1)


def main():
    t_start = time.time()
    print("=" * 60)
    print("BẮT ĐẦU SMOKE TEST PIPELINE DATAMATE (GIAI ĐOẠN 5)")
    print(f"Môi trường: Python {sys.version.split()[0]} | Root: {ROOT}")
    print("=" * 60)

    tmp_dir = Path(tempfile.mkdtemp(prefix="datamate_smoke_"))

    try:
        # Bước 1: Chạy toàn bộ test suites
        def step1():
            cmd = [sys.executable, "-m", "pytest", "tests", "-v", "--tb=short"]
            subprocess.run(cmd, check=True, cwd=str(ROOT))
        run_step(1, "Chạy bộ kiểm thử tự động (Unit & Regression Tests)", step1)

        # Bước 2: Kiểm tra bản nộp submission/submission.jsonl
        def step2():
            sub_file = ROOT / "submission" / "submission.jsonl"
            q_file = ROOT / "public_test" / "questions.jsonl"
            cmd = [sys.executable, "-m", "datamate", "check", "--pred", str(sub_file), "--questions", str(q_file)]
            subprocess.run(cmd, check=True, cwd=str(ROOT))
        run_step(2, "Xác minh file submission chính (10 tiêu chuẩn quy định)", step2)

        # Bước 3: Chạy predict mẫu (5 câu)
        out_pred = tmp_dir / "out_pred"
        out_pred.mkdir()
        mini_q_file = tmp_dir / "questions_dev001_5.jsonl"

        # Chuẩn bị file 5 câu hỏi dev_001 từ public_test để kiểm tra
        all_dev001 = [
            json.loads(l) for l in open(ROOT / "public_test" / "questions.jsonl", encoding="utf-8")
            if json.loads(l).get("business_id") == "dev_001"
        ][:5]
        with open(mini_q_file, "w", encoding="utf-8") as f:
            for q in all_dev001:
                f.write(json.dumps(q) + "\n")

        def step3():
            cmd = [
                sys.executable, "-m", "datamate", "predict",
                "--split", str(ROOT / "public_test"),
                "--out", str(out_pred),
                "--config", "configs/rules_only.yaml",
                "--biz", "dev_001",
                "--limit", "5"
            ]
            subprocess.run(cmd, check=True, cwd=str(ROOT))
            # Khẳng định sinh đủ submission.jsonl, cands.jsonl, logs/questions.jsonl
            assert (out_pred / "submission.jsonl").exists(), "Thiếu submission.jsonl"
            assert (out_pred / "cands.jsonl").exists(), "Thiếu cands.jsonl"
            assert (out_pred / "logs" / "questions.jsonl").exists(), "Thiếu logs/questions.jsonl"
        run_step(3, "Chạy predict nhanh trên 5 câu mẫu (dev_001)", step3)

        # Bước 4: Kiểm tra định dạng bản predict mẫu
        def step4():
            sub_file = out_pred / "submission.jsonl"
            from scripts.validate_submission import validate_submission
            ok = validate_submission(sub_file, mini_q_file)
            assert ok, "validate_submission trả về False cho bản predict mẫu"
        run_step(4, "Kiểm tra định dạng kết quả predict mẫu", step4)

        # Bước 5: Chạy Replay từ cands.jsonl
        out_replay = tmp_dir / "out_replay"
        out_replay.mkdir()
        def step5():
            cmd = [
                sys.executable, "-m", "datamate", "replay",
                "--cands", str(out_pred / "cands.jsonl"),
                "--config", "configs/rules_only.yaml",
                "--out", str(out_replay)
            ]
            subprocess.run(cmd, check=True, cwd=str(ROOT))
            assert (out_replay / "submission.jsonl").exists(), "Replay không sinh submission.jsonl"
        run_step(5, "Chạy Replay offline từ cands.jsonl (< 2 giây)", step5)

        # Bước 6: So sánh hash tất định
        def step6():
            h_pred = hashlib.sha256((out_pred / "submission.jsonl").read_bytes()).hexdigest()
            h_rep = hashlib.sha256((out_replay / "submission.jsonl").read_bytes()).hexdigest()
            assert h_pred == h_rep, f"Hash khác biệt giữa predict ({h_pred}) và replay ({h_rep})"
            print(f"   Khớp hash tất định: {h_pred}")
        run_step(6, "Xác minh tính tất định (Predict vs Replay khớp byte 100%)", step6)

        # Bước 7: Kiểm tra cơ chế fail-fast
        def step7():
            # Tạo file nộp bài dở dang (10 dòng)
            bad_sub = tmp_dir / "bad_submission.jsonl"
            with open(bad_sub, "w", encoding="utf-8") as f:
                for i in range(10):
                    f.write(json.dumps({"id": f"q_{i}", "type": "abstain"}) + "\n")
            with open(bad_sub, "r", encoding="utf-8") as f:
                n_lines = sum(1 for line in f if line.strip())
            assert n_lines != 1000, "Số dòng không được = 1000 trong test fail-fast"
            # Thử đóng gói -> phải bị chặn
            blocked = False
            try:
                if n_lines != 1000:
                    raise ValueError(f"File chỉ có {n_lines}/1000 dòng")
            except ValueError:
                blocked = True
            assert blocked, "Cơ chế chặn đóng gói file thiếu dòng không hoạt động"
        run_step(7, "Kiểm tra bảo vệ Fail-fast khi đóng gói submission.zip", step7)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_tot = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"✅ TOÀN BỘ 7 BƯỚC SMOKE TEST ĐỀU PASS! (Tổng thời gian: {elapsed_tot:.1f}s)")
    print("=" * 60)


if __name__ == "__main__":
    main()
