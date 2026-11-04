from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datamate.text import fold, norm_answer, normalize_question

TRAIN_Q = Path("train/questions.jsonl")
TRAIN_A = Path("train/answers.jsonl")
OUT_JSON = Path("reports/train_priors.json")


def analyze_train():
    os.makedirs("reports", exist_ok=True)
    with open(TRAIN_Q, "r", encoding="utf-8") as fq, open(TRAIN_A, "r", encoding="utf-8") as fa:
        questions = [json.loads(line) for line in fq]
        answers = [json.loads(line) for line in fa]

    total_q = len(questions)
    assert total_q == len(answers)

    # 1. Type distribution
    type_counts = Counter(a["type"] for a in answers)
    type_pct = {k: v / total_q for k, v in type_counts.items()}

    # 2. Number analysis
    num_answers = [a["answer"] for a in answers if a["type"] == "number"]
    num_is_int = [isinstance(x, int) or (isinstance(x, float) and x.is_integer()) for x in num_answers]
    num_zeros = sum(1 for x in num_answers if x == 0)

    # 3. Percent analysis
    pct_answers = [a["answer"] for a in answers if a["type"] == "percent"]
    pct_under_neg90 = sum(1 for x in pct_answers if x < -90)
    pct_over_100 = sum(1 for x in pct_answers if x > 100)
    pct_negative = sum(1 for x in pct_answers if x < 0)
    pct_abs_under_1 = sum(1 for x in pct_answers if abs(x) < 1.0)
    pct_zeros = sum(1 for x in pct_answers if x == 0.0)

    # 4. Answers equal to 0
    zero_answers = []
    for q, a in zip(questions, answers):
        if a["type"] in ("number", "percent") and a["answer"] == 0:
            zero_answers.append({"id": q["id"], "biz": q.get("business_id"), "type": a["type"], "question": q["question"]})

    # 5. Unanswerable analysis
    unans_by_biz = Counter()
    unans_details = []
    for q, a in zip(questions, answers):
        if a["type"] == "unanswerable":
            biz = q.get("business_id")
            unans_by_biz[biz] += 1
            unans_details.append({"id": q["id"], "biz": biz, "question": q["question"], "reason": a.get("reason")})

    # 6. Check placeholder entities in answers
    placeholders = {"khách lẻ", "khach le", "kl", "khách vãng lai", "khach vang lai", "lẻ", "le", "walk-in"}
    placeholder_hits = []
    for q, a in zip(questions, answers):
        ans = a.get("answer")
        ans_str = str(ans).lower()
        if any(p in ans_str for p in placeholders):
            placeholder_hits.append({"id": q["id"], "type": a["type"], "answer": ans})

    # 7. Families of questions
    families = {
        "cancel": 0, "cancel_zero": 0,
        "debt": 0, "debt_zero": 0,
        "rev_days": 0, "rev_days_zero": 0,
        "share_pct": 0, "share_pct_zero": 0,
        "subjective": 0, "subjective_unans": 0
    }
    subj_keywords = ["lành nghề", "cham chi", "chăm chỉ", "chất lượng", "chat luong", "hay khen", "khen nhiều", "yêu thích nhất", "thân thiết nhất"]
    for q, a in zip(questions, answers):
        q_text = fold(q["question"])
        if "huy" in q_text:
            families["cancel"] += 1
            if a.get("answer") == 0: families["cancel_zero"] += 1
        if "no" in q_text or "chieu" in q_text or "mua chiu" in q_text:
            families["debt"] += 1
            if a.get("answer") == 0: families["debt_zero"] += 1
        if "ngay" in q_text and ("doanh thu" in q_text or "dthu" in q_text) and any(w in q_text for w in ["tren", "hon", ">=", "dat"]):
            families["rev_days"] += 1
            if a.get("answer") == 0: families["rev_days_zero"] += 1
        if "chiem" in q_text and "%" in q["question"] or "ti trong" in q_text:
            families["share_pct"] += 1
            if a.get("answer") == 0: families["share_pct_zero"] += 1
        if any(w in q_text for w in subj_keywords):
            families["subjective"] += 1
            if a["type"] == "unanswerable": families["subjective_unans"] += 1

    # 8. Train Type Classifier (Leave-Business-Out)
    lbo_acc, type_metrics = train_lbo_type_classifier(questions, answers)

    report = {
        "total_questions": total_q,
        "type_counts": dict(type_counts),
        "type_pct": type_pct,
        "number_stats": {
            "total": len(num_answers),
            "all_integers": all(num_is_int),
            "non_int_count": sum(1 for x in num_is_int if not x),
            "zeros_count": num_zeros,
            "zeros_pct": num_zeros / len(num_answers)
        },
        "percent_stats": {
            "total": len(pct_answers),
            "under_neg90": pct_under_neg90,
            "over_100": pct_over_100,
            "negative": pct_negative,
            "abs_under_1": pct_abs_under_1,
            "abs_under_1_pct": pct_abs_under_1 / len(pct_answers),
            "zeros": pct_zeros,
            "zeros_pct": pct_zeros / len(pct_answers)
        },
        "zero_answers_examples": zero_answers,
        "unanswerable_stats": {
            "total": len(unans_details),
            "pct": len(unans_details) / total_q,
            "by_biz": dict(unans_by_biz.most_common())
        },
        "placeholder_answers_count": len(placeholder_hits),
        "families": families,
        "type_classifier_lbo": {
            "overall_accuracy": lbo_acc,
            "metrics": type_metrics
        }
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Report written to {OUT_JSON}")
    print(f"Total: {total_q}, Numbers all int: {report['number_stats']['all_integers']}, Zeros in train: {len(zero_answers)}")
    print(f"LBO Type Classifier Accuracy: {lbo_acc:.4f}")
    return report


def train_lbo_type_classifier(questions, answers):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report, accuracy_score
    except ImportError:
        print("sklearn not available, skipping LBO classifier")
        return 0.0, {}

    X_texts = [fold(q["question"]) for q in questions]
    y = [a["type"] for a in answers]
    groups = [q.get("business_id", "default") for q in questions]

    unique_groups = sorted(list(set(groups)))
    y_true_all = []
    y_pred_all = []

    vec = TfidfVectorizer(ngram_range=(1, 3), analyzer="word", min_df=2)
    X = vec.fit_transform(X_texts)

    import numpy as np
    y_arr = np.array(y)
    groups_arr = np.array(groups)

    for g in unique_groups:
        train_mask = groups_arr != g
        test_mask = groups_arr == g
        if not any(test_mask):
            continue

        clf = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        clf.fit(X[train_mask], y_arr[train_mask])
        preds = clf.predict(X[test_mask])

        y_true_all.extend(y_arr[test_mask])
        y_pred_all.extend(preds)

    acc = float(accuracy_score(y_true_all, y_pred_all))
    rep = classification_report(y_true_all, y_pred_all, output_dict=True)
    return acc, rep


if __name__ == "__main__":
    analyze_train()

