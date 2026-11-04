import json
import sys
sys.path.insert(0, '.')
from collections import Counter
from datamate.scoring import norm_answer

with open('result/_0.263.jsonl', encoding='utf8') as f:
    r1 = {x['id']: x for x in (json.loads(l) for l in f)}
with open('result/0.053.jsonl', encoding='utf8') as f:
    r2 = {x['id']: x for x in (json.loads(l) for l in f)}
with open('public_test/questions.jsonl', encoding='utf8') as f:
    qmap = {q['id']: q for q in (json.loads(l) for l in f)}

both_same = []
both_diff = []
only_r1 = []
only_r2 = []
both_abstain = []

for qid, a1 in r1.items():
    a2 = r2.get(qid, {'type': 'abstain'})
    t1, t2 = a1['type'], a2['type']
    if t1 != 'abstain' and t2 != 'abstain':
        if t1 == t2 and norm_answer(a1.get('answer')) == norm_answer(a2.get('answer')):
            both_same.append((qid, a1, a2))
        else:
            both_diff.append((qid, a1, a2))
    elif t1 != 'abstain' and t2 == 'abstain':
        only_r1.append((qid, a1))
    elif t1 == 'abstain' and t2 != 'abstain':
        only_r2.append((qid, a2))
    else:
        both_abstain.append(qid)

diff_by_type = Counter((a1['type'], a2['type']) for qid, a1, a2 in both_diff)
only_r1_types = Counter(a1['type'] for qid, a1 in only_r1)
only_r2_types = Counter(a2['type'] for qid, a2 in only_r2)

rep = []
rep.append('# BÁO CÁO KIỂM TOÁN VÀ SO SÁNH R1 (_0.263) vs R2 (0.053)\n')
rep.append('## 1. Phân bố câu trả lời\n')
rep.append(f'- **Cả 2 cùng trả lời đúng cùng 1 giá trị**: {len(both_same)} câu')
rep.append(f'- **Cả 2 cùng trả lời nhưng khác giá trị**: {len(both_diff)} câu')
rep.append(f'- **Chỉ R1 trả lời (R2 abstain)**: {len(only_r1)} câu')
rep.append(f'- **Chỉ R2 trả lời (R1 abstain)**: {len(only_r2)} câu')
rep.append(f'- **Cả 2 cùng abstain**: {len(both_abstain)} câu\n')

rep.append('### Phân bố loại câu chỉ R1 trả lời (phần mở rộng làm sụt PA từ +0.053 xuống -0.263):')
for t, c in only_r1_types.most_common():
    rep.append(f'- `{t}`: {c} câu ({c/len(only_r1):.1%})')

rep.append('\n### Bất đồng loại đáp án giữa R1 và R2:')
for (t1, t2), c in diff_by_type.most_common():
    rep.append(f'- R1=`{t1}` vs R2=`{t2}`: {c} câu')

rep.append('\n## 2. Các câu lệch độ lớn cực đại (Magnitude Gap >= 10x do Measure Confusion)\n')
rep.append('| Question ID | Business | R1 Answer | R2 Answer | Ratio | Câu hỏi |')
rep.append('|---|---|---|---|---|---|')

for qid, a1, a2 in both_diff:
    if a1['type'] == 'number' and a2['type'] == 'number':
        v1, v2 = float(a1['answer']), float(a2['answer'])
        if v1 > 0 and v2 > 0:
            ratio = max(v1/v2, v2/v1)
            if ratio >= 10:
                q = qmap[qid]
                bid = q['business_id']
                ques = q['question']
                rep.append(f'| `{qid}` | `{bid}` | `{v1:,.0f}` | `{v2:,.0f}` | {ratio:,.1f}x | {ques} |')

rep_text = '\n'.join(rep)
with open('reports/audit_r1_vs_r2.md', 'w', encoding='utf8') as f:
    f.write(rep_text)
print('Saved reports/audit_r1_vs_r2.md')
