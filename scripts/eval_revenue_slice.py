import sys, json, re, os, collections, time; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import date
from datamate.ingest.loaders import load_business
from datamate.schema.canon import build_canon
from datamate.engine.core import *
from datamate.timeparse import *
from datamate.text import normalize_question
cal=Calendar.from_csv(os.environ.get('DM_DATA','/home/claude/ds')+'/train/calendar.csv')
Q=[json.loads(l) for l in open(os.environ.get('DM_DATA','/home/claude/ds')+'/train/questions.jsonl')]
A={json.loads(l)['id']:json.loads(l) for l in open(os.environ.get('DM_DATA','/home/claude/ds')+'/train/answers.jsonl')}
EXC=re.compile(r'mat hang|thuoc|hoat chat|quay|zalo|online|san tmdt|binh quan|moi order|bill|ke don|sinh to|ca phe|trong thang \\d+ (nam )?\\d+ (la )?bao nhieu cua |so voi|%|phan tram|ngay nao|trung binh|nhom|hang nao|khach|nhan vien|thang nao|tang|giam|chenh|ca sang|ca chieu|tien mat|chuyen khoan|cod|no |von|loi|lai |kem|va |roi |cung ky|moi don|mot don|dong|san pham|mon ')
def simple_rev(q):
    n=normalize_question(q['question'])
    if not re.search(r'doanh thu|ban duoc bao nhieu tien|ban duoc tong|thu ve bao nhieu|ban bao nhieu tien|tong cong ban',n): return None
    if EXC.search(n): return None
    sp=[f for f in extract_time_specs(q['question'])]
    if len(sp)!=1 or sp[0]['spec']['kind'] in('compare_prev','same_period_last_year'): return None
    return sp[0]['spec']
res=collections.defaultdict(lambda:[0,0,[]]); t0=time.time()
byb=collections.defaultdict(list)
for q in Q:
    s=simple_rev(q)
    if s and A[q['id']]['type']=='number': byb[q['business_id']].append((q,s))
for b,items in sorted(byb.items()):
    try:
        B=load_business(os.environ.get('DM_DATA','/home/claude/ds')+f'/train/data/{b}'); C=build_canon(B)
    except Exception as e:
        res[b][2].append(('ERR',repr(e)[:80])); res[b][1]+=len(items); continue
    if C.lines is None or 'line_amount' not in C.lines or 'order_date' not in C.lines:
        res[b][1]+=len(items); res[b][2].append(('NOCANON',C.warnings[:1])); continue
    for q,s in items:
        ctx=Ctx(C,date.fromisoformat(q['as_of_date']),cal)
        try:
            p=resolve(s,ctx.as_of,cal); v=round(revenue(ctx,p))
        except Exception as e:
            res[b][1]+=1; res[b][2].append((q['question'],repr(e)[:60])); continue
        gold=A[q['id']]['answer']; res[b][1]+=1
        if v==gold: res[b][0]+=1
        else: res[b][2].append((q['question'][:60],v,gold,str(p)))
tot=sum(v[0] for v in res.values()); n=sum(v[1] for v in res.values())
print(f'revenue slice: {tot}/{n} correct in {time.time()-t0:.0f}s')
for b,(c,n,errs) in sorted(res.items()):
    print(b,f'{c}/{n}', errs[:2])
