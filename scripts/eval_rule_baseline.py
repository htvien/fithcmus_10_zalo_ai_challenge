import sys, json, time, collections, pickle, os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import date
from datamate.ingest.loaders import load_business
from datamate.schema.canon import build_canon
from datamate.engine.core import Ctx
from datamate.engine.executor import execute, NotImplementedIntent
from datamate.qa.rule_nlu import plan_from_rules
from datamate.timeparse import Calendar
from datamate.scoring import is_correct, penalized_accuracy
cal=Calendar.from_csv(os.environ.get('DM_DATA','/home/claude/ds')+'/train/calendar.csv')
Q=[json.loads(l) for l in open(os.environ.get('DM_DATA','/home/claude/ds')+'/train/questions.jsonl')]
A={json.loads(l)['id']:json.loads(l) for l in open(os.environ.get('DM_DATA','/home/claude/ds')+'/train/answers.jsonl')}
bizs=sys.argv[1:] or sorted({q['business_id'] for q in Q})
preds={}; stat=collections.Counter(); t0=time.time(); wrong=[]
for b in bizs:
    try: C=build_canon(load_business(os.environ.get('DM_DATA','/home/claude/ds')+f'/train/data/{b}'))
    except Exception as e: print(b,'canon ERR',e); continue
    if C.lines is None or 'order_date' not in C.lines.columns: continue
    for q in [q for q in Q if q['business_id']==b]:
        ctx=Ctx(C,date.fromisoformat(q['as_of_date']),cal)
        try:
            pl=plan_from_rules(q['question'],ctx)
            if pl is None: stat['no_plan']+=1; continue
            a=execute(ctx,pl)
        except NotImplementedIntent: stat['no_intent']+=1; continue
        except Exception as e: stat['error']+=1; continue
        row=a.to_row(q['id']); preds[q['id']]=row
        if a.type=='abstain': stat['abstain']+=1; continue
        ref=A[q['id']]
        ok=is_correct(row,ref); stat['right' if ok else 'wrong']+=1
        if not ok: wrong.append((b,q['question'][:70],pl.intent,row.get('answer',row['type']),ref['answer']))
refs={k:A[k] for k in A if A[k] and any(q['id']==k and q['business_id'] in bizs for q in Q)}
print(dict(stat),'time',round(time.time()-t0))
n=stat['right']+stat['wrong']; print('precision on answered:', round(stat['right']/max(1,n),3), '| answered',n,'| PA contribution over all',len([1 for q in Q if q['business_id'] in bizs]),':', round((stat['right']-stat['wrong'])/len([1 for q in Q if q['business_id'] in bizs]),3))
cnt=collections.Counter((w[2]) for w in wrong); print('wrong by intent',dict(cnt))
for w in wrong[:14]: print(w)
