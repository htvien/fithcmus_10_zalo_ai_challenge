import sys, os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datamate.ingest.loaders import load_business, union_same_schema, RawTable
from datamate.schema.readme import parse_readme
from datamate.schema.tagger import tag_table, split_header
print(split_header('MaHoaDon'), split_header('SLQuyDoi'), split_header('Mã hàng'), split_header('Tên Hàng'))
ok=0; bad=[]; N=0
for split in ['train','public_test']:
    for b in sorted(os.listdir(os.environ.get('DM_DATA','/home/claude/ds')+f'/{split}/data')):
        N+=1
        B=load_business(os.environ.get('DM_DATA','/home/claude/ds')+f'/{split}/data/{b}'); ri=parse_readme(B.readme); logical=union_same_schema(B)
        tg={}
        for name,df in logical.items():
            cols=[c for c in df.columns if not c.startswith('__')]
            base=next(t for t in B.tables.values() if t.df.columns.tolist()==cols)
            tg[name]=tag_table(RawTable(name=base.name,file=base.file,sheet=base.sheet,df=df[cols]),ri,df)
        sl=[t for t in tg.values() if t.role=='sales_lines']; orders=[t for t in tg.values() if t.role=='orders']
        if not sl: bad.append((b,'NO sales_lines',{n:t.role for n,t in tg.items() if t.role!='other'})); continue
        L=max(sl,key=lambda t:len(t.fields)); f=set(L.fields)
        for o in orders: f|=set(o.fields)
        chk={'item':{'item_name','item_code'},'qty':{'qty'},'amount':{'line_amount','unit_price'},'date':{'order_date','order_ts'},'status':{'status'}}
        miss=[k for k,v in chk.items() if not f&v]
        if miss: bad.append((b,miss,L.table))
        else: ok+=1
print('OK',ok,'/',N)
for x in bad: print(x)
