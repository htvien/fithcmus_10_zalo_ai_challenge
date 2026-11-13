"""Diagnostic: build every business and print roles, mappings and basic stats."""
import sys, os, time, collections as C
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from datamate.canon import build_business
splits = sys.argv[1:] or ['train', 'public_test']
for split in splits:
    root = f'data/{split}/data'
    for b in sorted(os.listdir(root)):
        t0 = time.time(); B = build_business(f'{root}/{b}', b)
        roles = C.Counter(B.roles.values())
        L = B.lines
        print(f'== {b} {time.time()-t0:.1f}s roles={dict(roles)} range={B.data_start}..{B.data_end} readme_end={B.extra.get("readme_end")}')
        for tn, r in B.roles.items():
            if r in ('unknown',):
                print('   UNKNOWN', tn)
        for tn, m in B.mapping.items():
            if B.roles.get(tn) in ('lines', 'orders'):
                print(f'   {B.roles[tn]:6s} {tn[:40]:40s} {m}')
        if L is not None:
            print(f'   lines={len(L)} orders={len(B.orders)} valid%={B.orders.valid.mean():.3f} status={dict(C.Counter(B.orders.status))} '
                  f'nullprod={L.prod_key.isna().mean():.3f} nulldate={L.date.isna().mean():.3f} nullamt={L.line_amount.isna().mean() if "line_amount" in L else "NA"} '
                  f'custcodes={B.has_cust_codes} prodcodes={B.has_prod_codes} ret={len(B.extra.get("returned_orders",()))}')
        if B.warnings: print('   WARN', B.warnings)
