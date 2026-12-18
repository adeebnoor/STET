"""Fast arm-level summary (no model loading): floor, churn vs theta1, H@10, uptake. Usage: quick_arms.py runs2/<data>/<model>"""
import sys, glob, json, itertools, re, numpy as np
sys.path.insert(0, 'src')
from stet.churn import topk_jaccard
from stet.data import GOData
from stet.evaluate import known_sets
D = sys.argv[1].rstrip('/'); dn = D.split('/')[-2]; data = GOData(f'data/{dn}.npz')
e1, e2 = known_sets(data.closure('train')), known_sets(data.closure('upd'))
L = lambda p: np.load(p.replace('.json', '_lists.npz')); J = lambda p: json.load(open(p))
arms = {}
for p in sorted(glob.glob(f'{D}/*_s*.json')): arms.setdefault(re.sub(r'_s\d+\.json$', '', p.split('/')[-1]), []).append(p)
t1 = f'{D}/e1_s0.json'; l1 = L(t1); Q = l1['Q']
new = {q: e2.get(q, set()) - e1.get(q, set()) for q in Q.tolist()}; nn = max(sum(map(len, new.values())), 1)
up = lambda l: sum(len(new[q] & set(l['filt_top'][i, :10].tolist())) for i, q in enumerate(Q.tolist())) / nn
fl = [topk_jaccard(L(a)['filt_top'], L(b)['filt_top'], 10).mean() for a, b in itertools.combinations(arms['e1'], 2)]
print(f'{D}: floor J@10 {np.mean(fl):.3f}±{np.std(fl, ddof=1):.3f} ({len(fl)} pairs); new entailed pairs on queries: {nn}; theta1 H10 {J(t1)["test"]["H10"]:.4f}')
for a, ps in arms.items():
    ps = [p for p in ps if p != t1]
    if not ps: continue
    j = [topk_jaccard(l1['filt_top'], L(p)['filt_top'], 10).mean() for p in ps]; h = [J(p)['test']['H10'] for p in ps]; u = [up(L(p)) for p in ps]
    print(f'  {a:10s} n={len(ps)} J@10 {np.mean(j):.3f}±{np.std(j, ddof=1) if len(j) > 1 else 0:.3f}  H10 {np.mean(h):.4f}  uptake {np.mean(u):.3f}')
