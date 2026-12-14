import json, time, inspect, numpy as np
from sympy import factorint, totient
from q7shor import *
import q7shor
t0 = time.time(); R = {}
# ---- проверка систематики для a' = 2 (r = 20): точная доля при разных m
N = 55; R['alt_exact'] = {}
for mm in (12, 14, 16):
    p = exact_probs(2, N, mm); R['alt_exact'][mm] = float(sum(p[y] for y in range(2 ** mm) if counted(y, mm, 2, N)[0]))
print('alt exact', R['alt_exact'], round(time.time() - t0, 1))

# ---- Задание 6: запрет на готовые функции факторизации
for fn in (q7shor.shor_factor,):
    assert 'factorint' not in inspect.getsource(fn) and 'sympy' not in inspect.getsource(fn)
TABLE_A = [(15, 7), (15, 14), (21, 2), (21, 4), (33, 5), (33, 2), (35, 2), (35, 11), (39, 5), (45, 7), (51, 5), (55, 6), (57, 5), (63, 2), (63, 4)]
FALL = [2, 4, 7, 8, 11, 13, 14, 16]
R['tab_a'] = []
for v, (Nv, av) in enumerate(TABLE_A, start=1):
    bases = [av] + [b for b in FALL if b != av]
    (pq, a_used, att) = shor_factor(Nv, bases, mode='circuit', seed=v)
    assert pq is not None
    p, q = pq; assert p * q == Nv and 1 < p < Nv and 1 < q < Nv
    f = factorint(Nv); assert set(factorint(p)) | set(factorint(q)) == set(f)
    if len(f) == 2 and all(e == 1 for e in f.values()): assert sorted(pq) == sorted(f)
    R['tab_a'].append(dict(v=v, N=Nv, a=av, factors=[p, q], base=a_used, attempts=att, bases_tried=bases.index(a_used) + 1, ref=str(f)))
    print(R['tab_a'][-1], round(time.time() - t0, 1))

# ---- эмуляция: таблица Б (пример) и простое N = 1009
R['emul'] = []
for N_, bs in ((67721, [3, 2]), (60491, [15, 2]), (23707, [13, 2])):
    pq, a_used, att = shor_factor(N_, bs, mode='emulate', seed=7)
    assert pq is not None and pq[0] * pq[1] == N_
    f = factorint(N_); assert sorted(pq) == sorted(f) if len(f) == 2 else True
    R['emul'].append(dict(N=N_, bases=bs, factors=list(pq), base=a_used, attempts=att, ref=str(f)))
    print(R['emul'][-1])
pq, a_used, att = shor_factor(1009, [2, 3, 5, 7, 11, 13, 17, 19], mode='emulate', seed=7, batch=64)
R['prime'] = dict(N=1009, result=pq, base=a_used, attempts=att)
diag = []
for a in [2, 3, 5, 7, 11, 13, 17, 19]:
    r = order_bruteforce(a, 1009); x = pow(a, r // 2, 1009) if r % 2 == 0 else None
    diag.append(dict(a=a, r=r, even=(r % 2 == 0), x=x, minus1=(x == 1008) if x is not None else None,
                     d1=gcd(x - 1, 1009) if x else None, d2=gcd(x + 1, 1009) if x else None))
R['prime']['diag'] = diag; R['prime']['bits2048'] = 3 * 2048
print('prime', R['prime']['result'], att); print(diag[:4])
json.dump(R, open('results7_shor_b.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('done', round(time.time() - t0, 1))
