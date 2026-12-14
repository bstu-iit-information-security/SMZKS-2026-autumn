import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
t = time.time()
n = 6; N = 64; KMAX = 15; SEED = 12
rng = np.random.default_rng(SEED)
R = dict(n=n, N=N, seed=SEED, sets={}, curves={}, rows=[])
Ms = [1, 2, 3, 4, 8]
for M in Ms:
    idx = sorted(int(i) for i in rng.choice(N, size=M, replace=False))
    marked = [format(i, f'0{n}b') for i in idx]
    P = exact_curve(n, marked, KMAX)
    assert np.allclose(P, theory_curve(N, M, KMAX), atol=1e-9)          # проверка по теории
    k_th = int(np.floor(np.pi / 4 * np.sqrt(N / M)))
    k_first = first_local_max(P); k_glob = int(np.argmax(P))
    R['sets'][M] = marked; R['curves'][M] = P.tolist()
    R['rows'].append(dict(M=M, k_th=k_th, k_first=k_first, P_first=float(P[k_first]), k_glob=k_glob, P_glob=float(P[k_glob]),
                          theta=float(np.arcsin(np.sqrt(M / N))), k_round=int(round(np.pi / (4 * np.arcsin(np.sqrt(M / N))) - 0.5))))
    print(M, marked, 'k_th', k_th, 'first', k_first, round(P[k_first], 4), 'glob', k_glob, round(P[k_glob], 4), round(time.time() - t, 1))
R['mismatch'] = [r['M'] for r in R['rows'] if r['k_first'] != r['k_glob']]
print('global != first for M =', R['mismatch'])

# M = N/2, 3N/4 (и N/4 для сравнения)
R['big'] = {}
for M in (16, 32, 48):
    idx = sorted(int(i) for i in rng.choice(N, size=M, replace=False)); marked = [format(i, f'0{n}b') for i in idx]
    P = exact_curve(n, marked, KMAX); assert np.allclose(P, theory_curve(N, M, KMAX), atol=1e-9)
    R['big'][M] = dict(P=P.tolist(), kbest=int(np.argmax(P)), Pbest=float(P.max()), P0=float(P[0]))
    print('M', M, np.round(P, 3), round(time.time() - t, 1))

ks = np.arange(KMAX + 1); fine = np.linspace(0, KMAX, 500)
fig, ax = plt.subplots(figsize=(8.4, 4.4)); cols = ['#1f4e9c', '#c0392b', '#27ae60', '#8e44ad', '#e67e22']
for c, M in zip(cols, Ms):
    ax.plot(ks, R['curves'][M], 'o-', color=c, ms=5, lw=1.2, label=f'M = {M}')
    ax.plot(fine, np.sin((2 * fine + 1) * np.arcsin(np.sqrt(M / N))) ** 2, '--', color=c, alpha=.35, lw=1)
ax.set_xlabel('Число итераций k'); ax.set_ylabel('P(k) – вероятность отмеченных состояний'); ax.set_title('N = 2⁶: P(k) для разных M (пунктир – теория)')
ax.set_xticks(ks); ax.grid(alpha=.3); ax.legend(ncol=5, fontsize=8, loc='upper center'); ax.set_ylim(0, 1.08)
plt.tight_layout(); plt.savefig('fig/t6_curves.png', dpi=170); plt.close()
fig, ax = plt.subplots(figsize=(8.4, 3.8))
for c, M, lab in zip(['#8e44ad', '#1f4e9c', '#c0392b'], (16, 32, 48), ('M = N/4 = 16', 'M = N/2 = 32', 'M = 3N/4 = 48')):
    ax.plot(ks, R['big'][M]['P'], 'o-', color=c, label=lab, ms=5)
ax.set_xlabel('Число итераций k'); ax.set_ylabel('P(k)'); ax.set_xticks(ks); ax.grid(alpha=.3); ax.legend(fontsize=9); ax.set_ylim(-0.03, 1.08)
ax.set_title('N = 2⁶: большое число решений'); plt.tight_layout(); plt.savefig('fig/t6_big.png', dpi=170); plt.close()
json.dump(R, open('results_t6.json', 'w'), indent=1)
