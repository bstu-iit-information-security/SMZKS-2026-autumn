import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit_aer import AerSimulator
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
t = time.time()
n = 7; N = 2 ** n; W = '1010011'; KMAX = 15; SEED = 12
R = dict(n=n, N=N, w=W)
theta = float(np.arcsin(1 / np.sqrt(N))); R['theta'] = theta

P_ex = exact_curve(n, [W], KMAX); P_th = theory_curve(N, 1, KMAX)
assert np.allclose(P_ex, P_th, atol=1e-9)
print('exact', np.round(P_ex, 4), round(time.time() - t, 1))
sim = AerSimulator(); cache = {}
P_exp = sampled_curve(n, [W], KMAX, 1024, SEED, sim, cache)
print('exp', P_exp, round(time.time() - t, 1))
R['P_exact'] = P_ex.tolist(); R['P_theory'] = P_th.tolist(); R['P_exp'] = P_exp.tolist()

# оптимальное число итераций
x = np.pi / 4 * np.sqrt(N)
cands = {'floor(pi/4*sqrt(N))': int(np.floor(x)), 'round(pi/4*sqrt(N))': int(round(x)),
         'round(pi/(4*theta)-1/2)': int(round(np.pi / (4 * theta) - 0.5))}
R['pi4sqrtN'] = float(x); R['pi_over_4theta_m_half'] = float(np.pi / (4 * theta) - 0.5)
R['cands'] = {k: dict(k=v, P=float(np.sin((2 * v + 1) * theta) ** 2)) for k, v in cands.items()}
R['k_exact_opt'] = int(np.argmax(P_ex)); R['k_exp_opt'] = int(np.argmax(P_exp))
print(R['cands'], R['k_exact_opt'], R['k_exp_opt'])

# вероятность перепутать k=8 и k=9 и нужный размер выборки
p8, p9 = float(P_ex[8]), float(P_ex[9]); d = p8 - p9
R['p8'], R['p9'], R['dP'] = p8, p9, d
sd1 = np.sqrt((p8 * (1 - p8) + p9 * (1 - p9)) / 1024)
R['sd_diff_1024'] = float(sd1)
R['shots_needed_3sigma'] = float(9 * (p8 * (1 - p8) + p9 * (1 - p9)) / d ** 2)
R['shots_needed_2sigma'] = float(4 * (p8 * (1 - p8) + p9 * (1 - p9)) / d ** 2)
print('dP', d, 'sd', sd1, 'need', R['shots_needed_2sigma'], R['shots_needed_3sigma'])

# график 1: P_точн, P_эксп, теория
ks = np.arange(KMAX + 1)
fig, ax = plt.subplots(figsize=(8, 4.2))
fine = np.linspace(0, KMAX, 400); ax.plot(fine, np.sin((2 * fine + 1) * theta) ** 2, '-', color='#bbbbbb', lw=2, label=r'Теория $\sin^2((2k+1)\theta)$ (непрерывно)')
ax.plot(ks, P_th, 'k.', ms=9, label='Теория при целых k')
ax.plot(ks, P_ex, 'o', mfc='none', mec='#1f4e9c', ms=9, label='$P_{точн}(k)$, Statevector')
ax.plot(ks, P_exp, 's-', color='#c0392b', ms=5, lw=1, label='$P_{эксп}(k)$, 1024 shots')
ax.axvline(R['k_exact_opt'], ls='--', color='green', alpha=.6); ax.text(R['k_exact_opt'] + .15, .08, f"k = {R['k_exact_opt']}", color='green')
ax.set_xlabel('Число итераций k'); ax.set_ylabel('Вероятность найти |w⟩'); ax.set_title(f'n = {n}, N = {N}, |w⟩ = |{W}⟩')
ax.set_xticks(ks); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower right'); plt.tight_layout(); plt.savefig('fig/t5_curves.png', dpi=170); plt.close()

# 20 независимых запусков для shots in {16,64,256,1024}
SH = [16, 64, 256, 1024]; RUNS = 20; k_th = R['k_exact_opt']
share = {}; examples = {}
for sh in SH:
    hit = 0; arg = []
    for seed in range(RUNS):
        p = sampled_curve(n, [W], KMAX, sh, 1000 + seed, sim, cache)
        a = int(np.argmax(p)); arg.append(a); hit += (a == k_th)
    share[sh] = hit / RUNS; examples[sh] = arg
    print(sh, share[sh], arg, round(time.time() - t, 1))
R['shots_share'] = share; R['shots_argmax'] = examples
ok = [sh for sh in SH if share[sh] >= 0.9]; R['min_shots_90'] = ok[0] if ok else None
plt.figure(figsize=(5.8, 3.6)); plt.plot(SH, [share[s] * 100 for s in SH], 'o-', color='#1f4e9c')
plt.axhline(90, ls='--', color='gray'); plt.xscale('log', base=2); plt.xticks(SH, [str(s) for s in SH])
plt.xlabel('Число измерений shots'); plt.ylabel('Совпадение оптимума, % запусков'); plt.ylim(0, 105); plt.grid(alpha=.3)
plt.title('Доля запусков (из 20) с $k_{эксп} = k_{теор}$'); plt.tight_layout(); plt.savefig('fig/t5_shots.png', dpi=170); plt.close()
json.dump(R, open('results_t5.json', 'w'), indent=1)
print('done', round(time.time() - t, 1), 'min shots', R['min_shots_90'])
