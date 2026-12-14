import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sympy import factorint, totient
from q7shor import *
plt.rcParams['font.family'] = 'DejaVu Sans'
t0 = time.time(); R = {}
N, A = 55, 6; n = n_bits(N); M = 2 * n
R.update(N=N, a=A, n=n, m=M)

# ---------- 3.1
fac = factorint(N); R['gcd'] = gcd(A, N); R['factors'] = {int(p): int(e) for p, e in fac.items()}
R['order_mod_p'] = {int(p): order_bruteforce(A % p, p) for p in fac}
r = order_bruteforce(A, N); R['r'] = r; R['phi_r'] = int(totient(r)); R['p_theory'] = R['phi_r'] / r
R['seq_b'] = [pow(A, 2 ** k, N) for k in range(M)]
print('3.1', R['gcd'], R['factors'], R['order_mod_p'], r, R['phi_r'], R['seq_b'])

# ---------- 3.2: схема, проверки
qc, checked = build_order_circuit(A, N, M, verify_control=True)           # внутри: assert M_b|x> = |bx mod N>
R['checked_b'] = checked; R['qubits'] = qc.num_qubits
tq = transpile(qc, SIM, optimization_level=1)
R['transpiled'] = dict(ops=dict(tq.count_ops()), depth=tq.depth(), twoq=tq.size(lambda x: x.operation.num_qubits == 2))
# стоимость разложения одного управляемого M_6 в {cx, u} (как в теоретическом разделе)
g1 = QuantumCircuit(n + 1); g1.append(mod_mult_gate(A, N).control(1), range(n + 1))
t1 = time.time(); d1 = transpile(g1, basis_gates=['cx', 'u'], optimization_level=1)
R['decomp_single_cM'] = dict(cx=d1.count_ops().get('cx', 0), depth=d1.depth(), qubits=n + 1)
print('3.2', R['qubits'], R['transpiled'], R['decomp_single_cM'], round(time.time() - t1, 1))
qc.draw('mpl', filename='fig/s_circuit.png', style='bw', fold=-1, scale=0.5)

# ---------- 3.3: 2000 shots
counts, mem, _ = run_circuit(A, N, M, 2000, seed=12, memory=True)
rows = []; good = 0
for key, c in sorted(counts.items(), key=lambda kv: -kv[1]):
    y = int(key, 2); ok, rc = counted(y, M, A, N); good += c if ok else 0
    rows.append(dict(y=y, c=c, theta=y / 2 ** M, frac=str(y_to_r(y, M, N)), r=rc, ok=bool(ok)))
share = good / 2000; sig = float(np.sqrt(R['p_theory'] * (1 - R['p_theory']) / 2000))
R['t33'] = dict(shots=2000, outcomes=len(counts), share=share, sigma=sig, z=(share - R['p_theory']) / sig, top=rows[:12])
print('3.3', share, R['p_theory'], R['t33']['z'])
ys = np.arange(2 ** M); hist = np.zeros(2 ** M)
for k, c in counts.items(): hist[int(k, 2)] = c
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.bar(ys, hist, width=6, color='#1f4e9c')
for k in range(r): ax.axvline(2 ** M * k / r, color='#c0392b', lw=.7, ls='--', alpha=.6)
ax.set_xlabel('y (результат управляющего регистра)'); ax.set_ylabel('Число измерений'); ax.set_title(f'N = {N}, a = {A}, m = {M}: гистограмма (пунктир – $2^m k/r$, r = {r})')
plt.tight_layout(); plt.savefig('fig/s_hist.png', dpi=170); plt.close()

# ---------- 3.4: факторизация, таблица оснований
x = pow(A, r // 2, N); R['t34'] = dict(r=r, x=x, d1=gcd(x - 1, N), d2=gcd(x + 1, N), r_even=(r % 2 == 0), x_is_minus1=(x == N - 1))
assert R['t34']['d1'] * R['t34']['d2'] == N
bases = []
for a in range(2, N):
    if gcd(a, N) != 1: continue
    ra = order_bruteforce(a, N)
    if ra % 2: st = 'r нечётно'; xa = None
    else:
        xa = pow(a, ra // 2, N)
        if xa == N - 1: st = 'a^(r/2) ≡ −1'
        else:
            d1_, d2_ = gcd(xa - 1, N), gcd(xa + 1, N)
            st = 'успех' if (1 < d1_ < N or 1 < d2_ < N) else 'тривиальные d'
    bases.append(dict(a=a, r=ra, x=xa, st=st))
R['bases'] = bases; R['bases_success'] = sum(1 for b in bases if b['st'] == 'успех'); R['bases_total'] = len(bases)
print('3.4', R['t34'], R['bases_success'], '/', R['bases_total'])
fails = [b for b in bases if b['st'] != 'успех']; print('fails', [(b['a'], b['r'], b['st']) for b in fails][:12])
def run_base(a_, m_=M, shots=2000, seed=21):
    r_ = order_bruteforce(a_, N); cts, _, _ = run_circuit(a_, N, m_, shots, seed)
    g = 0; rs = {}
    for k, c in cts.items():
        ok, rc = counted(int(k, 2), m_, a_, N)
        if ok: g += c; rs[rc] = rs.get(rc, 0) + c
    rbest = max(rs, key=rs.get); xx = pow(a_, rbest // 2, N) if rbest % 2 == 0 else None
    d1_ = gcd(xx - 1, N) if xx else None; d2_ = gcd(xx + 1, N) if xx else None
    return dict(a=a_, r_true=r_, r_found=rbest, share=g / shots, p_th=int(totient(r_)) / r_, x=xx, d1=d1_, d2=d2_)
R['alt'] = run_base(2)                                    # a' = 2 (r = 20)
fail_a = next(b['a'] for b in bases if b['st'] != 'успех' and b['a'] != 1)
R['fail'] = dict(run_base(fail_a), status=[b['st'] for b in bases if b['a'] == fail_a][0])
print('alt', R['alt'], '\nfail', R['fail'], round(time.time() - t0, 1))

# ---------- 3.5: m = n+1, 2n-1, 2n (и точное распределение для m = 6..14)
R['t35'] = []
for mm in (n + 1, 2 * n - 1, 2 * n):
    cts, _, _ = run_circuit(A, N, mm, 2000, seed=30 + mm)
    g = sum(c for k, c in cts.items() if counted(int(k, 2), mm, A, N)[0]); p = exact_probs(A, N, mm)
    ex = float(sum(p[y] for y in range(2 ** mm) if counted(y, mm, A, N)[0]))
    s_ = float(np.sqrt(R['p_theory'] * (1 - R['p_theory']) / 2000))
    R['t35'].append(dict(m=mm, share=g / 2000, z=(g / 2000 - R['p_theory']) / s_, exact=ex, two_m=2 ** mm))
    print('3.5', R['t35'][-1], round(time.time() - t0, 1))
R['exact_m'] = {}
for mm in range(6, 15):
    p = exact_probs(A, N, mm); R['exact_m'][mm] = float(sum(p[y] for y in range(2 ** mm) if counted(y, mm, A, N)[0]))
print('exact vs m', {k: round(v, 4) for k, v in R['exact_m'].items()}, round(time.time() - t0, 1))
fig, ax = plt.subplots(figsize=(6.4, 3.8)); ms = sorted(R['exact_m'])
ax.plot(ms, [R['exact_m'][k] for k in ms], 'o-', color='#1f4e9c', label='Точная доля (по вектору состояния)')
ax.plot([d['m'] for d in R['t35']], [d['share'] for d in R['t35']], 's', color='#c0392b', ms=8, label='Эксперимент, 2000 shots')
ax.axhline(R['p_theory'], ls='--', color='gray', label='φ(r)/r = %s' % str(R['p_theory']).replace('.', ','))
ax.set_xlabel('Число управляющих кубитов m'); ax.set_ylabel('Доля засчитанных измерений'); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title('N = 55, a = 6: зависимость от m'); plt.tight_layout(); plt.savefig('fig/s_m.png', dpi=170); plt.close()

# ---------- Задание 4
runs = []; seq = []
for i in range(5):
    cts, mem, _ = run_circuit(A, N, M, 1024, seed=100 + i, memory=True)
    flags = [counted(int(b, 2), M, A, N)[0] for b in mem]; seq += flags
    runs.append(dict(seed=100 + i, share=float(np.mean(flags))))
sh = np.array([q['share'] for q in runs]); p = R['p_theory']
T = int(np.ceil(np.log(0.01) / np.log(1 - p)))
lens = []; cur = 0
for f_ in seq:
    cur += 1
    if f_: lens.append(cur); cur = 0
rng = np.random.default_rng(12); geo = rng.geometric(p, 200000)
R['t4'] = dict(runs=runs, mean=float(sh.mean()), std=float(sh.std(ddof=1)), p=p, T=T, p_fail_T=float((1 - p) ** T), p_fail_Tm1=float((1 - p) ** (T - 1)),
               emp_mean_len=float(np.mean(lens)), emp_max_len=int(max(lens)), emp_n=len(lens), emp_share_le_T=float(np.mean(np.array(lens) <= T)),
               first_success=[next(i for i, f_ in enumerate(seq[j * 1024:(j + 1) * 1024], 1) if f_) for j in range(5)],
               geo_mean=float(geo.mean()), geo_q99=int(np.quantile(geo, 0.99)))
print('4', R['t4'])
json.dump(R, open('results7_shor_a.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('done', round(time.time() - t0, 1))
