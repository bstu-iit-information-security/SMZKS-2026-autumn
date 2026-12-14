import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from q7lib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
t0 = time.time(); R = {}
VAR = 12; VM = (VAR - 1) % 5 + 1                      # 12 -> 2
R['variant_mapped'] = VM
CLASS = {'постоянная': 0, 'сбалансированная': 1}

# ---------------- Задание 1.1
R['t11'] = {}
for case in (1, 2, 3, 4):
    orc = twobit_function(case); tt = truth_table(orc, 1); true = kind_of(tt)
    qc = deutsch_circuit(orc)
    counts = run_counts(qc, 1024, seed=12)
    ans = 'сбалансированная' if '1' in counts else 'постоянная'
    assert ans == true, (case, counts)
    R['t11'][case] = dict(tt=tt, counts=counts, answer=ans, true=true)
deutsch_circuit(twobit_function(VM)).draw('mpl', filename='fig/d_deutsch_f2.png', style='bw', scale=1.0)
print('1.1', {c: v['counts'] for c, v in R['t11'].items()})

# ---------------- Задание 1.2: вектор состояния после оракула, редуцированное состояние кубита 0
plus = Statevector.from_label('+'); minus = Statevector.from_label('-')
R['t12'] = {}
for case in (1, 2, 3, 4):
    qc = QuantumCircuit(2); qc.x(1); qc.h([0, 1]); qc.compose(twobit_function(case), inplace=True)   # без H и измерения
    sv = Statevector(qc); rho0 = partial_trace(sv, [1]); rho1 = partial_trace(sv, [0])
    want = plus if R['t11'][case]['true'] == 'постоянная' else minus
    fid = float(state_fidelity(rho0, want))
    assert fid > 1 - 1e-12
    R['t12'][case] = dict(sv=[[float(a.real), float(a.imag)] for a in sv.data],
                          rho0=np.round(rho0.data.real, 6).tolist(), fid=fid, rho1=np.round(rho1.data.real, 6).tolist(),
                          want='|+>' if want is plus else '|->')
print('1.2 f2 sv', np.round(sv.data.real, 3) if False else [np.round(x, 3) for x in R['t12'][VM]['sv']], R['t12'][VM]['rho0'])

# ---------------- Задание 1.3 / 1.4: без вентиля X; без первого H
def table_variant(**kw):
    out = {}
    for case in (1, 2, 3, 4):
        counts = run_counts(deutsch_circuit(twobit_function(case), **kw), 1024, seed=12)
        ans = 'сбалансированная' if counts.get('1', 0) > counts.get('0', 0) else 'постоянная'
        out[case] = dict(counts=counts, ans=ans, true=R['t11'][case]['true'], ok=(ans == R['t11'][case]['true']))
    return out
R['t13'] = table_variant(prep_x=False); R['t14'] = table_variant(first_h=False)
print('1.3', {c: (v['counts'], v['ok']) for c, v in R['t13'].items()})
print('1.4', {c: (v['counts'], v['ok']) for c, v in R['t14'].items()})

# ---------------- Задание 1.5: deutsch_decide как чёрный ящик
res4 = {c: deutsch_decide(twobit_function(c)) for c in (1, 2, 3, 4)}
for c in res4: assert res4[c] == R['t11'][c]['true']
rng = np.random.default_rng(12); n_ok = 0; types = {'постоянная': 0, 'сбалансированная': 0}
for _ in range(100):
    tt = [int(v) for v in rng.integers(0, 2, 2)]
    orc = oracle_from_tt(tt, noise_pairs=int(rng.integers(0, 4)), rng=rng)
    true = kind_of(truth_table(orc, 1)); ans = deutsch_decide(orc)
    assert ans == true; n_ok += 1; types[true] += 1
R['t15'] = dict(four=res4, random_ok=n_ok, types=types)
print('1.5 ok', R['t15'])

# ---------------- Задание 2.1: случайные оракулы dj_function(n), n = 3
np.random.seed(12); n = 3; rows = []
for i in range(8):
    orc = dj_function(n); tt = truth_table(orc, n); true = kind_of(tt)
    qc = dj_circuit(orc, n); counts = run_counts(qc, 1024, seed=12 + i)
    ans = dj_answer(counts, n); assert ans == true
    top = max(counts, key=counts.get)
    rows.append(dict(i=i + 1, top=top, top_n=counts[top], ans=ans, true=true, ok=ans == true, ones=sum(tt), outcomes=len(counts)))
R['t21'] = rows
print('2.1', [(r['top'], r['ans'], r['ones']) for r in rows])
# схема с чёрным ящиком для рисунка
orc = dj_function(3); np.random.seed(12); g = None
orc_b = oracle_from_tt([0, 1, 1, 0, 1, 0, 0, 1]); gate = orc_b.to_gate(label='U_f')
qd = QuantumCircuit(4, 3); qd.x(3); qd.h(range(4)); qd.barrier(); qd.append(gate, range(4)); qd.barrier(); qd.h(range(3)); qd.measure(range(3), range(3))
qd.draw('mpl', filename='fig/d_dj_n3.png', style='bw', scale=1.0)

# ---------------- Задание 2.2: dj_from_truth_table, n = 2, 3, 4; 50 постоянных и 50 сбалансированных
R['t22'] = {}
rng = np.random.default_rng(2012)
for n in (2, 3, 4):
    ok = {'постоянная': 0, 'сбалансированная': 0}
    for kind in ('постоянная', 'сбалансированная'):
        for _ in range(50):
            if kind == 'постоянная': tt = [int(rng.integers(0, 2))] * 2 ** n
            else:
                tt = [0] * (2 ** (n - 1)) + [1] * (2 ** (n - 1)); rng.shuffle(tt); tt = [int(v) for v in tt]
            orc = dj_from_truth_table(tt); assert truth_table(orc, n) == tt           # оракул реализует U_f
            qc = dj_circuit(orc, n); counts = run_counts(qc, 32, seed=int(rng.integers(1, 10 ** 6)))
            assert dj_answer(counts, n) == kind
            if kind == 'постоянная': assert list(counts) == ['0' * n]
            else: assert '0' * n not in counts
            ok[kind] += 1
    R['t22'][n] = ok
print('2.2', R['t22'])

# ---------------- Задание 2.3: функции ни постоянные, ни сбалансированные (n = 3)
n = 3; R['t23'] = []
for w, ones in ((1, [0]), (2, [0, 1]), (3, [0, 2, 5])):
    tt = [1 if x in ones else 0 for x in range(8)]; assert kind_of(tt) == 'ни та ни другая'
    orc = dj_from_truth_table(tt); qc = dj_circuit(orc, n)
    counts = run_counts(qc, 20000, seed=12 + w)
    S = sum((-1) ** v for v in tt); p_th = (S / 2 ** n) ** 2; p_sim = counts.get('0' * n, 0) / 20000
    # точное значение по вектору состояния (проверка формулы)
    sv = Statevector(dj_circuit(orc, n, measure=False).remove_final_measurements(inplace=False) if False else dj_circuit(orc, n, measure=False))
    p_exact = float(sv.probabilities(list(range(n)))[0])
    assert abs(p_exact - p_th) < 1e-12
    R['t23'].append(dict(w=w, tt=tt, S=S, p_th=p_th, p_sim=p_sim, sigma=float(np.sqrt(p_th * (1 - p_th) / 20000))))
print('2.3', R['t23'])

# ---------------- Задание 2.4: n = 2..7
R['t24'] = []
np.random.seed(5); rng = np.random.default_rng(124)
for n in range(2, 8):
    tt = [0] * (2 ** (n - 1)) + [1] * (2 ** (n - 1)); rng.shuffle(tt); tt = [int(v) for v in tt]
    orc = dj_from_truth_table(tt); qc = dj_circuit(orc, n)
    tq = transpile(qc, SIM, optimization_level=1)
    counts = run_counts(qc, 256, seed=7); assert dj_answer(counts, n) == kind_of(truth_table(orc, n)) == 'сбалансированная'
    orc_c = dj_from_truth_table([1] * 2 ** n); counts_c = run_counts(dj_circuit(orc_c, n), 256, seed=7); assert dj_answer(counts_c, n) == 'постоянная'
    qmin = next(q for q in range(1, 2 ** (n - 1) + 2) if p_err(n, q) <= 0.01)
    R['t24'].append(dict(n=n, qubits=qc.num_qubits, depth=tq.depth(), gates=sum(tq.count_ops().values()),
                         det=2 ** (n - 1) + 1, qmin=qmin, perr=p_err(n, qmin), perr_prev=p_err(n, qmin - 1) if qmin > 1 else None))
    print('2.4', R['t24'][-1], round(time.time() - t0, 1))

# Монте-Карло: n = 3, q = 3
rng = np.random.default_rng(12); n = 3; q = 3; trials = 1_000_000
f = np.array([0, 0, 0, 0, 1, 1, 1, 1]); rng.shuffle(f)
idx = np.argsort(rng.random((trials, 8)), axis=1)[:, :q]
vals = f[idx]; wrong = np.all(vals == vals[:, [0]], axis=1)
R['mc'] = dict(n=n, q=q, trials=trials, p_mc=float(wrong.mean()), p_formula=p_err(n, q), sigma=float(np.sqrt(p_err(n, q) * (1 - p_err(n, q)) / trials)))
print('MC', R['mc'])

# график числа запросов
ns = list(range(2, 13)); det = [2 ** (n - 1) + 1 for n in ns]
qm = [next(q for q in range(1, 2 ** (n - 1) + 2) if p_err(n, q) <= 0.01) for n in ns]
R['plot'] = dict(ns=ns, det=det, qmin=qm)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.semilogy(ns, det, 'o-', color='#c0392b', label='Классический детерминированный: $2^{n-1}+1$')
ax.semilogy(ns, qm, 's-', color='#27ae60', label='Классический вероятностный ($P_{err}\\leq 0{,}01$)')
ax.semilogy(ns, [1] * len(ns), '^-', color='#1f4e9c', label='Квантовый (Дойч–Йожа): 1')
ax.set_xlabel('Число входных кубитов n'); ax.set_ylabel('Число запросов к оракулу'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=8)
ax.set_title('Число запросов в зависимости от n'); plt.tight_layout(); plt.savefig('fig/d_queries.png', dpi=170); plt.close()
json.dump(R, open('results7_deutsch.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('done', round(time.time() - t0, 1))
