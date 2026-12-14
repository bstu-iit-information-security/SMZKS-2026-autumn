import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
t = time.time()
STATES = """01010 10101 11001 00110 11100 00011 10010 01101 10110 01001
001101 110010 101010 010101 111000 000111 100110 011001 110100 001011
0101010 1010101 1100110 0011001 1111000 0000111 1001011 0110100 1011010 0100101""".split()
assert len(STATES) == 30
KMAX = 15; SHOTS = 1024
sim = AerSimulator(); cache = {}
R = dict(rows=[], curves={})
for v, w in enumerate(STATES, start=1):
    n = len(w); N = 2 ** n
    assert (v <= 10 and n == 5) or (11 <= v <= 20 and n == 6) or (v >= 21 and n == 7)
    P_ex = exact_curve(n, [w], KMAX)
    P_th = theory_curve(N, 1, KMAX); assert np.allclose(P_ex, P_th, atol=1e-9)
    P_exp = sampled_curve(n, [w], KMAX, SHOTS, 100 + v, sim, cache)
    k_th = int(np.floor(np.pi / 4 * np.sqrt(N)))
    row = dict(v=v, N=N, n=n, w=w, k_th=k_th, k_ex=first_local_max(P_ex), k_exp=int(np.argmax(P_exp)),
               k_exp_first=first_local_max(P_exp), Pmax=float(P_ex[first_local_max(P_ex)]), Pexp_at_kex=float(P_exp[first_local_max(P_ex)]),
               k_global_ex=int(np.argmax(P_ex)))
    R['rows'].append(row); R['curves'][v] = dict(exact=P_ex.tolist(), exp=P_exp.tolist())
    print(v, w, row['k_th'], row['k_ex'], row['k_exp'], row['k_exp_first'], round(row['Pmax'], 4), 'glob_ex', row['k_global_ex'], round(time.time() - t, 1))

# графики по группам N
ks = np.arange(KMAX + 1)
groups = [(5, range(1, 11)), (6, range(11, 21)), (7, range(21, 31))]
fig, axes = plt.subplots(3, 1, figsize=(8.2, 10.2))
palette = plt.get_cmap('tab10')
for ax, (n, vs) in zip(axes, groups):
    for i, v in enumerate(vs):
        ax.plot(ks, R['curves'][v]['exp'], '-', color=palette(i), lw=0.9, alpha=.75, marker='.', ms=4, label=f'{v}: |{STATES[v-1]}⟩')
    ax.plot(ks, R['curves'][list(vs)[0]]['exact'], 'k-', lw=2.2, label='$P_{точн}$ (одинакова для всех)')
    ax.set_title(f'Группа N = 2^{n} = {2**n} (варианты {vs[0]}–{vs[-1]})'); ax.set_xticks(ks); ax.grid(alpha=.3)
    ax.set_xlabel('Число итераций k'); ax.set_ylabel('P(k)'); ax.legend(fontsize=6.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.22))
plt.tight_layout(); plt.savefig('fig/t7_groups.png', dpi=160); plt.close()
# вариант 12 отдельно
v = 12; w = STATES[v - 1]; n = len(w)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(ks, R['curves'][v]['exact'], 'o', mfc='none', mec='#1f4e9c', ms=9, label='$P_{точн}(k)$')
ax.plot(ks, R['curves'][v]['exp'], 's-', color='#c0392b', ms=5, lw=1, label='$P_{эксп}(k)$, 1024 shots')
fine = np.linspace(0, KMAX, 400); ax.plot(fine, np.sin((2 * fine + 1) * np.arcsin(1 / 8)) ** 2, '-', color='#bbbbbb', lw=2, zorder=0, label='теория')
ax.set_xticks(ks); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_xlabel('Число итераций k'); ax.set_ylabel('P(k)')
ax.set_title(f'Вариант 12: N = 64, |w⟩ = |{w}⟩'); plt.tight_layout(); plt.savefig('fig/t7_v12.png', dpi=170); plt.close()

# ---------- 7.4 шум (CX), p1 = 0
BASIS = ['cx', 'u']
from qiskit import QuantumCircuit, transpile
from qiskit_aer.noise import NoiseModel, depolarizing_error
def noisy_curve(n, w, p2, G_t):
    nm = NoiseModel(basis_gates=BASIS)
    if p2 > 0: nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    s = AerSimulator(method='density_matrix', noise_model=nm)
    out = []; circs = []
    for k in range(KMAX + 1):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(k): qc.compose(G_t, inplace=True)
        qc = transpile(qc, basis_gates=BASIS, optimization_level=0)       # H -> u; G уже в базисе
        qc.save_probabilities_dict()
        circs.append(qc)
    res = s.run(circs).result()
    return [float(res.data(k)['probabilities'].get(int(w, 2), 0.0)) for k in range(KMAX + 1)]
R['noise'] = {}
for v in (1, 12):
    w = STATES[v - 1]; n = len(w); N = 2 ** n
    G = iteration_circuit(n, [w])
    G_t = transpile(G, basis_gates=BASIS, optimization_level=1, seed_transpiler=12)
    ncx = G_t.count_ops().get('cx', 0); dep = G_t.depth(); ncx_nat = G.count_ops()
    R['noise'][v] = dict(n=n, w=w, cx_per_iter=ncx, depth_per_iter=dep, curves={}, native_ops={k: int(c) for k, c in ncx_nat.items()})
    for p2 in (0, 0.005, 0.02):
        P = noisy_curve(n, w, p2, G_t); R['noise'][v]['curves'][str(p2)] = P
        print('noise v', v, 'p2', p2, 'kopt', int(np.argmax(P)), 'Pmax', round(max(P), 4), round(time.time() - t, 1))
    print('  cx/iter', ncx, 'depth/iter', dep)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
for ax, v in zip(axes, (1, 12)):
    nz = R['noise'][v]
    for p2, c in zip((0, 0.005, 0.02), ('#1f4e9c', '#e67e22', '#c0392b')):
        P = nz['curves'][str(p2)]; ax.plot(ks, P, 'o-', color=c, ms=4, label=f'p₂ = {p2}'.replace('.', ','))
        ax.plot(int(np.argmax(P)), max(P), '*', color=c, ms=13)
    ax.set_title(f"Вариант {v}: N = 2^{nz['n']}, |{nz['w']}⟩, CX/итерация = {nz['cx_per_iter']}", fontsize=10)
    ax.set_xticks(ks); ax.grid(alpha=.3); ax.set_xlabel('Число итераций k'); ax.set_ylabel('P(k)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig/t7_noise.png', dpi=170); plt.close()
json.dump(R, open('results_t7.json', 'w'), indent=1)
print('done', round(time.time() - t, 1))
