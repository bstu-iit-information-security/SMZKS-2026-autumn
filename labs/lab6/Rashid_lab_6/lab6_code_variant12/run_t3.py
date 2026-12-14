import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'

P1 = 0.001; P2S = [0, 0.001, 0.005, 0.01, 0.02]; SHOTS = 4000
BASIS = ['cx', 'u']
inputs = list(np.ndindex(2,2,2,2,2))

def noise_model(p1, p2):
    nm = NoiseModel(basis_gates=BASIS)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['u'])
    if p2 > 0: nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm

def compile_all(F):
    circs = []
    for bits in inputs:
        qc = QuantumCircuit(F.num_qubits, F.num_qubits)
        for q, b in enumerate(bits):
            if b: qc.x(q)
        qc.compose(F, inplace=True)
        qc.measure(range(F.num_qubits), range(F.num_qubits))
        circs.append(transpile(qc, basis_gates=BASIS, optimization_level=0))
    return circs

variants = {'base': build_F_base(), 'opt': build_F_opt(), 'opt2': build_F_opt2()}
R = {'p1': P1, 'p2': P2S, 'shots': SHOTS, 'variants': {}}
t = time.time()
for name, F in variants.items():
    circs = compile_all(F)
    ncx = circs[0].count_ops().get('cx', 0); n1q = circs[0].count_ops().get('u', 0)
    fracs = []; fulls = []
    for p2 in P2S:
        sim = AerSimulator(method='density_matrix', noise_model=noise_model(P1, p2), seed_simulator=12)
        res = sim.run(circs, shots=SHOTS).result()
        good = 0; full = 0
        for i, bits in enumerate(inputs):
            counts = res.get_counts(i); nq = F.num_qubits
            exp = list(bits) + [F_classic(*bits)] + [0] * (nq - 6)       # ожидаемое состояние всех кубитов
            exp_key = ''.join(str(b) for b in exp[::-1])
            for key, c in counts.items():
                if int(key[::-1][OUT]) == F_classic(*bits): good += c
                if key == exp_key: full += c
        fracs.append(good / (SHOTS * len(inputs))); fulls.append(full / (SHOTS * len(inputs)))
    R['variants'][name] = dict(ncx=ncx, n1q=n1q, depth=circs[0].depth(), frac=fracs, full=fulls)
    print(name, 'cx', ncx, '1q', n1q, [round(f, 4) for f in fracs], 'FULL', [round(f, 4) for f in fulls], round(time.time() - t, 1))

# оценка: r = -ln(2P-1)/(Ncx * p2) -- если P ~ 1/2 + 1/2 exp(-r*Ncx*p2), то r почти постоянна
for name, v in R['variants'].items():
    v['r'] = []
    for p2, f in zip(P2S, v['frac']):
        if p2 > 0 and f > 0.5:
            v['r'].append(-np.log(2 * f - 1) / (v['ncx'] * p2))
        else: v['r'].append(None)
    print(name, 'r =', [None if x is None else round(x, 3) for x in v['r']])

lab = {'base': 'Базовая (9 кубитов)', 'opt': 'Оптимизированная (6 кубитов)', 'opt2': 'Доп. вариант (2 CCX)'}
col = {'base': '#c0392b', 'opt': '#1f4e9c', 'opt2': '#27ae60'}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for name, v in R['variants'].items():
    ax[0].plot(np.array(P2S) * 100, np.array(v['frac']) * 100, 'o-', color=col[name], label=f"{lab[name]}, CX = {v['ncx']}")
ax[0].set_xlabel('Вероятность ошибки CX, p₂, %'); ax[0].set_ylabel('Доля правильных ответов, %')
ax[0].set_title('Выход F верен (все 32 входа)', fontsize=10); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
for name, v in R['variants'].items():
    ax[1].plot(np.array(P2S) * 100, np.array(v['full']) * 100, 'o-', color=col[name], label=f"{lab[name]}")
ax[1].set_xlabel('Вероятность ошибки CX, p₂, %'); ax[1].set_ylabel('Доля, %')
ax[1].set_title('Строгая метрика (F верно, вспом. = 0, входы целы)', fontsize=10); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig/t3_noise.png', dpi=170); plt.close()
json.dump(R, open('results_t3.json', 'w'), indent=1)
