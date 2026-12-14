import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
R = {}
t = time.time()

# 4.1 оракул: проверка всех 2^n базисных состояний для всех возможных marked (n=2..5)
R['t41'] = {}
for n in (2, 3, 4, 5):
    N = 2 ** n; checked = 0
    for idx in range(N):
        w = format(idx, f'0{n}b')
        U = Operator(build_oracle(n, w)).data
        expected = np.eye(N); expected[idx, idx] = -1          # индекс Qiskit = int(w, 2)
        assert np.allclose(U, expected, atol=1e-12), (n, w)
        # поэлементная проверка действия на каждом базисном состоянии |x>
        for x in range(N):
            sv = Statevector.from_int(x, N).evolve(build_oracle(n, w))
            sign = -1 if x == idx else 1
            assert np.isclose(sv.data[x], sign)
            checked += 1
    R['t41'][n] = dict(oracles=N, checked_states=checked)
print('4.1 ok', R['t41'])
# пример порядка бит
w = '0110'; U = Operator(build_oracle(4, w)).data
R['t41_example'] = dict(marked=w, minus_index=int(np.where(np.isclose(np.diag(U), -1))[0][0]))
build_oracle(4, '0110').draw('mpl', filename='fig/t4_oracle0110.png', style='bw', scale=0.9)

# 4.2 диффузор: сравнение с 2|s><s| - I
R['t42'] = {}
for n in range(1, 7):
    N = 2 ** n
    s = np.ones(N) / np.sqrt(N)
    Us = 2 * np.outer(s, s) - np.eye(N)
    D = Operator(build_diffuser(n)).data
    exact_minus = np.allclose(D, -Us, atol=1e-12)
    exact_plain = np.allclose(D, Us, atol=1e-12)
    assert exact_minus and not exact_plain
    R['t42'][n] = dict(equals_minus_Us=bool(exact_minus), equals_Us=bool(exact_plain), max_dev=float(np.abs(D + Us).max()))
print('4.2 ok', R['t42'])
build_diffuser(3).draw('mpl', filename='fig/t4_diffuser3.png', style='bw', scale=0.9)

# 4.3 алгоритм Гровера n=3, M=1: P(k) vs sin^2((2k+1)theta)
n = 3; N = 8; th = np.arcsin(1 / np.sqrt(N)); w = '101'
R['t43'] = []
for k in (0, 1, 2, 3):
    p = p_marked(Statevector(grover_circuit(n, [w], k)), n, [w]); pt = float(np.sin((2 * k + 1) * th) ** 2)
    assert abs(p - pt) < 1e-10
    R['t43'].append(dict(k=k, p=p, theory=pt))
R['t43_theta'] = float(th)
print('4.3', R['t43'])
# дополнительно: другие n и marked
extra = []
rng = np.random.default_rng(12)
for n in (2, 3, 4, 5, 6):
    N = 2 ** n; w = format(int(rng.integers(N)), f'0{n}b'); th = np.arcsin(1 / np.sqrt(N))
    for k in (1, 2):
        p = p_marked(Statevector(grover_circuit(n, [w], k)), n, [w]); pt = np.sin((2 * k + 1) * th) ** 2
        assert abs(p - pt) < 1e-10; extra.append((n, w, k, float(p), float(pt)))
R['t43_extra'] = extra
grover_circuit(3, ['101'], 1, True).draw('mpl', filename='fig/t4_grover3.png', style='bw', scale=0.8)
json.dump(R, open('results_t4.json', 'w'), indent=1, default=str)
print('done', round(time.time() - t, 1))
