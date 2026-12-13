import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="qiskit")

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

sim = AerSimulator()
print("=" * 60)
print("Qiskit готов. ВАРИАНТ 7")
print("=" * 60)

print("\n===== ЗАДАНИЕ 1 =====")


def full_adder(A, B, X, measure=False):
    qc = QuantumCircuit(5, 2 if measure else 0)
    if A: qc.x(0)
    if B: qc.x(1)
    if X: qc.x(2)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(2, 3)
    qc.ccx(0, 1, 4)
    qc.cx(0, 1)
    qc.ccx(1, 2, 4)
    qc.cx(0, 1)
    if measure:
        qc.measure(3, 0)
        qc.measure(4, 1)
    return qc


qc = full_adder(1, 0, 1)
sv = Statevector(qc)
nz = {k: v for k, v in sv.to_dict().items() if abs(v) > 1e-9}
print("1.1 Statevector:", nz)

qc_m = full_adder(1, 0, 1, measure=True)
res = sim.run(transpile(qc_m, sim), shots=1024).result().get_counts()
print("1.1 Counts (S,C):", res)

truth = {(0, 0, 0): (0, 0), (0, 0, 1): (1, 0), (0, 1, 0): (1, 0), (0, 1, 1): (0, 1),
         (1, 0, 0): (1, 0), (1, 0, 1): (0, 1), (1, 1, 0): (0, 1), (1, 1, 1): (1, 1)}


def measure_adder(A, B, X):
    qc = full_adder(A, B, X, measure=True)
    counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    best = max(counts, key=counts.get)
    C, S = int(best[0]), int(best[1])
    return S, C


rows = []
for (A, B, X), (Se, Ce) in truth.items():
    S, C = measure_adder(A, B, X)
    assert (S, C) == (Se, Ce), f"FAIL {A}{B}{X}"
    rows.append((A, B, X, Se, Ce, S, C, "OK"))
print("1.2 Таблица истинности (фрагмент):")
print(pd.DataFrame(rows, columns=["A", "B", "X", "S_exp", "C_exp", "S", "C", "status"]).head(3).to_string(index=False))


def full_adder_halfadders(A, B, X, measure=False):
    qc = QuantumCircuit(9, 2 if measure else 0)
    S1, C1, C2, T = 5, 6, 7, 8
    if A: qc.x(0)
    if B: qc.x(1)
    if X: qc.x(2)
    qc.cx(0, S1)
    qc.cx(1, S1)
    qc.ccx(0, 1, C1)
    qc.cx(2, 3)
    qc.cx(S1, 3)
    qc.ccx(S1, 2, C2)
    qc.cx(C1, 4)
    qc.cx(C2, 4)
    qc.ccx(C1, C2, T)
    qc.cx(T, 4)
    if measure:
        qc.measure(3, 0)
        qc.measure(4, 1)
    return qc


for (A, B, X), (Se, Ce) in truth.items():
    qc = full_adder_halfadders(A, B, X, measure=True)
    counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    best = max(counts, key=counts.get)
    C, S = int(best[0]), int(best[1])
    assert (S, C) == (Se, Ce), f"FAIL halfadder {A}{B}{X} got {(S, C)} exp {(Se, Ce)}"
print("1.3 Полусуммчики: все 8 наборов OK")


def metrics(qc, label):
    t = transpile(qc, basis_gates=['u', 'cx', 'ccx'], optimization_level=0)
    ops = t.count_ops()
    print(f" {label}: qubits={t.num_qubits}, CX={ops.get('cx', 0)}, CCX={ops.get('ccx', 0)}, depth={t.depth()}")


metrics(full_adder(1, 0, 1), "Прямая (5 кубит)")
metrics(full_adder_halfadders(1, 0, 1), "Полусуммчики (9 кубит)")


def ripple_carry_adder(n_bits, a=0, b=0):
    n = n_bits
    qc = QuantumCircuit(4 * n + 1)
    A = list(range(0, n))
    B = list(range(n, 2 * n))
    S = list(range(2 * n, 3 * n))
    C = list(range(3 * n, 4 * n + 1))
    for i in range(n):
        if (a >> i) & 1: qc.x(A[i])
        if (b >> i) & 1: qc.x(B[i])
    for i in range(n):
        qc.cx(A[i], S[i])
        qc.cx(B[i], S[i])
        qc.cx(C[i], S[i])
        qc.ccx(A[i], B[i], C[i + 1])
        qc.cx(A[i], B[i])
        qc.ccx(B[i], C[i], C[i + 1])
        qc.cx(A[i], B[i])
    return qc, A, B, S, C


def run_adder(a, b, n_bits):
    qc, A, B, S, C = ripple_carry_adder(n_bits, a, b)
    sv = Statevector(qc)
    nz = np.where(np.abs(sv.data) > 1e-9)[0]
    assert len(nz) == 1, f"недетерминированное состояние a={a}, b={b}: {nz}"
    idx = int(nz[0])
    s_val = sum(((idx >> S[i]) & 1) << i for i in range(n_bits))
    c_val = (idx >> C[n_bits]) & 1
    return s_val, c_val


fails = 0
for a in range(16):
    for b in range(16):
        s, c = run_adder(a, b, 4)
        if s + (c << 4) != a + b:
            fails += 1
            if fails <= 5:
                print(f" FAIL a={a} b={b} got {s + (c << 4)} exp {a + b}")
print(f"1.4 4-бит: 256 пар проверено, ошибок: {fails}")
for nbits in [2, 3, 4]:
    qc, *_ = ripple_carry_adder(nbits)
    metrics(qc, f"ripple n={nbits}")

print("\n===== ЗАДАНИЕ 2 =====")


def F_classical(a, b, c, d):
    return (a & b) | (c & d) | (a & c)


def build_F_basic(A, B, C, D, measure=True):
    qc = QuantumCircuit(9, 1 if measure else 0)
    for i, v in enumerate([A, B, C, D]):
        if v: qc.x(i)

    qc.ccx(0, 1, 4)
    qc.ccx(2, 3, 5)
    qc.ccx(0, 2, 6)

    qc.cx(4, 7)
    qc.cx(5, 7)
    qc.ccx(4, 5, 7)

    qc.cx(7, 8)
    qc.cx(6, 8)
    qc.ccx(7, 6, 8)

    qc.ccx(4, 5, 7)
    qc.cx(5, 7)
    qc.cx(4, 7)

    qc.ccx(0, 2, 6)
    qc.ccx(2, 3, 5)
    qc.ccx(0, 1, 4)

    if measure: qc.measure(8, 0)
    return qc


def build_F_opt(A, B, C, D, measure=True):
    qc = QuantumCircuit(7, 1 if measure else 0)
    for i, v in enumerate([A, B, C, D]):
        if v: qc.x(i)

    qc.ccx(1, 2, 4)
    qc.cx(1, 4)
    qc.cx(2, 4)

    qc.ccx(0, 4, 5)

    qc.cx(2, 4)
    qc.cx(1, 4)
    qc.ccx(1, 2, 4)

    qc.ccx(2, 3, 4)

    qc.cx(5, 6)
    qc.cx(4, 6)
    qc.ccx(5, 4, 6)

    qc.ccx(2, 3, 4)

    qc.ccx(1, 2, 4)
    qc.cx(1, 4)
    qc.cx(2, 4)
    qc.ccx(0, 4, 5)
    qc.cx(2, 4)
    qc.cx(1, 4)
    qc.ccx(1, 2, 4)

    if measure: qc.measure(6, 0)
    return qc


def eval_circuit(builder, *args, shots=200):
    qc = builder(*args, measure=True)
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    return int(max(counts, key=counts.get))


rows2 = []
for a in range(2):
    for b in range(2):
        for c in range(2):
            for d in range(2):
                exp = F_classical(a, b, c, d)
                gb = eval_circuit(build_F_basic, a, b, c, d)
                go = eval_circuit(build_F_opt, a, b, c, d)
                assert gb == go == exp, f"FAIL {a}{b}{c}{d}"
                rows2.append((a, b, c, d, exp, gb, go, "OK"))
print("2. Таблица всех 16 входов:")
print(pd.DataFrame(rows2, columns=["A", "B", "C", "D", "F_class", "F_basic", "F_opt", "status"]).head(5).to_string(
    index=False))

for a in range(2):
    for b in range(2):
        for c in range(2):
            for d in range(2):
                qc = build_F_basic(a, b, c, d, measure=False)
                sv = Statevector(qc)
                for i, amp in enumerate(sv.data):
                    if abs(amp) > 1e-9:
                        assert ((i >> 4) & 1) == 0 and ((i >> 5) & 1) == 0 and ((i >> 6) & 1) == 0 and (
                                    (i >> 7) & 1) == 0, f"ancilla dirty for basic {a}{b}{c}{d}"
print("2. Ancilla чистая для всех 16 входов")
metrics(build_F_basic(1, 0, 1, 0, measure=False), "F базовая")
metrics(build_F_opt(1, 0, 1, 0, measure=False), "F оптим.")

print("\n===== ЗАДАНИЕ 3 =====")


def build_noise_model(p2):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ['u', 'x', 'h'])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm


def fidelity_under_noise(builder, p2, shots=400):
    backend = AerSimulator(noise_model=build_noise_model(p2))
    total_shots = correct_shots = 0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    qc = builder(a, b, c, d, measure=True)
                    t = transpile(qc, backend, basis_gates=['u', 'cx'])
                    counts = backend.run(t, shots=shots).result().get_counts()
                    exp_bit = str(F_classical(a, b, c, d))
                    correct_shots += counts.get(exp_bit, 0)
                    total_shots += shots
    return correct_shots / total_shots


p2_list = [0, 0.001, 0.005, 0.01, 0.02]
plt.figure()
for label, builder in [("basic", build_F_basic), ("opt", build_F_opt)]:
    ys = [fidelity_under_noise(builder, p) for p in p2_list]
    print(f"3. {label}: {[f'{y:.3f}' for y in ys]}")
    plt.plot(p2_list, ys, 'o-', label=label)
plt.xlabel("p2")
plt.ylabel("fidelity")
plt.legend()
plt.grid()
plt.title("Задание 3: доля правильных ответов")
plt.show()

print("\n===== ЗАДАНИЕ 4 =====")


def build_oracle(n, marked):
    qc = QuantumCircuit(n)
    for i, bit in enumerate(reversed(marked)):
        if bit == '0':
            qc.x(i)
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    for i, bit in enumerate(reversed(marked)):
        if bit == '0':
            qc.x(i)
    return qc


def build_diffuser(n):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc


for n in [2, 3, 4, 5]:
    for idx in range(2 ** n):
        marked = format(idx, f'0{n}b')
        U = Operator(build_oracle(n, marked)).data
        for j in range(2 ** n):
            col = U[:, j]
            nz_idx = np.where(np.abs(col) > 1e-9)[0]
            assert len(nz_idx) == 1 and nz_idx[0] == j
            expect = -1 if j == idx else 1
            assert np.isclose(col[j].real, expect)
    print(f"4.1 oracle n={n}: все {2 ** n} состояний OK")

for n in [2, 3, 4]:
    N = 2 ** n
    s = np.ones(N) / np.sqrt(N)
    M_ref = 2 * np.outer(s, s.conj()) - np.eye(N)
    M_got = Operator(build_diffuser(n)).data
    ratio = M_got / M_ref
    mask = np.abs(M_ref) > 1e-9
    phase = ratio[mask][0]
    assert np.allclose(M_got, phase * M_ref, atol=1e-9)
    print(f"4.2 diffuser n={n}: = ({phase.real:.3f}) * (2|s><s|-I)")


def grover_circuit(n, marked, k):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(k):
        qc.compose(build_oracle(n, marked), inplace=True)
        qc.compose(build_diffuser(n), inplace=True)
    return qc


n, marked = 3, "101"
theta = np.arcsin(1 / np.sqrt(2 ** n))
for k in [1, 2]:
    sv = Statevector(grover_circuit(n, marked, k))
    pw = abs(sv.data[int(marked, 2)]) ** 2
    pth = np.sin((2 * k + 1) * theta) ** 2
    print(f"4.3 k={k}: P={pw:.6f}, theory={pth:.6f}")
    assert np.isclose(pw, pth, atol=1e-6)

print("\n===== ЗАДАНИЕ 5 =====")

n5, marked5 = 7, "1010011"
theta5 = np.arcsin(1 / np.sqrt(2 ** n5))


def P5_exact(k):
    sv = Statevector(grover_circuit(n5, marked5, k))
    return abs(sv.data[int(marked5, 2)]) ** 2


def P5_exp(k, shots=1024, seed=None):
    qc = grover_circuit(n5, marked5, k)
    qc.measure_all()
    backend = AerSimulator()
    counts = backend.run(transpile(qc, backend), shots=shots, seed_simulator=seed).result().get_counts()
    return counts.get(marked5, 0) / shots


ks5 = list(range(16))
P_th5 = [np.sin((2 * k + 1) * theta5) ** 2 for k in ks5]
P_ex5 = [P5_exact(k) for k in ks5]
P_em5 = [P5_exp(k, seed=42) for k in ks5]

k_theor5 = int(np.floor(np.pi / 4 * np.sqrt(2 ** n5)))
k_exact5 = int(np.argmax(P_ex5))
print(f"5. k_theor={k_theor5}, k_exact={k_exact5}, max P={max(P_ex5):.4f}")

plt.figure()
plt.plot(ks5, P_th5, 'k-', label="theory")
plt.plot(ks5, P_ex5, 'r--', label="exact")
plt.plot(ks5, P_em5, 'bo', label="exp 1024")
plt.xlabel("k")
plt.ylabel("P(|w>)")
plt.legend()
plt.grid()
plt.title("Задание 5")
plt.show()

shots_levels = [16, 64, 256, 1024]
frac = []
for sh in shots_levels:
    match = 0
    for seed in range(20):
        Pl = [P5_exp(k, shots=sh, seed=seed * 100 + k) for k in ks5]
        match += (int(np.argmax(Pl)) == k_exact5)
    frac.append(match / 20)
print("5. shots vs доля совпадений:", dict(zip(shots_levels, frac)))

plt.figure()
plt.plot(shots_levels, frac, 'o-')
plt.xscale('log')
plt.xlabel("shots")
plt.ylabel("доля совпадений")
plt.grid()
plt.title("Задание 5: влияние shots")
plt.show()

print("\n===== ЗАДАНИЕ 6 =====")

n6 = 6
rng = np.random.default_rng(12345)


def build_oracle_multi(n, marked_list):
    qc = QuantumCircuit(n)
    for m in marked_list:
        qc.compose(build_oracle(n, m), inplace=True)
    return qc


def grover_multi(n, marked_list, k):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(k):
        qc.compose(build_oracle_multi(n, marked_list), inplace=True)
        qc.compose(build_diffuser(n), inplace=True)
    return qc


def P_multi(n, marked_list, k):
    sv = Statevector(grover_multi(n, marked_list, k))
    return sum(abs(sv.data[int(m, 2)]) ** 2 for m in marked_list)


rows6 = []
for M in [1, 2, 3, 4, 8]:
    ml = [format(i, f'0{n6}b') for i in rng.choice(2 ** n6, size=M, replace=False)]
    Ps = [P_multi(n6, ml, k) for k in range(16)]
    k_first = next(k for k in range(1, 15) if Ps[k] > Ps[k - 1] and Ps[k] > Ps[k + 1])
    k_th = int(np.floor(np.pi / 4 * np.sqrt(2 ** n6 / M)))
    rows6.append((M, k_th, k_first, round(Ps[k_first], 4)))
print(pd.DataFrame(rows6, columns=["M", "k_theor", "k_first_max", "P_at_max"]).to_string(index=False))

for M in [2 ** n6 // 2, 3 * 2 ** n6 // 4]:
    ml = [format(i, f'0{n6}b') for i in rng.choice(2 ** n6, size=M, replace=False)]
    Ps = [P_multi(n6, ml, k) for k in range(16)]
    print(f"6. M={M}: k_best={int(np.argmax(Ps))}, P={max(Ps):.4f}")

print("\n===== ЗАДАНИЕ 7 =====")

n7, marked7 = 5, "10010"
theta7 = np.arcsin(1 / np.sqrt(2 ** n7))


def P7_exact(k):
    sv = Statevector(grover_circuit(n7, marked7, k))
    return abs(sv.data[int(marked7, 2)]) ** 2


def P7_exp(k, shots=1024, seed=None):
    qc = grover_circuit(n7, marked7, k)
    qc.measure_all()
    backend = AerSimulator()
    counts = backend.run(transpile(qc, backend), shots=shots, seed_simulator=seed).result().get_counts()
    return counts.get(marked7, 0) / shots


ks7 = list(range(16))
P_th7 = [np.sin((2 * k + 1) * theta7) ** 2 for k in ks7]
P_ex7 = [P7_exact(k) for k in ks7]
P_em7 = [P7_exp(k, seed=7) for k in ks7]

k_theor7 = int(np.floor(np.pi / 4 * np.sqrt(2 ** n7)))
k_exact7 = int(np.argmax(P_ex7))
k_exp7 = int(np.argmax(P_em7))
print(f"7. k_theor={k_theor7}, k_exact={k_exact7}, k_exp={k_exp7}, max P_exact={max(P_ex7):.4f}")
print(pd.DataFrame(
    {"k": ks7, "P_th": np.round(P_th7, 4), "P_exact": np.round(P_ex7, 4), "P_exp": np.round(P_em7, 4)}).to_string(
    index=False))

plt.figure()
plt.plot(ks7, P_th7, 'k-', label="theory")
plt.plot(ks7, P_ex7, 'r--', label="exact")
plt.plot(ks7, P_em7, 'bo', label="exp")
plt.xlabel("k")
plt.ylabel("P(|10010>)")
plt.legend()
plt.grid()
plt.title("Задание 7: вариант 7")
plt.show()


def P7_noisy(k, p2, shots=1024, seed=0):
    backend = AerSimulator(noise_model=build_noise_model(p2))
    qc = grover_circuit(n7, marked7, k)
    qc.measure_all()
    t = transpile(qc, backend, basis_gates=['u', 'cx'])
    counts = backend.run(t, shots=shots, seed_simulator=seed).result().get_counts()
    return counts.get(marked7, 0) / shots


plt.figure()
plt.plot(ks7, P_ex7, 'k--', label="noiseless")
for p2 in [0.005, 0.02]:
    vals = [P7_noisy(k, p2, seed=11) for k in ks7]
    print(f"7. p2={p2}: k_best={int(np.argmax(vals))}, P_max={max(vals):.4f}")
    plt.plot(ks7, vals, 'o-', label=f"p2={p2}")
plt.xlabel("k")
plt.ylabel("P(|10010>)")
plt.legend()
plt.grid()
plt.title("Задание 7: шум")
plt.show()

print("\n=== ВСЁ ГОТОВО ===")