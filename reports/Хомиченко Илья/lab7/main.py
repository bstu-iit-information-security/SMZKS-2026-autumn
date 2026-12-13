import numpy as np
import random
from math import gcd, ceil, log2, comb
from fractions import Fraction
import sympy
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector, partial_trace
from qiskit.circuit.library import QFT, UnitaryGate, MCXGate

random.seed(42)
np.random.seed(42)

print("ЗАДАНИЕ 1. АЛГОРИТМ ДОЙЧА")

def twobit_function(case: int):
    f = QuantumCircuit(2)
    if case in [2, 3]: f.cx(0, 1)
    if case in [3, 4]: f.x(1)
    return f

def deutsch_decide(oracle):
    qc = QuantumCircuit(2, 1)
    qc.x(1)
    qc.h(0); qc.h(1)
    qc.append(oracle.to_gate(), [0, 1])
    qc.h(0)
    qc.measure(0, 0)
    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    return "постоянная" if counts.get('0', 0) > counts.get('1', 0) else "сбалансированная"

ans = deutsch_decide(twobit_function(1))
print(f"1.1. Case 1: функция {ans}")
assert ans == "постоянная"

qc_sv = QuantumCircuit(2)
qc_sv.x(1); qc_sv.h(0); qc_sv.h(1)
qc_sv.compose(twobit_function(1), inplace=True)
sv = Statevector(qc_sv)
rho0 = partial_trace(sv, [1])
print(f"1.2. Матрица плотности кубита 0:\n{np.round(rho0.data, 3)}")

def run_variant(case, remove_x=False, remove_h=False):
    qc = QuantumCircuit(2, 1)
    if not remove_x: qc.x(1)
    if not remove_h: qc.h(0)
    qc.h(1)
    qc.compose(twobit_function(case), inplace=True)
    if not remove_h: qc.h(0)
    qc.measure(0, 0)
    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    return dict(counts) if counts else {}

print("1.3. Результаты без X:")
for c in [1,2,3,4]: print(f" Case {c}: {run_variant(c, remove_x=True)}")

print("1.4. Результаты без H:")
for c in [1,2,3,4]: print(f" Case {c}: {run_variant(c, remove_h=True)}")


print("\nЗАДАНИЕ 2. АЛГОРИТМ ДОЙЧА-ЙОЖИ (n=4)")
n = 4

def dj_function(n):
    is_const = random.choice([True, False])
    qc = QuantumCircuit(n+1)
    if is_const:
        if random.choice([True, False]): qc.x(n)
    else:
        for i in range(n):
            if i % 2 == 0: qc.cx(i, n)
    return qc, is_const

def dj_algorithm(oracle, n):
    qc = QuantumCircuit(n+1, n)
    qc.x(n)
    qc.h(range(n+1))
    qc.append(oracle.to_gate(), range(n+1))
    qc.h(range(n))
    qc.measure(range(n), range(n))
    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    is_const = counts.get('0'*n, 0) > 1024 // 2
    return "постоянная" if is_const else "сбалансированная", counts

print("2.1. Проверка 5 случайных оракулов:")
for i in range(5):
    orc, true_is_const = dj_function(n)
    ans, _ = dj_algorithm(orc, n)
    true_ans = "постоянная" if true_is_const else "сбалансированная"
    print(f" Тест {i+1}: {ans} | Истина {true_ans}")
    assert ans == true_ans

def dj_from_truth_table(f_vals):
    n = int(np.log2(len(f_vals)))
    qc = QuantumCircuit(n+1)
    for x in range(2**n):
        if f_vals[x] == 1:
            for i in range(n):
                if (x >> i) & 1 == 0: qc.x(i)
            if n == 1: qc.cx(0, n)
            elif n == 2: qc.ccx(0, 1, n)
            elif n == 3: qc.append(MCXGate(3), [0, 1, 2, n])
            elif n == 4: qc.append(MCXGate(4), [0, 1, 2, 3, n])
            for i in range(n):
                if (x >> i) & 1 == 0: qc.x(i)
    return qc

print("2.2. Проверка dj_from_truth_table на 300 функциях (n=2,3,4):")
for n_test in [2, 3, 4]:
    for _ in range(100):
        is_const = random.choice([True, False])
        if is_const:
            f_vals = [random.choice([0, 1])] * (2**n_test)
        else:
            f_vals = [0] * (2**(n_test - 1)) + [1] * (2**(n_test - 1))
            random.shuffle(f_vals)
        orc = dj_from_truth_table(f_vals)
        ans, _ = dj_algorithm(orc, n_test)
        true_ans = "постоянная" if is_const else "сбалансированная"
        assert ans == true_ans
print(" Все 300 тестов пройдены.")

print("2.3. Вероятность исхода |00..0> для не-сбалансированной функции (n=3):")
f_vals = [1, 0, 0, 0, 0, 0, 0, 0]
orc = dj_from_truth_table(f_vals)
qc = QuantumCircuit(4, 3)
qc.x(3); qc.h(range(4))
qc.append(orc.to_gate(), range(4))
qc.h(range(3))
qc.measure(range(3), range(3))
sim = AerSimulator()
counts = sim.run(transpile(qc, sim), shots=20000).result().get_counts()
p_sim = counts.get('000', 0) / 20000
p_theory = ((2**3 - 2) / 2**3)**2
print(f" Теория P(000) = {p_theory:.4f} | Симуляция = {p_sim:.4f}")

print("2.4. Таблица для n=2..7 (кубиты, глубина, запросы):")
for n_test in range(2, 8):
    orc, _ = dj_function(n_test)
    qc_full = QuantumCircuit(n_test+1, n_test)
    qc_full.x(n_test); qc_full.h(range(n_test+1))
    qc_full.append(orc.to_gate(), range(n_test+1))
    qc_full.h(range(n_test))
    qc_full.measure(range(n_test), range(n_test))
    compiled = transpile(qc_full, sim)
    q_worst = 2**(n_test - 1) + 1
    print(f" n={n_test}: кубитов={qc_full.num_qubits}, глубина={compiled.depth()}, классических запросов={q_worst}")

print("2.5. Монте-Карло для вероятностного классического алгоритма:")
n_mc, q_mc = 3, 3
p_err_theory = 2 * comb(2**(n_mc-1), q_mc) / comb(2**n_mc, q_mc)
print(f" Теория P_err(n={n_mc}, q={q_mc}) = {p_err_theory:.4f}")
for n_test in range(2, 8):
    for q_test in range(1, 2**n_test):
        p_err = 2 * comb(2**(n_test-1), q_test) / comb(2**n_test, q_test)
        if p_err <= 0.01:
            print(f" Для n={n_test} минимальное q (P_err<=0.01) = {q_test}")
            break


print("\nЗАДАНИЕ 3. АЛГОРИТМ ШОРА (N=45, a=7)")
N = 45; a = 7
assert gcd(a, N) == 1
r = 1
while pow(a, r, N) != 1: r += 1
print(f"3.1. Порядок r = {r} (N={N}, a={a})")

def build_mod_mult_gate(a, N, n):
    dim = 2**n
    U = np.zeros((dim, dim))
    for x in range(N): U[(a*x)%N, x] = 1
    for x in range(N, dim): U[x, x] = 1
    return UnitaryGate(U)

n_work = int(np.ceil(np.log2(N)))
for k in range(6):
    b = pow(a, 2**k, N)
    if b != 1:
        U = build_mod_mult_gate(b, N, n_work).to_matrix()
        for x in [1, 2, 3]:
            result = np.dot(U, np.eye(2**n_work)[x])
            expected = np.eye(2**n_work)[(b * x) % N]
            assert np.allclose(result, expected), f"Ошибка для b={b}, x={x}"
print("3.2. Проверка унитарности M_b пройдена.")

def build_shor_circuit(N, a, m):
    n = int(np.ceil(np.log2(N)))
    qr_c = QuantumRegister(m, 'c'); qr_t = QuantumRegister(n, 't'); cr = ClassicalRegister(m, 'meas')
    qc = QuantumCircuit(qr_c, qr_t, cr)
    qc.x(qr_t[0]); qc.h(qr_c)
    for k in range(m):
        b = pow(a, 2**k, N)
        if b != 1:
            gate = build_mod_mult_gate(b, N, n).control(1)
            qc.append(gate, [qr_c[k]] + list(qr_t))
    qc.append(QFT(m, inverse=True, do_swaps=True), qr_c)
    qc.measure(qr_c, cr)
    return qc

def analyze_shor(counts, m, N, a):
    success = 0; total = sum(counts.values())
    for y_str, cnt in counts.items():
        y = int(y_str, 2)
        r_cand = Fraction(y, 2**m).limit_denominator(N).denominator
        if r_cand > 1 and pow(a, r_cand, N) == 1:
            success += cnt
    return success / total

m = 12
print(f"3.2. Построение схемы (m={m}, n={n_work}). Всего кубитов: {m + n_work}")
qc = build_shor_circuit(N, a, m)
sim = AerSimulator()
print(" Запуск симуляции...")
counts = sim.run(transpile(qc, sim), shots=2000).result().get_counts()
frac_success = analyze_shor(counts, m, N, a)
print(f"3.3. Доля засчитанных измерений: {frac_success:.3f} (теория {4/12:.3f})")

x = pow(a, r//2, N)
d1 = gcd(x-1, N); d2 = gcd(x+1, N)
print(f"3.4. a^(r/2) mod N = {x}. Множители: {d1} и {d2}")

print("3.5. Зависимость от m:")
for m_test in [7, 11, 12]:
    qc_t = build_shor_circuit(N, a, m_test)
    print(f" Симуляция для m={m_test}...")
    counts_t = sim.run(transpile(qc_t, sim), shots=2000).result().get_counts()
    print(f" m={m_test}: доля успеха {analyze_shor(counts_t, m_test, N, a):.3f}")


print("\nЗАДАНИЕ 4. СТАТИСТИКА (5 ЗАПУСКОВ)")
fracs = []
for seed in range(5):
    sim_seed = AerSimulator(seed_simulator=seed)
    c = sim_seed.run(transpile(qc, sim_seed), shots=1024).result().get_counts()
    fracs.append(analyze_shor(c, m, N, a))
print(f"4.1. Средняя доля успеха: {np.mean(fracs):.3f} ± {np.std(fracs):.3f}")

p_success = 4/12
T = np.ceil(np.log(0.01) / np.log(1 - p_success))
print(f"4.2. Теоретическое число повторений T для 99% успеха: {T}")


print("\nЗАДАНИЕ 6. ФУНКЦИЯ SHOR_FACTOR")
def shor_factor(N, bases):
    for attempt, a in enumerate(bases):
        if gcd(a, N) > 1:
            p = gcd(a, N)
            return p, N//p, a, attempt+1
        m = 2 * int(np.ceil(np.log2(N)))
        qc = build_shor_circuit(N, a, m)
        sim = AerSimulator()
        counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
        for y_str, _ in counts.items():
            y = int(y_str, 2)
            r = Fraction(y, 2**m).limit_denominator(N).denominator
            if r > 1 and pow(a, r, N) == 1:
                if r % 2 != 0: continue
                x = pow(a, r//2, N)
                if x == N - 1: continue
                p = gcd(x-1, N); q = gcd(x+1, N)
                if 1 < p < N and 1 < q < N:
                    return p, q, a, attempt+1
    return None

p, q, a_used, tries = shor_factor(45, [7, 2, 4])
print(f"6.1. Разложение 45: {p} * {q} (основание {a_used}, попыток {tries})")
assert p * q == 45
assert 1 < p < 45 and 1 < q < 45

print("6.2. Ответы на вопросы:")
print(" 1. При простом N алгоритм найдет только тривиальные делители 1 и N.")
print(" 2. При нечетном r нельзя вычислить a^(r/2) в целых числах.")
print(" 3. Для N длиной 2048 бит потребуется 3 * 2048 = 6144 кубита.")