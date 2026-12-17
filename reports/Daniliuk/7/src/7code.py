
# Лабораторная работа №7 — вариант 3
# Алгоритмы Дойча, Дойча — Йожи и Шора

import numpy as np
import random
from math import gcd, ceil, log2, comb
from fractions import Fraction

import sympy as sp
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector, partial_trace
from qiskit.circuit.library import QFTGate, UnitaryGate, MCXGate


# ------------------------------------------------------------
# Подготовка среды
# ------------------------------------------------------------

random.seed(42)
np.random.seed(42)

sim = AerSimulator()

N = 21
a = 2

n = ceil(log2(N))
m = 2 * n

print(f"Вариант 3: N={N}, a={a}, n={n}, m={m}")
print("Разложение N:", sp.factorint(N))
print("НОД(a, N) =", gcd(a, N))


# ------------------------------------------------------------
# Задание 1. Алгоритм Дойча
# ------------------------------------------------------------

def twobit_function(case: int):
    """Четыре оракула для функции одного входного бита."""

    if case not in (1, 2, 3, 4):
        raise ValueError("case должен быть от 1 до 4")

    f = QuantumCircuit(2, name=f"oracle_{case}")

    if case in (2, 3):
        f.cx(0, 1)

    if case in (3, 4):
        f.x(1)

    return f


def deutsch_circuit(oracle, remove_x=False, remove_first_h=False):
    qc = QuantumCircuit(2, 1)

    # Подготовка вспомогательного кубита
    if not remove_x:
        qc.x(1)

    # Начальный H входного кубита
    if not remove_first_h:
        qc.h(0)

    qc.h(1)

    # Оракул
    qc.append(oracle.to_gate(), [0, 1])

    # Финальный H входного кубита
    qc.h(0)

    qc.measure(0, 0)

    return qc


def deutsch_decide(oracle, return_circuit=False):
    qc = deutsch_circuit(oracle)

    result = sim.run(
        transpile(qc, sim),
        shots=1024
    ).result()

    counts = result.get_counts()

    answer = (
        "постоянная"
        if counts.get("0", 0) > counts.get("1", 0)
        else "сбалансированная"
    )

    if return_circuit:
        return answer, qc, counts

    return answer


def truth_table_2bit(case):
    return {
        1: [0, 0],
        2: [0, 1],
        3: [1, 0],
        4: [1, 1]
    }[case]


# Проверка оракула №3
oracle3 = twobit_function(3)

answer, deutsch_qc, counts = deutsch_decide(oracle3, True)

classical_type = (
    "постоянная"
    if len(set(truth_table_2bit(3))) == 1
    else "сбалансированная"
)

print("\nЗадание 1:")
print("Результат измерения:", counts)
print("Ответ алгоритма:", answer)
print("Классический ответ:", classical_type)

assert answer == classical_type
assert deutsch_qc.count_ops().get("oracle_3", 0) == 1

print("Число вызовов оракула:", deutsch_qc.count_ops().get("oracle_3", 0))


# ------------------------------------------------------------
# Задание 1.2. Редуцированное состояние
# ------------------------------------------------------------

qc_state = QuantumCircuit(2)

qc_state.x(1)
qc_state.h(0)
qc_state.h(1)

qc_state.compose(oracle3, inplace=True)

sv = Statevector(qc_state)
rho0 = partial_trace(sv, [1])

print("\nВектор состояния после оракула:")
print(np.round(sv.data, 4))

print("\nРедуцированная матрица плотности кубита 0:")
print(np.round(rho0.data, 4))

rho_minus = np.array([
    [0.5, -0.5],
    [-0.5, 0.5]
])

assert np.allclose(rho0.data, rho_minus)


# ------------------------------------------------------------
# Задания 1.3–1.4. Удаление вентилей X и H
# ------------------------------------------------------------

def run_deutsch_modified(case, remove_x=False, remove_first_h=False):

    qc = deutsch_circuit(
        twobit_function(case),
        remove_x=remove_x,
        remove_first_h=remove_first_h
    )

    counts = sim.run(
        transpile(qc, sim),
        shots=1024
    ).result().get_counts()

    measured = max(counts, key=counts.get)

    predicted = (
        "постоянная"
        if measured == "0"
        else "сбалансированная"
    )

    values = truth_table_2bit(case)

    true_type = (
        "постоянная"
        if len(set(values)) == 1
        else "сбалансированная"
    )

    return counts, predicted, true_type


print("\nБез вентиля X:")

for case in range(1, 5):
    c, pred, true = run_deutsch_modified(case, remove_x=True)

    print(
        f"Функция {case}: {c}; "
        f"ответ алгоритма={pred}; верный ответ={true}"
    )


print("\nБез первого вентиля H:")

for case in range(1, 5):
    c, pred, true = run_deutsch_modified(
        case,
        remove_first_h=True
    )

    print(
        f"Функция {case}: {c}; "
        f"ответ алгоритма={pred}; верный ответ={true}"
    )


# ------------------------------------------------------------
# Задание 1.5. Проверка оракулов
# ------------------------------------------------------------

for case in range(1, 5):

    vals = truth_table_2bit(case)

    expected = (
        "постоянная"
        if len(set(vals)) == 1
        else "сбалансированная"
    )

    assert deutsch_decide(twobit_function(case)) == expected


for _ in range(100):

    case = random.randint(1, 4)

    vals = truth_table_2bit(case)

    expected = (
        "постоянная"
        if len(set(vals)) == 1
        else "сбалансированная"
    )

    assert deutsch_decide(twobit_function(case)) == expected


print("\nВсе 4 оракула и 100 случайных проверок пройдены.")


# ------------------------------------------------------------
# Задание 2. Алгоритм Дойча — Йожи
# ------------------------------------------------------------

def dj_function(n):
    """Генератор постоянного или сбалансированного оракула."""

    is_const = random.choice([True, False])

    qc = QuantumCircuit(n + 1, name="dj_oracle")

    if is_const:

        if random.choice([True, False]):
            qc.x(n)

    else:

        chosen = random.sample(
            range(n),
            random.randint(1, n)
        )

        for i in chosen:
            qc.cx(i, n)

    return qc


def dj_algorithm(oracle, n, shots=1024):

    qc = QuantumCircuit(n + 1, n)

    qc.x(n)
    qc.h(range(n + 1))

    qc.append(oracle.to_gate(), range(n + 1))

    qc.h(range(n))
    qc.measure(range(n), range(n))

    counts = sim.run(
        transpile(qc, sim),
        shots=shots
    ).result().get_counts()

    is_const = counts.get("0" * n, 0) > shots / 2

    answer = (
        "постоянная"
        if is_const
        else "сбалансированная"
    )

    return answer, counts, qc


def oracle_truth_type(oracle, n):

    values = []

    for x in range(2 ** n):

        qc = QuantumCircuit(n + 1, 1)

        for bit in range(n):

            if (x >> bit) & 1:
                qc.x(bit)

        qc.append(oracle.to_gate(), range(n + 1))

        qc.measure(n, 0)

        counts = sim.run(
            transpile(qc, sim),
            shots=1
        ).result().get_counts()

        values.append(int(max(counts, key=counts.get)))

    if all(v == values[0] for v in values):
        return "постоянная"

    if sum(values) == 2 ** (n - 1):
        return "сбалансированная"

    return "несбалансированная"


n_dj = 4
rows = []

print("\nЗадание 2.1:")

for i in range(5):

    oracle = dj_function(n_dj)

    algorithm_answer, counts, _ = dj_algorithm(
        oracle,
        n_dj
    )

    true_type = oracle_truth_type(oracle, n_dj)

    rows.append((
        i + 1,
        counts,
        algorithm_answer,
        true_type,
        algorithm_answer == true_type
    ))

    assert algorithm_answer == true_type


for row in rows:
    print(row)

print("Все пять тестов совпали.")


# ------------------------------------------------------------
# Задание 2.2. Оракул по таблице истинности
# ------------------------------------------------------------

def dj_from_truth_table(f_vals):

    n_local = int(np.log2(len(f_vals)))

    if len(f_vals) != 2 ** n_local:
        raise ValueError("Длина таблицы должна быть степенью двойки")

    if any(v not in (0, 1) for v in f_vals):
        raise ValueError("Значения должны быть 0 или 1")

    qc = QuantumCircuit(
        n_local + 1,
        name="truth_table_oracle"
    )

    for x, value in enumerate(f_vals):

        if value == 0:
            continue

        zero_controls = [
            i for i in range(n_local)
            if ((x >> i) & 1) == 0
        ]

        for i in zero_controls:
            qc.x(i)

        if n_local == 1:
            qc.cx(0, n_local)
        else:
            qc.append(
                MCXGate(n_local),
                list(range(n_local)) + [n_local]
            )

        for i in zero_controls:
            qc.x(i)

    return qc


for n_test in (2, 3, 4):

    for _ in range(50):

        const_value = random.randint(0, 1)

        vals = [const_value] * (2 ** n_test)

        oracle = dj_from_truth_table(vals)

        ans, _, _ = dj_algorithm(oracle, n_test)

        assert ans == "постоянная"

    for _ in range(50):

        vals = (
            [0] * (2 ** (n_test - 1))
            + [1] * (2 ** (n_test - 1))
        )

        random.shuffle(vals)

        oracle = dj_from_truth_table(vals)

        ans, _, _ = dj_algorithm(oracle, n_test)

        assert ans == "сбалансированная"


print("\nПроверка пройдена: 300 тестов.")


# ------------------------------------------------------------
# Задание 2.3. Несбалансированные функции
# ------------------------------------------------------------

n_test = 3

print("\nЗадание 2.3:")

for weight in (1, 2, 3):

    vals = (
        [1] * weight
        + [0] * (2 ** n_test - weight)
    )

    random.shuffle(vals)

    oracle = dj_from_truth_table(vals)

    qc = QuantumCircuit(n_test + 1, n_test)

    qc.x(n_test)
    qc.h(range(n_test + 1))

    qc.append(oracle.to_gate(), range(n_test + 1))

    qc.h(range(n_test))
    qc.measure(range(n_test), range(n_test))

    counts = sim.run(
        transpile(qc, sim),
        shots=20000
    ).result().get_counts()

    p_sim = counts.get("0" * n_test, 0) / 20000

    p_theory = (
        (2 ** n_test - 2 * weight) / 2 ** n_test
    ) ** 2

    print(
        f"Число единиц={weight}: "
        f"P_theory={p_theory:.4f}, "
        f"P_sim={p_sim:.4f}"
    )


# ------------------------------------------------------------
# Задание 2.4. Сравнение количества запросов
# ------------------------------------------------------------

def p_error(n, q):

    total = comb(2 ** n, q)

    good = (
        comb(2 ** (n - 1), q)
        if q <= 2 ** (n - 1)
        else 0
    )

    return 2 * good / total if total else 0.0


ns = list(range(2, 8))
q_min = []

for nn in ns:

    q = 1

    while q <= 2 ** nn and p_error(nn, q) > 0.01:
        q += 1

    q_min.append(q)


print("\nЗадание 2.4:")
print(
    "n | кубитов | классический детерминированный "
    "| вероятностный q | квантовый"
)

for nn, q in zip(ns, q_min):

    print(
        nn,
        nn + 1,
        2 ** (nn - 1) + 1,
        q,
        1
    )


# Монте-Карло
n_mc, q_mc, trials = 3, 3, 50000

balanced = [0] * 4 + [1] * 4
errors = 0

for _ in range(trials):

    sample = random.sample(balanced, q_mc)

    if len(set(sample)) == 1:
        errors += 1


print(
    "P_err теория n=3,q=3:",
    p_error(n_mc, q_mc)
)

print(
    "P_err Монте-Карло:",
    errors / trials
)


plt.figure(figsize=(8, 5))

plt.plot(
    ns,
    [2 ** (nn - 1) + 1 for nn in ns],
    marker="o",
    label="Классический детерминированный"
)

plt.plot(
    ns,
    q_min,
    marker="o",
    label="Классический вероятностный"
)

plt.plot(
    ns,
    [1] * len(ns),
    marker="o",
    label="Квантовый Дойча — Йожи"
)

plt.xlabel("Число входных кубитов n")
plt.ylabel("Число запросов к оракулу")
plt.yscale("log")
plt.grid(True)
plt.legend()
plt.show()


# ------------------------------------------------------------
# Задание 3. Алгоритм Шора
# ------------------------------------------------------------

print("\nЗадание 3. Алгоритм Шора:")

n_work = ceil(log2(N))

r = next(
    r0 for r0 in range(1, N)
    if pow(a, r0, N) == 1
)

print("gcd(a,N) =", gcd(a, N))
print("Порядок r =", r)

x = pow(a, r // 2, N)

print("a^(r/2) mod N =", x)

d1 = gcd(x - 1, N)
d2 = gcd(x + 1, N)

print("d1 =", d1)
print("d2 =", d2)

assert gcd(a, N) == 1
assert r % 2 == 0
assert x != N - 1
assert 1 < d1 < N
assert 1 < d2 < N
assert d1 * d2 == N

print("Факторизация:", N, "=", d1, "*", d2)


# ------------------------------------------------------------
# Построение операторов модульного умножения
# ------------------------------------------------------------

def build_mod_mult_gate(b, N):

    n_local = ceil(log2(N))
    dim = 2 ** n_local

    U = np.zeros(
        (dim, dim),
        dtype=complex
    )

    for xx in range(N):
        U[(b * xx) % N, xx] = 1

    for xx in range(N, dim):
        U[xx, xx] = 1

    return UnitaryGate(
        U,
        label=f"M_{b}"
    )


# Проверка операторов
for k in range(2 * n_work):

    b = pow(a, 2 ** k, N)

    if b == 1:
        continue

    gate = build_mod_mult_gate(b, N)
    U = gate.to_matrix()

    for xx in range(N):

        basis = np.eye(
            2 ** n_work,
            dtype=complex
        )[:, xx]

        out = U @ basis

        expected = np.eye(
            2 ** n_work,
            dtype=complex
        )[:, (b * xx) % N]

        assert np.allclose(out, expected)


print("Проверка операторов M_b пройдена.")


# ------------------------------------------------------------
# Квантовая схема Шора
# ------------------------------------------------------------

def build_shor_circuit(N, a, m):

    n_local = ceil(log2(N))

    control = QuantumRegister(m, "c")
    target = QuantumRegister(n_local, "t")
    classical = ClassicalRegister(m, "meas")

    qc = QuantumCircuit(
        control,
        target,
        classical
    )

    qc.x(target[0])
    qc.h(control)

    for k in range(m):

        b = pow(a, 2 ** k, N)

        if b != 1:

            controlled_gate = build_mod_mult_gate(
                b,
                N
            ).control(1)

            qc.append(
                controlled_gate,
                [control[k]] + list(target)
            )

    qc.append(
        QFTGate(m).inverse(),
        list(control)
    )

    qc.measure(control, classical)

    return qc


def analyze_shor(counts, m, N, a):

    success = 0
    total = sum(counts.values())

    for bitstring, count in counts.items():

        y = int(bitstring.replace(" ", ""), 2)

        frac = Fraction(
            y,
            2 ** m
        ).limit_denominator(N)

        r_candidate = frac.denominator

        if (
            r_candidate > 1
            and pow(a, r_candidate, N) == 1
        ):
            success += count

    return success / total if total else 0


m = 2 * n_work

shor_qc = build_shor_circuit(N, a, m)

print("Кубитов в схеме:", shor_qc.num_qubits)

result = sim.run(
    transpile(shor_qc, sim),
    shots=2000
).result()

counts = result.get_counts()

p_hat = analyze_shor(
    counts,
    m,
    N,
    a
)

phi_r = int(sp.totient(r))
p_theory = phi_r / r

print("Доля успешных измерений:", round(p_hat, 4))
print("Теоретическое значение φ(r)/r:", p_theory)
print("Распределение измерений:", counts)


# ------------------------------------------------------------
# Задание 3.5. Зависимость от числа управляющих кубитов
# ------------------------------------------------------------

m_results = {}

for mm in (
    n_work + 1,
    2 * n_work - 1,
    2 * n_work
):

    qc_m = build_shor_circuit(N, a, mm)

    c_m = sim.run(
        transpile(qc_m, sim),
        shots=2000
    ).result().get_counts()

    m_results[mm] = analyze_shor(
        c_m,
        mm,
        N,
        a
    )


print("\nm | доля успеха | теория φ(r)/r")

for mm, pp in m_results.items():
    print(mm, round(pp, 4), round(p_theory, 4))


# ------------------------------------------------------------
# Задание 4. Статистика пяти независимых запусков
# ------------------------------------------------------------

fractions = []

for seed in range(5):

    seeded_sim = AerSimulator(
        seed_simulator=seed
    )

    c = seeded_sim.run(
        transpile(shor_qc, seeded_sim),
        shots=1024
    ).result().get_counts()

    fractions.append(
        analyze_shor(
            c,
            2 * n_work,
            N,
            a
        )
    )


mean_p = float(np.mean(fractions))
std_p = float(np.std(fractions, ddof=1))

T = ceil(
    np.log(0.01) / np.log(1 - p_theory)
)

print("\nЗадание 4:")
print(
    "Доли успеха пяти запусков:",
    [round(v, 4) for v in fractions]
)

print(f"Средняя доля: {mean_p:.4f} ± {std_p:.4f}")
print("Теория:", p_theory)
print("Повторов для вероятности ≥99%:", T)


# ------------------------------------------------------------
# Задание 6. Функция shor_factor
# ------------------------------------------------------------

def shor_factor(N, bases, shots=2048):

    for attempt, base in enumerate(bases, start=1):

        if gcd(base, N) > 1:

            factor = gcd(base, N)

            return (
                factor,
                N // factor,
                base,
                attempt
            )

        m_local = 2 * ceil(log2(N))

        qc = build_shor_circuit(
            N,
            base,
            m_local
        )

        local_sim = AerSimulator()

        cts = local_sim.run(
            transpile(qc, local_sim),
            shots=shots
        ).result().get_counts()

        for bitstring, _ in sorted(
            cts.items(),
            key=lambda item: item[1],
            reverse=True
        ):

            y = int(bitstring.replace(" ", ""), 2)

            r_candidate = Fraction(
                y,
                2 ** m_local
            ).limit_denominator(N).denominator

            if r_candidate <= 1:
                continue

            if pow(base, r_candidate, N) != 1:
                continue

            if r_candidate % 2:
                continue

            xx = pow(
                base,
                r_candidate // 2,
                N
            )

            if xx == N - 1:
                continue

            p = gcd(xx - 1, N)
            q = gcd(xx + 1, N)

            if (
                1 < p < N
                and 1 < q < N
                and p * q == N
            ):
                return p, q, base, attempt

    return None


factor_result = shor_factor(21, [2])

print("\nРезультат shor_factor:", factor_result)

assert factor_result is not None

p, q, base_used, attempts = factor_result

assert p * q == 21
assert 1 < p < 21
assert 1 < q < 21
assert sorted((p, q)) == [3, 7]

print(
    f"Проверка пройдена: {p} * {q} = 21; "
    f"основание {base_used}; попыток {attempts}."
)


# ------------------------------------------------------------
# Контрольные вопросы
# ------------------------------------------------------------

print("\nОтветы на контрольные вопросы:")

print(
    "1. Для простого N алгоритм не найдет нетривиальных "
    "делителей, так как их не существует."
)

print(
    "2. При нечетном порядке r стандартная формула "
    "Шора не дает нетривиальные множители."
)

print(
    "3. Для числа длиной 2048 бит по формуле 3n "
    "потребуется примерно 6144 кубита "
    "(без учета вспомогательных кубитов)."
)

print("\nВсе основные проверки завершены.")
