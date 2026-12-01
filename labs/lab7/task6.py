import math
from fractions import Fraction
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit_aer import AerSimulator
import sympy


def get_mod_mult_gate(a, N, n):
    dim = 2 ** n
    mat = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        if x < N:
            mat[(a * x) % N, x] = 1.0
        else:
            mat[x, x] = 1.0
    return UnitaryGate(mat, label=f"M_{a}")


def build_shor_circuit(a, N, n, m):
    qc = QuantumCircuit(m + n, m)
    qc.h(range(m))
    qc.x(m)
    for k in range(m):
        b = pow(a, 2 ** k, N)
        if b != 1:
            gate = get_mod_mult_gate(b, N, n)
            qc.append(gate.control(1), [k] + list(range(m, m + n)))
    qc.compose(QFT(m, inverse=True), range(m), inplace=True)
    qc.measure(range(m), range(m))
    return qc


def find_order_circuit(a, N, sim):
    n = math.ceil(math.log2(N))
    m = 2 * n
    qc = build_shor_circuit(a, N, n, m)
    counts = sim.run(transpile(qc, sim), shots=1000, seed_simulator=42).result().get_counts()
    sorted_candidates = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    for bitstr, _ in sorted_candidates:
        y = int(bitstr, 2)
        r = Fraction(y, 2 ** m).limit_denominator(N).denominator
        if r > 1 and pow(a, r, N) == 1:
            return r
    return None


def shor_factor(N, bases):
    sim = AerSimulator()
    attempts = 0
    for a in bases:
        attempts += 1
        common = math.gcd(a, N)
        if 1 < common < N:
            p = common
            q = N // p
            return (min(p, q), max(p, q)), a, attempts

        r = find_order_circuit(a, N, sim)
        if r is None:
            continue

        if r % 2 != 0:
            continue

        x = pow(a, r // 2, N)
        if x == N - 1:
            continue

        d1 = math.gcd(x - 1, N)
        d2 = math.gcd(x + 1, N)

        candidates = [d for d in [d1, d2] if 1 < d < N]
        if candidates:
            p = candidates[0]
            q = N // p
            return (min(p, q), max(p, q)), a, attempts

    return None, None, attempts


print("=" * 75)
print("6.1. Тестирование универсальной функции shor_factor(N, bases)")
print("=" * 75)

test_N = 21
test_bases = [4, 2, 5]
factors, used_base, total_attempts = shor_factor(test_N, test_bases)

print(f"Разложение N = {test_N}:")
print(f"Найденные множители: {factors}")
print(f"Успешное основание: {used_base}")
print(f"Затрачено попыток: {total_attempts}")

assert factors is not None
p, q = factors
assert p * q == test_N
assert 1 < p < test_N and 1 < q < test_N
expected_factors = sorted(list(sympy.factorint(test_N).keys()))
assert sorted([p, q]) == expected_factors
print("Assert Passed: результат строго подтвержден sympy.factorint.")

print("\n" + "=" * 75)
print("6.2. Ответы на контрольные вопросы")
print("=" * 75)

print("1. Что произойдет, если взять простое N, например N = 1009?")
print("Ответ: Для любого основания a < N НОД(a, N) = 1. По теореме Ферма r делит N - 1.")
print("Так как кольцо вычетов по простому модулю является полем (нет делителей нуля),")
print("выражение a^r - 1 = (a^(r/2) - 1)(a^(r/2) + 1) делится на N только если одна из скобок")
print("кратна N. Поэтому НОД со скобками всегда дает 1 или N. Нетривиальный делитель найден быть не может.")

print("\n2. Почему основание с нечетным порядком r не дает множителей?")
print("Ответ: Алгоритм Шора основан на тождестве разности квадратов x^2 - 1 = (x - 1)(x + 1),")
print("где x = a^(r/2) mod N. Если r нечетно, показатель r/2 дробный и x не является целым числом,")
print("что делает невозможным разложение на целые множители.")

print("\n3. Сколько кубитов понадобится для N длиной 2048 бит по формуле 3*ceil(log2(N))?")
bits = 2048
qubits_count = 3 * bits
print(f"Ответ: 3 * {bits} = {qubits_count} кубитов (без учета вспомогательных регистров).")