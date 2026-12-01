import math
from fractions import Fraction
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit_aer import AerSimulator


def get_mod_mult_gate(a, N, n):
    dim = 2 ** n
    mat = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        if x < N:
            mat[(a * x) % N, x] = 1.0
        else:
            mat[x, x] = 1.0
    for x in range(N):
        vec = np.zeros(dim)
        vec[x] = 1.0
        res = mat @ vec
        assert np.argmax(res) == (a * x) % N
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


def run_order_finding(a, N, n, m, shots=2000, seed=42):
    sim = AerSimulator()
    qc = build_shor_circuit(a, N, n, m)
    counts = sim.run(transpile(qc, sim), shots=shots, seed_simulator=seed).result().get_counts()

    valid_count = 0
    for bitstr, cnt in counts.items():
        y = int(bitstr, 2)
        theta = y / (2 ** m)
        frac = Fraction(y, 2 ** m).limit_denominator(N)
        r_cand = frac.denominator
        if r_cand > 1 and pow(a, r_cand, N) == 1:
            valid_count += cnt

    success_rate = valid_count / shots
    return success_rate


N = 21
a = 4
n = math.ceil(math.log2(N))
m = 2 * n

print("=" * 75)
print("3.1. Анализ числа N=21 и основания a=4")
print("=" * 75)

assert math.gcd(a, N) == 1
print(f"gcd({a}, {N}) = {math.gcd(a, N)}")

r = 1
while pow(a, r, N) != 1:
    r += 1
print(f"Порядок r числа a={a} по модулю {N} равен: {r}")

print("\nОбъяснение к 3.1:")
print("Число N обязано быть составным, так как для простого N группа вычетов")
print("не содержит делителей нуля, и вычисление НОД(a^(r/2) +- 1, N) всегда")
print("будет давать тривиальные делители: 1 или само N.")

print("\n" + "=" * 75)
print("3.2 и 3.3. Квантовая схема для a=4, N=21")
print("=" * 75)

phi_r = sum(1 for s in range(1, r) if math.gcd(s, r) == 1)
theor_rate = phi_r / r

rate_a4 = run_order_finding(a, N, n, m, shots=2000, seed=42)
print(f"m = {m} (кубитов: {m + n})")
print(f"Доля засчитанных измерений: {rate_a4:.4f}")
print(f"Теоретическое значение phi(r)/r = {phi_r}/{r} = {theor_rate:.4f}")

print("\nОбъяснение к 3.3:")
print("Величина phi(r)/r задает вероятность того, что фаза s/r содержит числитель s,")
print("взаимно простой с r. Только в этом случае знаменатель дроби равен в точности r.")

print("\n" + "=" * 75)
print("3.4. Попытка факторизации и переход к основанию a'")
print("=" * 75)

print(f"Для a={a} порядок r={r} является нечетным.")
print("Поскольку r не делится на 2 нацело, выражение a^(r/2) mod N невозможно")
print("вычислить в целых числах. Разложение по a=4 не удается.")

a_prime = 2
r_prime = 1
while pow(a_prime, r_prime, N) != 1:
    r_prime += 1

print(f"\nНовое основание a' = {a_prime}")
print(f"Порядок r' = {r_prime} (четный)")

x = pow(a_prime, r_prime // 2, N)
d1 = math.gcd(x - 1, N)
d2 = math.gcd(x + 1, N)

print(f"x = {a_prime}^({r_prime}//2) mod {N} = {x}")
print(f"d1 = gcd({x}-1, {N}) = {d1}")
print(f"d2 = gcd({x}+1, {N}) = {d2}")
assert d1 * d2 == N
print(f"Успех: делители {d1} и {d2} в произведении дают {N}.")

phi_r_prime = sum(1 for s in range(1, r_prime) if math.gcd(s, r_prime) == 1)
theor_prime = phi_r_prime / r_prime
rate_a_prime = run_order_finding(a_prime, N, n, m, shots=2000, seed=42)
print(f"Схема для a'={a_prime}: доля = {rate_a_prime:.4f}, phi(r')/r' = {theor_prime:.4f}")

print("\n" + "=" * 75)
print("3.5. Исследование точности при m = n+1, 2n-1, 2n (для a'=2)")
print("=" * 75)
print(f"{'m':<5} | {'Всего кубитов':<15} | {'Доля измерений':<18} | {'phi(r)/r':<10}")
print("-" * 55)

m_list = [n + 1, 2 * n - 1, 2 * n]
for m_val in m_list:
    acc = run_order_finding(a_prime, N, n, m_val, shots=2000, seed=42)
    print(f"{m_val:<5} | {m_val + n:<15} | {acc:<18.4f} | {theor_prime:<10.4f}")

print("\nОбъяснение к 3.5:")
print("Для гарантированного восстановления дроби методом непрерывных дробей")
print("требуется выполнение условия 2^m >= 2*N^2 (для N=21 это 2^m >= 882, то есть m >= 10).")
print("При малых m дискретизация фазы грубая, погрешность |theta - s/r| превышает 1/(2*N^2),")
print("и ближайшая дробь восстанавливает неверный знаменатель.")