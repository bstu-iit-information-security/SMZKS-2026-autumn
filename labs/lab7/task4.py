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

N = 21
a_prime = 2
r = 6
n = math.ceil(math.log2(N))
m = 2 * n
shots = 1024

phi_r = sum(1 for s in range(1, r) if math.gcd(s, r) == 1)
p_theor = phi_r / r

sim = AerSimulator()
qc = build_shor_circuit(a_prime, N, n, m)
qc_trans = transpile(qc, sim)

print("=" * 75)
print("4.1. Серия из 5 независимых запусков (1024 shots)")
print("=" * 75)

sample_rates = []
seeds = [11, 23, 47, 89, 137]

for idx, sd in enumerate(seeds, 1):
    counts = sim.run(qc_trans, shots=shots, seed_simulator=sd).result().get_counts()
    valid = 0
    for bitstr, cnt in counts.items():
        y = int(bitstr, 2)
        frac = Fraction(y, 2 ** m).limit_denominator(N)
        if frac.denominator > 1 and pow(a_prime, frac.denominator, N) == 1:
            valid += cnt
    rate = valid / shots
    sample_rates.append(rate)
    print(f"Запуск {idx} (seed={sd}): доля = {rate:.4f}")

p_hat = float(np.mean(sample_rates))
p_std = float(np.std(sample_rates, ddof=1))

print(f"\nСредняя доля p_hat: {p_hat:.4f}")
print(f"Стандартное отклонение std: {p_std:.4f}")
print(f"Теоретическое phi(r)/r: {p_theor:.4f}")
print(f"Разница |p_hat - p_theor|: {abs(p_hat - p_theor):.4f}")

print("\n" + "=" * 75)
print("4.2. Расчет числа повторов T для надежности >= 99%")
print("=" * 75)

T_theor = math.ceil(math.log(0.01) / math.log(1.0 - p_theor))
print(f"Вероятность единичного успеха p = {p_theor:.4f}")
print(f"Формула: 1 - (1 - p)^T >= 0.99  -->  T >= ln(0.01) / ln(1 - p)")
print(f"Требуемое число повторов T: {T_theor}")

print("\nОбъяснение к 4.2:")
print("На практике значительно дешевле повторить быстрое измерение T раз на одной")
print("и той же схеме, чем усложнять квантовую цепь дополнительными кубитами")
print("и логическими элементами, которые экспоненциально увеличивают уровень шума.")