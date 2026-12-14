"""Алгоритм Шора: схема определения порядка (оценка фазы) и классическая постобработка."""
import numpy as np, time
from math import gcd, ceil, log
from fractions import Fraction
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate, QFTGate
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator

SIM = AerSimulator()

def n_bits(N):
    return (N - 1).bit_length()                    # n = ceil(log2 N)

def mod_mult_gate(b, N):
    """M_b|x> = |b*x mod N> для x < N (матрица перестановки), остальные x неподвижны."""
    assert gcd(b, N) == 1
    n = n_bits(N); U = np.zeros((2 ** n, 2 ** n), dtype=int)
    for x in range(N): U[b * x % N][x] = 1
    for x in range(N, 2 ** n): U[x][x] = 1
    G = UnitaryGate(U); G.name = f"M_{b}"
    return G

def check_gate(G, b, N):
    """assert: M_b переводит |x> в |bx mod N> для всех x < N."""
    U = Operator(G).data
    for x in range(N):
        out = int(np.argmax(np.abs(U[:, x])))
        assert abs(U[out, x]) > 1 - 1e-9 and out == (b * x) % N, (b, x, out)
    return True

def order_bruteforce(a, N):
    assert gcd(a, N) == 1
    r, v = 1, a % N
    while v != 1: v = v * a % N; r += 1
    return r

def controlled_perm_gate(b, N):
    """Управляемый M_b как один UnitaryGate (кубит 0 – управляющий, далее целевой регистр)."""
    n = n_bits(N); dim = 2 ** n
    U = np.zeros((2 * dim, 2 * dim), dtype=int)
    for x in range(dim):
        U[(x << 1) | 0][(x << 1) | 0] = 1                       # управляющий = 0: тождество
        xo = (b * x % N) if x < N else x
        U[(xo << 1) | 1][(x << 1) | 1] = 1                      # управляющий = 1: M_b
    G = UnitaryGate(U, label=f"cM_{b}")
    return G

def build_order_circuit(a, N, m, measure=True, save_probs=False, native=True, verify_control=False):
    n = n_bits(N)
    control = QuantumRegister(m, 'C'); target = QuantumRegister(n, 'T'); out = ClassicalRegister(m, 'out')
    qc = QuantumCircuit(control, target, out) if measure else QuantumCircuit(control, target)
    qc.x(target[0])                                            # |1>
    checked = set()
    for k in range(m):
        qc.h(control[k]); b = pow(a, 2 ** k, N)               # b = a^(2^k) mod N
        if b == 1: continue
        G = mod_mult_gate(b, N)
        if b not in checked:
            check_gate(G, b, N); checked.add(b)
            if native and verify_control:                      # управляемая версия совпадает с G.control()
                assert np.allclose(Operator(G.control(1)).data, Operator(controlled_perm_gate(b, N)).data)
        cG = controlled_perm_gate(b, N) if native else G.control(1)
        qc.append(cG, [control[k]] + list(target))
    qc.append(QFTGate(m).inverse(), control)
    if measure: qc.measure(control, out)
    if save_probs: qc.save_probabilities(list(range(m)))
    return qc, sorted(checked)

def y_to_r(y, m, N):
    return Fraction(y, 2 ** m).limit_denominator(N)

def counted(y, m, a, N):
    r = y_to_r(y, m, N).denominator
    return r > 1 and pow(a, r, N) == 1, r

def euler_phi(r):
    from sympy import totient
    return int(totient(r))

def run_circuit(a, N, m, shots, seed, memory=False):
    qc, _ = build_order_circuit(a, N, m)
    tq = transpile(qc, SIM, optimization_level=1)
    res = SIM.run(tq, shots=shots, seed_simulator=seed, memory=memory).result()
    return (res.get_counts(), res.get_memory() if memory else None, tq)

def exact_probs(a, N, m):
    qc, _ = build_order_circuit(a, N, m, measure=False, save_probs=True)
    r = SIM.run(transpile(qc, SIM, optimization_level=1)).result()
    return np.array(r.data(0)['probabilities'])           # индекс = y


# ================================================================ Задание 6
def true_order_for_emulator(a, N):
    """Скрытое свойство «квантового устройства» (используется только эмулятором, не алгоритмом)."""
    return order_bruteforce(a, N)

def emulate_outcomes(a, N, count, rng, window=300):
    """Эмуляция измерений: k ~ U{0..r-1}, y ~ P(y | k/r) в окне |y - 2^m k/r| <= window, m = 2n."""
    m = 2 * n_bits(N); r = true_order_for_emulator(a, N); out = []
    for _ in range(count):
        k = int(rng.integers(0, r)); center = (k * 2 ** m) // r
        ys = np.arange(center - window, center + window + 1)
        delta = (k * 2.0 ** m) / r - ys
        with np.errstate(divide='ignore', invalid='ignore'):
            P = (np.sin(np.pi * delta) / (2.0 ** m * np.sin(np.pi * delta / 2.0 ** m))) ** 2
        P = np.where(np.isclose(delta, 0.0), 1.0, P); P = P / P.sum()
        out.append(int(rng.choice(ys, p=P)) % 2 ** m)
    return out, m

def shor_factor(N, bases, mode='circuit', seed=0, batch=256):
    """Возвращает ((p, q), основание, число попыток). Множители получаются только из порядка r."""
    n = n_bits(N); m = 2 * n; attempts = 0; rng = np.random.default_rng(seed)
    for a in bases:
        if gcd(a, N) != 1:                      # основание не взаимно просто с N – пропускаем
            continue
        if mode == 'circuit':
            _, mem, _ = run_circuit(a, N, m, batch, seed + a, memory=True)
            outcomes = [int(s, 2) for s in mem]
        else:
            outcomes, _ = emulate_outcomes(a, N, batch, rng)
        r_found = None
        for y in outcomes:                      # каждый результат – одна независимая попытка
            attempts += 1
            rc = Fraction(y, 2 ** m).limit_denominator(N).denominator
            if rc > 1 and pow(a, rc, N) == 1:
                r_found = rc; break
        if r_found is None or r_found % 2:      # порядок не найден или нечётный
            continue
        x = pow(a, r_found // 2, N)
        if x == N - 1:                          # a^(r/2) = -1 (mod N)
            continue
        for d in (gcd(x - 1, N), gcd(x + 1, N)):
            if 1 < d < N:
                return tuple(sorted((d, N // d))), a, attempts
    return None, None, attempts
