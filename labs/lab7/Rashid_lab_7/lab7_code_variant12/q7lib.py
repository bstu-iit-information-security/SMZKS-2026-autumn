"""Лабораторная работа №7 (вариант 12): алгоритмы Дойча, Дойча-Йожи, Шора."""
import numpy as np, random
from math import comb, gcd
from fractions import Fraction
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, Operator, partial_trace, DensityMatrix, state_fidelity
from qiskit_aer import AerSimulator

SIM = AerSimulator()

# ======================================================== Дойч (n = 1)
def twobit_function(case):
    if case not in [1, 2, 3, 4]: raise ValueError("case должен быть 1, 2, 3 или 4")
    f = QuantumCircuit(2)
    if case in [2, 3]: f.cx(0, 1)
    if case in [3, 4]: f.x(1)
    return f

def truth_table(oracle, n):
    """Таблица значений f(x) по самой схеме оракула: подаём |x>|0>, читаем последний кубит."""
    U = Operator(oracle).data
    tt = []
    for x in range(2 ** n):
        col = np.abs(U[:, x]); out = int(np.argmax(col)); assert col[out] > 1 - 1e-9
        assert (out & (2 ** n - 1)) == x                      # входные кубиты не изменены
        tt.append(out >> n)
    return tt

def kind_of(tt):
    s = sum(tt)
    if s in (0, len(tt)): return 'постоянная'
    if s == len(tt) // 2: return 'сбалансированная'
    return 'ни та ни другая'

def deutsch_circuit(oracle, prep_x=True, first_h=True, measure=True):
    qc = QuantumCircuit(2, 1)
    if prep_x: qc.x(1)
    qc.h(1)
    if first_h: qc.h(0)
    qc.barrier(); qc.compose(oracle, inplace=True); qc.barrier()
    qc.h(0)
    if measure: qc.measure(0, 0)
    return qc

def run_counts(qc, shots=1024, seed=12):
    return SIM.run(transpile(qc, SIM), shots=shots, seed_simulator=seed).result().get_counts()

def deutsch_decide(oracle):
    """Алгоритм Дойча: ровно один вызов оракула (to_gate), содержимое схемы не читается."""
    gate = oracle.to_gate(label='U_f'); gate.name = 'U_f'
    qc = QuantumCircuit(2, 1)
    qc.x(1); qc.h([0, 1]); qc.append(gate, [0, 1]); qc.h(0); qc.measure(0, 0)
    assert qc.count_ops().get('U_f', 0) == 1                  # оракул вызван один раз
    counts = SIM.run(transpile(qc, SIM), shots=64).result().get_counts()
    assert len(counts) == 1                                   # результат детерминирован
    return 'сбалансированная' if '1' in counts else 'постоянная'

def oracle_from_tt(tt, noise_pairs=0, rng=None):
    """U_f|x>|y> = |x>|y xor f(x)> по таблице значений (n = log2 len(tt) входных кубитов)."""
    n = int(np.log2(len(tt))); qc = QuantumCircuit(n + 1)
    for x, v in enumerate(tt):
        if v:
            zeros = [i for i in range(n) if not (x >> i) & 1]
            for i in zeros: qc.x(i)
            if n == 1: qc.cx(0, 1)
            else: qc.mcx(list(range(n)), n)
            for i in zeros: qc.x(i)
    if noise_pairs and rng is not None:       # добавляем тождественные пары вентилей: функция та же, схема другая
        for _ in range(noise_pairs):
            q = int(rng.integers(0, n + 1)); qc.x(q); qc.x(q)
    return qc

# ======================================================== Дойч-Йожа
def dj_function(num_qubits):                  # генератор из примера
    qc_dj = QuantumCircuit(num_qubits + 1)
    if np.random.randint(0, 2):
        if np.random.randint(0, 2): qc_dj.x(num_qubits)
        return qc_dj
    on_states = np.random.choice(range(2 ** num_qubits), 2 ** num_qubits // 2, replace=False)
    def add_cx(qc_dj, bit_string):
        for qubit, bit in enumerate(reversed(bit_string)):
            if bit == "1": qc_dj.x(qubit)
        return qc_dj
    for state in on_states:
        qc_dj = add_cx(qc_dj, f"{state:0b}")
        qc_dj.mcx(list(range(num_qubits)), num_qubits)
        qc_dj = add_cx(qc_dj, f"{state:0b}")
    return qc_dj

def dj_circuit(oracle, n, measure=True):
    qc = QuantumCircuit(n + 1, n)
    qc.x(n); qc.h(range(n + 1)); qc.barrier()
    qc.compose(oracle, inplace=True); qc.barrier()
    qc.h(range(n))
    if measure: qc.measure(range(n), range(n))
    return qc

def dj_answer(counts, n):
    return 'постоянная' if '0' * n in counts else 'сбалансированная'

def dj_from_truth_table(f_vals):
    return oracle_from_tt(list(f_vals))

def p_err(n, q):
    return 2 * comb(2 ** (n - 1), q) / comb(2 ** n, q)
