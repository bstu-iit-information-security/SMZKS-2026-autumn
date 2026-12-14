"""Лабораторная работа №6 (вариант 12): библиотека квантовых схем."""
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator

# ---------------------------------------------------------------- Задание 1
# Таблица истинности полного сумматора из условия: (A,B,X) -> (S,C)
TRUTH = {(0,0,0):(0,0),(0,0,1):(1,0),(0,1,0):(1,0),(0,1,1):(0,1),
         (1,0,0):(1,0),(1,0,1):(0,1),(1,1,0):(0,1),(1,1,1):(1,1)}

def half_adder(qc, a, b, s, c):
    qc.cx(a, s); qc.cx(b, s)          # S = a XOR b
    qc.ccx(a, b, c)                    # C = a AND b

def or_gate(qc, a, b, t):
    qc.cx(a, t); qc.cx(b, t); qc.ccx(a, b, t)   # t ^= a OR b

def fa_direct(qc, A, B, X, S, C):
    """Полный сумматор на 5 кубитах из X, CX, CCX без вспомогательных."""
    qc.cx(A, S); qc.cx(B, S); qc.cx(X, S)            # S = A^B^X
    qc.ccx(A, B, C); qc.ccx(A, X, C); qc.ccx(B, X, C)  # C = AB ^ AX ^ BX = MAJ

def fa_from_halves(qc, A, B, X, S, C, s1, c1, c2):
    """Полный сумматор: два полусумматора + ИЛИ (3 доп. кубита s1, c1, c2)."""
    half_adder(qc, A, B, s1, c1)
    half_adder(qc, s1, X, S, c2)
    or_gate(qc, c1, c2, C)

def circ_fa_direct():
    qc = QuantumCircuit(5); fa_direct(qc, 0, 1, 2, 3, 4); return qc

def circ_fa_halves():
    qc = QuantumCircuit(8); fa_from_halves(qc, 0, 1, 2, 3, 4, 5, 6, 7); return qc

def ripple_adder(n):
    """n-битный сумматор с цепочкой переноса. Кубиты: a[0..n-1], b[0..n-1], s[0..n-1], c[0..n]."""
    a = QuantumRegister(n, 'a'); b = QuantumRegister(n, 'b')
    s = QuantumRegister(n, 's'); c = QuantumRegister(n + 1, 'c')
    qc = QuantumCircuit(a, b, s, c)
    for i in range(n):
        fa_direct(qc, a[i], b[i], c[i], s[i], c[i + 1])
    return qc

def with_inputs(prep_bits, qc):
    """Подготовка базисного входа X-вентилями и добавление схемы qc."""
    full = QuantumCircuit(qc.num_qubits)
    for q, bit in prep_bits.items():
        if bit: full.x(q)
    full.compose(qc, inplace=True)
    return full

def basis_output(full):
    """Для обратимой (перестановочной) схемы: значения всех кубитов на выходе."""
    p = Statevector(full).probabilities()
    idx = int(np.argmax(p)); assert p[idx] > 1 - 1e-9
    return [(idx >> q) & 1 for q in range(full.num_qubits)]

def gate_stats(qc):
    ops = qc.count_ops()
    return dict(qubits=qc.num_qubits, cx=ops.get('cx', 0), ccx=ops.get('ccx', 0),
                depth=qc.depth(), total=sum(ops.values()))

# ---------------------------------------------------------------- Задание 2
# Базовые элементы: целевой кубит t получает t ^= f(входы); входы не меняются.
def g_not(qc, a, t):        qc.cx(a, t); qc.x(t)
def g_and(qc, a, b, t):     qc.ccx(a, b, t)
def g_or(qc, a, b, t):      qc.cx(a, t); qc.cx(b, t); qc.ccx(a, b, t)
def g_xor(qc, a, b, t):     qc.cx(a, t); qc.cx(b, t)
def g_nand(qc, a, b, t):    qc.ccx(a, b, t); qc.x(t)
def g_nor(qc, a, b, t):     g_or(qc, a, b, t); qc.x(t)
def g_maj(qc, a, b, c, t):  qc.ccx(a, b, t); qc.ccx(a, c, t); qc.ccx(b, c, t)
def g_mux(qc, s, a, b, t):  # s ? a : b
    qc.ccx(s, a, t); qc.x(s); qc.ccx(s, b, t); qc.x(s)

def F_classic(A, B, C, D, E):
    """Вариант 12: F = MAJ(A,B,C) XOR MAJ(C,D,E) (чистый Python)."""
    maj = lambda x, y, z: 1 if x + y + z >= 2 else 0
    return maj(A, B, C) ^ maj(C, D, E)

# индексы входов и выхода: A..E = 0..4, out = 5
IN = [0, 1, 2, 3, 4]; OUT = 5

def build_F_base():
    """Базовая: каждый промежуточный результат в отдельном вспомогательном кубите
    (m1 = MAJ(A,B,C), m2 = MAJ(C,D,E), x = m1 XOR m2), копия на выход, откат inverse()."""
    A, B, C, D, E = IN; m1, m2, x = 6, 7, 8
    comp = QuantumCircuit(9)
    g_maj(comp, A, B, C, m1); g_maj(comp, C, D, E, m2); g_xor(comp, m1, m2, x)
    qc = QuantumCircuit(9)
    qc.compose(comp, inplace=True)
    qc.cx(x, OUT)
    qc.compose(comp.inverse(), inplace=True)
    return qc

def build_F_opt():
    """Оптимизированная: XOR накапливается прямо в выходном кубите (MAJ добавляет себя
    к цели), вспомогательные кубиты и откат не нужны."""
    A, B, C, D, E = IN
    qc = QuantumCircuit(6)
    g_maj(qc, A, B, C, OUT); g_maj(qc, C, D, E, OUT)
    return qc

def build_F_opt2():
    """Дополнительная: F = (A^C)(B^C) ^ (D^C)(E^C) -- всего 2 CCX (замена переменных
    на месте через CX с последующим восстановлением входов)."""
    A, B, C, D, E = IN
    qc = QuantumCircuit(6)
    for q in (A, B, D, E): qc.cx(C, q)
    qc.ccx(A, B, OUT); qc.ccx(D, E, OUT)
    for q in (A, B, D, E): qc.cx(C, q)
    return qc

def test_F(qc, shots=100, seed=1):
    """Проверка схемы на всех 32 входах: измеряем все кубиты на симуляторе Aer."""
    sim = AerSimulator(seed_simulator=seed)
    rows = []; ok_all = True
    for bits in np.ndindex(2, 2, 2, 2, 2):
        pre = QuantumCircuit(qc.num_qubits, qc.num_qubits)
        for q, b in enumerate(bits):
            if b: pre.x(q)
        pre.compose(qc, qubits=range(qc.num_qubits), inplace=True)
        pre.measure(range(qc.num_qubits), range(qc.num_qubits))
        counts = sim.run(transpile(pre, sim), shots=shots).result().get_counts()
        fc = F_classic(*bits)
        good = 0; anc_ok = True; in_ok = True
        for key, cnt in counts.items():
            v = [int(ch) for ch in key[::-1]]            # v[q] = значение кубита q
            if v[OUT] == fc: good += cnt
            if any(v[6:]): anc_ok = False
            if tuple(v[:5]) != tuple(bits): in_ok = False
        fq = max(counts, key=counts.get)[::-1][OUT]
        status = (good == shots) and anc_ok and in_ok
        ok_all &= status
        rows.append(dict(bits=''.join(map(str, bits)), f_cl=fc, f_q=int(fq),
                         share=good / shots, anc_zero=anc_ok, inputs_kept=in_ok, ok=bool(status)))
    return rows, ok_all

# ---------------------------------------------------------------- Задания 4-7
def mcz(qc, n):
    if n == 1: qc.z(0)
    elif n == 2: qc.cz(0, 1)
    else:
        qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)

def build_oracle(n, marked):
    """Фазовый оракул U_w: -|w>. Строка marked записана как ket: левый символ = кубит n-1."""
    assert len(marked) == n and set(marked) <= {'0', '1'}
    qc = QuantumCircuit(n, name=f'U_w({marked})')
    zeros = [i for i in range(n) if marked[n - 1 - i] == '0']
    for i in zeros: qc.x(i)
    mcz(qc, n)
    for i in zeros: qc.x(i)
    return qc

def build_diffuser(n):
    qc = QuantumCircuit(n, name='U_s')
    qc.h(range(n)); qc.x(range(n)); mcz(qc, n); qc.x(range(n)); qc.h(range(n))
    return qc

def oracle_set(n, marked_list):
    qc = QuantumCircuit(n)
    for w in marked_list: qc.compose(build_oracle(n, w), inplace=True)
    return qc

def iteration_circuit(n, marked_list):
    qc = QuantumCircuit(n)
    qc.compose(oracle_set(n, marked_list), inplace=True)
    qc.compose(build_diffuser(n), inplace=True)
    return qc

def grover_circuit(n, marked_list, k, measure=False):
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(range(n))
    it = iteration_circuit(n, marked_list)
    for _ in range(k): qc.compose(it, inplace=True)
    if measure: qc.measure(range(n), range(n))
    return qc

def p_marked(sv, n, marked_list):
    idx = [int(w, 2) for w in marked_list]
    return float(sum(abs(sv.data[i]) ** 2 for i in idx))

def exact_curve(n, marked_list, kmax):
    """P_точн(k), k=0..kmax через Statevector (инкрементально, без выборки)."""
    sv = Statevector(grover_circuit(n, marked_list, 0))
    it = iteration_circuit(n, marked_list)
    out = [p_marked(sv, n, marked_list)]
    for _ in range(kmax):
        sv = sv.evolve(it); out.append(p_marked(sv, n, marked_list))
    return np.array(out)

def theory_curve(N, M, kmax):
    th = np.arcsin(np.sqrt(M / N))
    return np.sin((2 * np.arange(kmax + 1) + 1) * th) ** 2

def sampled_curve(n, marked_list, kmax, shots, seed, sim=None, cache=None):
    """P_эксп(k): доля попаданий в отмеченные состояния по shots измерений."""
    sim = sim or AerSimulator()
    if cache is None: cache = {}
    key = (n, tuple(marked_list), kmax)
    if key not in cache:
        cache[key] = [transpile(grover_circuit(n, marked_list, k, True), sim) for k in range(kmax + 1)]
    circs = cache[key]
    res = sim.run(circs, shots=shots, seed_simulator=seed).result()
    out = []
    for k in range(kmax + 1):
        counts = res.get_counts(k)
        # ключи Qiskit: старший бит слева, как и запись |w> -> совпадает со строкой marked
        out.append(sum(counts.get(w, 0) for w in marked_list) / shots)
    return np.array(out)

def first_local_max(p):
    for k in range(1, len(p) - 1):
        if p[k] > p[k - 1] and p[k] >= p[k + 1]: return k
    return int(np.argmax(p))
