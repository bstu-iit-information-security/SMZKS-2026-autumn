"""Лабораторная работа №6. Задание 1. Квантовые сумматоры."""
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

backend = AerSimulator()


def sample(qc, shots=1024):
    return backend.run(transpile(qc, backend), shots=shots).result().get_counts()


def truth(a, b, x):
    return a ^ b ^ x, (1 if a + b + x >= 2 else 0)


def adder_basic(a, b, x):
    """Полный сумматор из X, CX, CCX. Кубиты: 0=A 1=B 2=X 3=S 4=C."""
    qc = QuantumCircuit(5, 2)
    for wire, bit in zip((0, 1, 2), (a, b, x)):
        if bit:
            qc.x(wire)
    qc.cx(0, 3); qc.cx(1, 3); qc.cx(2, 3)            # сумма
    qc.ccx(0, 1, 4); qc.ccx(0, 2, 4); qc.ccx(1, 2, 4)  # перенос
    return qc


def adder_halves(a, b, x):
    """Полный сумматор из двух полусумматоров и ИЛИ."""
    qc = QuantumCircuit(8, 2)
    for wire, bit in zip((0, 1, 2), (a, b, x)):
        if bit:
            qc.x(wire)
    qc.cx(0, 3); qc.cx(1, 3); qc.ccx(0, 1, 4)        # HA1
    qc.cx(3, 5); qc.cx(2, 5); qc.ccx(3, 2, 6)        # HA2
    qc.cx(4, 7); qc.cx(6, 7); qc.ccx(4, 6, 7)        # ИЛИ
    return qc


def gate_counts(qc):
    cx = sum(1 for g in qc.data if g.operation.name == 'cx')
    ccx = sum(1 for g in qc.data if g.operation.name == 'ccx')
    return cx, ccx


def part1():
    print("[ Пункт 1 ] Полный сумматор A=1, B=0, X=1")
    sv = Statevector(adder_basic(1, 0, 1))
    print("  вектор состояния (C S X B A):")
    for state, prob in sv.probabilities_dict().items():
        print(f"    |{state}>  p={prob:.3f}")
    qc = adder_basic(1, 0, 1); qc.measure(3, 0); qc.measure(4, 1)
    print("  распределение:", sample(qc))
    print("  '10' => C=1, S=0 (строка таблицы для 1,0,1)\n")


def part_table(builder, s_wire, c_wire, title):
    print(f"[ {title} ]")
    print("  A B X | S C ожид | S C получ | ok")
    for a in (0, 1):
        for b in (0, 1):
            for x in (0, 1):
                qc = builder(a, b, x)
                qc.measure(s_wire, 0); qc.measure(c_wire, 1)
                key = list(sample(qc, 256).keys())[0]
                sg, cg = int(key[-1]), int(key[-2])
                se, ce = truth(a, b, x)
                assert sg == se and cg == ce
                print(f"  {a} {b} {x} |  {se} {ce}     |  {sg} {cg}      | True")
    cx, ccx = gate_counts(builder(0, 0, 0))
    print(f"  метрики: кубиты={builder(0,0,0).num_qubits} CX={cx} CCX={ccx} "
          f"глубина={builder(0,0,0).depth()}\n")


def layout(n):
    a = list(range(0, n)); b = list(range(n, 2 * n))
    c = list(range(2 * n, 3 * n + 1)); s = list(range(3 * n + 1, 4 * n + 1))
    return a, b, c, s, 4 * n + 1


def ripple(qc, n, a, b, c, s):
    for i in range(n):
        qc.ccx(a[i], b[i], c[i + 1])
        qc.ccx(a[i], c[i], c[i + 1])
        qc.ccx(b[i], c[i], c[i + 1])
        qc.cx(a[i], s[i]); qc.cx(b[i], s[i]); qc.cx(c[i], s[i])


def multi_adder(n, av=0, bv=0, run=False):
    a, b, c, s, total = layout(n)
    qc = QuantumCircuit(total, n + 1)
    if run:
        for i in range(n):
            if (av >> i) & 1: qc.x(a[i])
            if (bv >> i) & 1: qc.x(b[i])
    ripple(qc, n, a, b, c, s)
    if run:
        for i in range(n): qc.measure(s[i], i)
        qc.measure(c[n], n)
    return qc


def run_multi(n, av, bv):
    counts = sample(multi_adder(n, av, bv, run=True), 64)
    return int(max(counts, key=counts.get), 2)


def part4():
    print("[ Пункт 4 ] Цепочка переноса")
    for av in range(16):
        for bv in range(16):
            assert run_multi(4, av, bv) == av + bv
    print("  все 256 пар совпали с a+b")
    q = multi_adder(4)
    cx, ccx = gate_counts(q)
    print(f"  n=4: кубиты={q.num_qubits} CX={cx} CCX={ccx} глубина={q.depth()}")
    print("  рост глубины:")
    for n in (2, 3, 4):
        q = multi_adder(n)
        assert run_multi(n, (1 << n) - 1, (1 << n) - 1) == 2 * ((1 << n) - 1)
        print(f"    n={n}: глубина={q.depth()}")


def main():
    part1()
    part_table(adder_basic, 3, 4, "Пункт 2. Схема из X/CX/CCX, все 8 входов")
    part_table(adder_halves, 5, 7, "Пункт 3. Два полусумматора + ИЛИ")
    part4()


if __name__ == "__main__":
    main()
