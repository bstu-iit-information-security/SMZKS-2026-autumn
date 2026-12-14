"""Лабораторная работа №6. Задание 2. Вариант 14.
Функция F(A, B, C, D, E) = NOT(A AND E) OR (B AND C AND D).
"""
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

backend = AerSimulator()
IN_A, IN_B, IN_C, IN_D, IN_E = 0, 1, 2, 3, 4
RESULT = 5


def reference(a, b, c, d, e):
    """Классическое значение функции варианта 14."""
    return (1 - (a & e)) | (b & c & d)


def circuit_with_ancilla():
    """Базовая схема: NAND(A,E) и AND(B,C,D) в отдельных ancilla, затем OR."""
    t_nand, t_and = 6, 7
    body = QuantumCircuit(8)
    body.ccx(IN_A, IN_E, t_nand); body.x(t_nand)       # t_nand = NOT(A AND E)
    body.mcx([IN_B, IN_C, IN_D], t_and)                # t_and  = B AND C AND D

    full = QuantumCircuit(8, 1)
    full.compose(body, inplace=True)
    full.cx(t_nand, RESULT)
    full.cx(t_and, RESULT)
    full.ccx(t_nand, t_and, RESULT)                    # RESULT = t_nand OR t_and
    full.compose(body.inverse(), inplace=True)
    return full, [t_nand, t_and]


def circuit_compact():
    """Оптимизированная схема по правилу F = NOT((A AND E) AND NOT(B AND C AND D))."""
    helper = 6
    qc = QuantumCircuit(7, 1)
    qc.mcx([IN_B, IN_C, IN_D], helper)                 # helper = B AND C AND D
    qc.x(helper)                                       # helper = NOT(B AND C AND D)
    qc.mcx([IN_A, IN_E, helper], RESULT)               # RESULT = A AND E AND NOT(BCD)
    qc.x(RESULT)                                       # RESULT = F
    qc.x(helper)                                       # восстановить helper
    qc.mcx([IN_B, IN_C, IN_D], helper)                 # раскомпиляция helper
    return qc, [helper]


def evaluate(builder, inputs):
    core, ancillas = builder()
    width = core.num_qubits
    qc = QuantumCircuit(width, 1 + len(ancillas))
    for wire, bit in zip((IN_A, IN_B, IN_C, IN_D, IN_E), inputs):
        if bit:
            qc.x(wire)
    qc.compose(core, inplace=True)
    qc.measure(RESULT, 0)
    for j, anc in enumerate(ancillas):
        qc.measure(anc, 1 + j)
    counts = backend.run(transpile(qc, backend), shots=128).result().get_counts()
    outcome = max(counts, key=counts.get)
    anc_clean = all(ch == '0' for ch in outcome[:len(ancillas)]) if ancillas else True
    return int(outcome[-1]), anc_clean, len(counts) == 1


def verify(builder, title):
    print(f"[ {title} ]")
    print("  A B C D E | ожид | получ | ancilla=0")
    for value in range(32):
        bits = [(value >> i) & 1 for i in range(5)]
        want = reference(*bits)
        got, clean, unique = evaluate(builder, bits)
        assert got == want and clean and unique, f"ошибка на {bits}"
        print(f"  {bits[0]} {bits[1]} {bits[2]} {bits[3]} {bits[4]} |  {want}   |   {got}   |   {clean}")
    print("  -> все 32 набора совпали\n")


def stats(builder):
    qc, anc = builder()
    cx = sum(1 for g in qc.data if g.operation.name == 'cx')
    multi = sum(1 for g in qc.data if g.operation.name in ('ccx', 'mcx'))
    return qc.num_qubits, len(anc), cx, multi, qc.depth()


def main():
    verify(circuit_with_ancilla, "Базовая схема (ancilla + раскомпиляция)")
    verify(circuit_compact, "Оптимизированная схема (1 ancilla)")
    print("[ Сравнение реализаций ]")
    nb, ab, cxb, ccxb, db = stats(circuit_with_ancilla)
    nc, ac, cxc, ccxc, dc = stats(circuit_compact)
    print(f"  {'':22}кубиты ancilla  CX CCX/MCX глубина")
    print(f"  {'базовая':22}{nb:4}{ab:7}{cxb:5}{ccxb:4}{db:7}")
    print(f"  {'оптимизированная':22}{nc:4}{ac:7}{cxc:5}{ccxc:4}{dc:7}")


if __name__ == "__main__":
    main()
