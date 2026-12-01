import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

print("=" * 65)
print("1.1. Полный сумматор для A=1, B=0, X=1")
print("=" * 65)

# Регистры: q0=A, q1=B, q2=X (входы), q3=S, q4=C (выходы)
qc1 = QuantumCircuit(5, 2)
qc1.x(0)  # A = 1
# qc1.x(1) - B = 0 (кубит остается в |0>)
qc1.x(2)  # X = 1

# Сумма S = A ^ B ^ X
qc1.cx(0, 3)
qc1.cx(1, 3)
qc1.cx(2, 3)

# Перенос C = MAJ(A, B, X) = (A&B) ^ (A&X) ^ (B&X)
qc1.ccx(0, 1, 4)
qc1.ccx(0, 2, 4)
qc1.ccx(1, 2, 4)

# Измерения S и C
qc1_meas = qc1.copy()
qc1_meas.measure(3, 0)  # классический бит 0 -> S
qc1_meas.measure(4, 1)  # классический бит 1 -> C

sim = AerSimulator()
counts = sim.run(transpile(qc1_meas, sim), shots=1024).result().get_counts()
print(f"Вектор измерений (формат 'C S'): {counts}")
print("Объяснение: результат '10' означает C=1 (старший бит слева), S=0 (младший бит справа).")
print("Это в точности соответствует строке таблицы истинности для A=1, B=0, X=1.\n")


print("=" * 65)
print("1.2. Проверка 5-кубитного сумматора на всех 8 наборах входов")
print("=" * 65)

def full_adder_5q():
    qc = QuantumCircuit(5, name="FullAdder5Q")
    # S = A ^ B ^ X
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(2, 3)
    # C = MAJ(A, B, X)
    qc.ccx(0, 1, 4)
    qc.ccx(0, 2, 4)
    qc.ccx(1, 2, 4)
    return qc

fa_gate = full_adder_5q()

print(f"{'A':<3} {'B':<3} {'X':<3} | {'Ожид. S':<8} {'Ожид. C':<8} | {'Получ. S':<9} {'Получ. C':<9} | Статус")
print("-" * 65)

for A in [0, 1]:
    for B in [0, 1]:
        for X in [0, 1]:
            exp_S = A ^ B ^ X
            exp_C = (A & B) | (X & (A ^ B))

            qc = QuantumCircuit(5)
            if A: qc.x(0)
            if B: qc.x(1)
            if X: qc.x(2)

            qc.append(fa_gate, range(5))

            sv = Statevector.from_instruction(qc)
            res_state = list(sv.probabilities_dict().keys())[0]


            got_S = int(res_state[4 - 3])
            got_C = int(res_state[4 - 4])

            assert got_S == exp_S and got_C == exp_C, f"Ошибка на входе {A}{B}{X}"
            print(f"{A:<3} {B:<3} {X:<3} | {exp_S:<8} {exp_C:<8} | {got_S:<9} {got_C:<9} | OK")


print("\n" + "=" * 65)
print("1.3. Схема из 2 полусумматоров + ИЛИ и её сравнение")
print("=" * 65)

def full_adder_2ha():

    qc = QuantumCircuit(7, name="FullAdder2HA")


    qc.cx(0, 3)
    qc.cx(1, 3)       # q3 = S1 = A ^ B
    qc.ccx(0, 1, 5)   # q5 = C1 = A & B

    qc.ccx(3, 2, 6)   # q6 = C2 = S1 & X
    qc.cx(2, 3)       # q3 = S = S1 ^ X = A ^ B ^ X


    qc.cx(5, 4)
    qc.cx(6, 4)
    qc.ccx(5, 6, 4)

    return qc

fa_2ha_gate = full_adder_2ha()

# Проверяем схему из 2 полусумматоров на всех 8 наборах
print("Тестирование схемы из 2 полусумматоров + ИЛИ на 8 наборах:")
for A in [0, 1]:
    for B in [0, 1]:
        for X in [0, 1]:
            exp_S = A ^ B ^ X
            exp_C = (A & B) | (X & (A ^ B))

            qc = QuantumCircuit(7)
            if A: qc.x(0)
            if B: qc.x(1)
            if X: qc.x(2)

            qc.append(fa_2ha_gate, range(7))
            st = list(Statevector.from_instruction(qc).probabilities_dict().keys())[0]

            got_S = int(st[6 - 3])
            got_C = int(st[6 - 4])
            assert got_S == exp_S and got_C == exp_C, f"Ошибка 2HA на {A}{B}{X}"

print("Все 8 тестов схемы из 2 полусумматоров успешно пройдены (assert passed)!\n")

# Сравнение характеристик
qc_5q = QuantumCircuit(5)
qc_5q.append(fa_gate, range(5))
qc_5q_decomp = qc_5q.decompose()

qc_2ha_test = QuantumCircuit(7)
qc_2ha_test.append(fa_2ha_gate, range(7))
qc_2ha_decomp = qc_2ha_test.decompose()

print(f"5-кубитная схема:      Кубитов: {qc_5q.num_qubits}, CX: {qc_5q_decomp.count_ops().get('cx',0)}, CCX: {qc_5q_decomp.count_ops().get('ccx',0)}, Глубина: {qc_5q_decomp.depth()}")
print(f"2 полусумматора + ИЛИ: Кубитов: {qc_2ha_test.num_qubits}, CX: {qc_2ha_decomp.count_ops().get('cx',0)}, CCX: {qc_2ha_decomp.count_ops().get('ccx',0)}, Глубина: {qc_2ha_decomp.depth()}")
print("Ответ на вопрос: 5-кубитная схема экономичнее, так как не требует 2 вспомогательных кубитов")
print("и имеет существенно меньшую глубину (меньше задержка и меньше накопление ошибок).\n")


print("=" * 65)
print("1.4. Проверка 4-битного сумматора (все 256 комбинаций)")
print("=" * 65)

def ripple_carry_adder_4bit():

    qc = QuantumCircuit(17)
    for i in range(4):
        a_i = i
        b_i = 4 + i
        cin_i = 8 + i
        s_i = 12 + i
        cout_i = 8 + i + 1 if i < 3 else 16


        qc.cx(a_i, s_i)
        qc.cx(b_i, s_i)
        qc.cx(cin_i, s_i)


        qc.ccx(a_i, b_i, cout_i)
        qc.ccx(a_i, cin_i, cout_i)
        qc.ccx(b_i, cin_i, cout_i)
    return qc

rca = ripple_carry_adder_4bit()

for a in range(16):
    for b in range(16):
        qc_test = QuantumCircuit(17)
        for bit in range(4):
            if (a >> bit) & 1: qc_test.x(bit)
            if (b >> bit) & 1: qc_test.x(4 + bit)

        qc_test.compose(rca, inplace=True)
        st = list(Statevector.from_instruction(qc_test).probabilities_dict().keys())[0]

        res_val = 0
        for bit in range(5):
            qubit_idx = 12 + bit
            bit_val = int(st[16 - qubit_idx])
            res_val |= (bit_val << bit)

        assert res_val == a + b, f"Ошибка: {a} + {b} != {res_val}"

print("Успех: Все 256 наборов 4-битного сумматора проверены через assert!")

print("\nРост глубины схемы от разрядности:")
for bits in [2, 3, 4]:
    qc_n = QuantumCircuit(4 * bits + 1)
    for i in range(bits):
        a_i, b_i, cin_i, s_i = i, bits + i, 2 * bits + i, 3 * bits + i
        cout_i = 2 * bits + i + 1 if i < bits - 1 else 4 * bits
        qc_n.cx(a_i, s_i); qc_n.cx(b_i, s_i); qc_n.cx(cin_i, s_i)
        qc_n.ccx(a_i, b_i, cout_i); qc_n.ccx(a_i, cin_i, cout_i); qc_n.ccx(b_i, cin_i, cout_i)
    print(f"Разрядность {bits} бит -> Кубитов: {qc_n.num_qubits}, CX: {qc_n.count_ops().get('cx',0)}, CCX: {qc_n.count_ops().get('ccx',0)}, Глубина: {qc_n.depth()}")