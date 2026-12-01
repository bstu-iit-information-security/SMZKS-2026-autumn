from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def F_classic_var4(A, B, C, D):
    return int((not (A or B)) and (C ^ D))

def quantum_nor(qc, in1, in2, out):
    qc.x(in1); qc.x(in2)
    qc.ccx(in1, in2, out)
    qc.x(in1); qc.x(in2)

def quantum_xor(qc, in1, in2, out):
    qc.cx(in1, out)
    qc.cx(in2, out)

def quantum_and(qc, in1, in2, out):
    qc.ccx(in1, in2, out)

def build_basic():
    qc = QuantumCircuit(7)
    A, B, C, D, anc0, anc1, F = 0, 1, 2, 3, 4, 5, 6
    quantum_nor(qc, A, B, anc0)
    quantum_xor(qc, C, D, anc1)
    quantum_and(qc, anc0, anc1, F)

    quantum_xor(qc, C, D, anc1)
    quantum_nor(qc, A, B, anc0)
    return qc

def build_optimized():
    qc = QuantumCircuit(6)
    A, B, C, D, anc0, F = 0, 1, 2, 3, 4, 5
    quantum_nor(qc, A, B, anc0)
    qc.ccx(anc0, C, F)
    qc.ccx(anc0, D, F)
    quantum_nor(qc, A, B, anc0)  # uncompute
    return qc

qc_bas = build_basic()
qc_opt = build_optimized()

print("=" * 65)
print("Проверка Варианта 4: F = ~(A v B) ^ (C ^ D)")
print("=" * 65)
print(f"{'A B C D':<9} | {'F_классич':<10} | {'F_базовая':<10} | {'F_оптимиз':<10} | Ancilla |0>?")
print("-" * 65)

for i in range(16):
    bits = [(i >> (3 - b)) & 1 for b in range(4)]
    f_cl = F_classic_var4(*bits)

    qcb = QuantumCircuit(7)
    for idx, v in enumerate(bits):
        if v: qcb.x(idx)
    qcb.compose(qc_bas, inplace=True)
    st_b = list(Statevector.from_instruction(qcb).probabilities_dict().keys())[0]
    f_bas = int(st_b[6 - 6])
    anc_b_clean = (int(st_b[6 - 4]) == 0 and int(st_b[6 - 5]) == 0)

    # Тест оптимизированной схемы
    qco = QuantumCircuit(6)
    for idx, v in enumerate(bits):
        if v: qco.x(idx)
    qco.compose(qc_opt, inplace=True)
    st_o = list(Statevector.from_instruction(qco).probabilities_dict().keys())[0]
    f_opt = int(st_o[5 - 5])
    anc_o_clean = (int(st_o[5 - 4]) == 0)

    assert f_cl == f_bas == f_opt and anc_b_clean and anc_o_clean
    print(f"{str(bits):<9} | {f_cl:<10} | {f_bas:<10} | {f_opt:<10} | Да (|0>)")

print("-" * 65)
print(f"Базовая схема:       Кубитов: {qc_bas.num_qubits}, CX: {qc_bas.count_ops().get('cx',0)}, CCX: {qc_bas.count_ops().get('ccx',0)}, Глубина: {qc_bas.depth()}")
print(f"Оптимизированная:    Кубитов: {qc_opt.num_qubits}, CX: {qc_opt.count_ops().get('cx',0)}, CCX: {qc_opt.count_ops().get('ccx',0)}, Глубина: {qc_opt.depth()}")