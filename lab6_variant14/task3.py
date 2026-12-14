"""Лабораторная работа №6. Задание 3. Моделирование с шумом. Вариант 14."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

IN_A, IN_B, IN_C, IN_D, IN_E, RESULT, HELPER = 0, 1, 2, 3, 4, 5, 6
BASIS = ['u', 'cx', 'x', 'h', 'rz', 'sx']


def reference(a, b, c, d, e):
    return (1 - (a & e)) | (b & c & d)


def circuit_compact():
    """Оптимизированная схема функции варианта 14."""
    qc = QuantumCircuit(7, 1)
    qc.mcx([IN_B, IN_C, IN_D], HELPER)
    qc.x(HELPER)
    qc.mcx([IN_A, IN_E, HELPER], RESULT)
    qc.x(RESULT)
    qc.x(HELPER)
    qc.mcx([IN_B, IN_C, IN_D], HELPER)
    return qc


def noise_model(p1, p2):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['u', 'x', 'h', 'rz', 'sx'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm


def main():
    core = circuit_compact()
    transpiled = transpile(core, basis_gates=BASIS, optimization_level=1)
    print("[ Задание 3 ] Устойчивость к шуму")
    print("  число CX после transpile:",
          sum(1 for g in transpiled.data if g.operation.name == 'cx'))
    p1 = 0.001
    p2_values = [0, 0.001, 0.005, 0.01, 0.02]
    accuracy = []
    for p2 in p2_values:
        sim = AerSimulator(noise_model=noise_model(p1, p2), basis_gates=BASIS)
        ok, total = 0, 0
        for v in range(32):
            bits = [(v >> i) & 1 for i in range(5)]
            qc = QuantumCircuit(7, 1)
            for wire, bit in zip((IN_A, IN_B, IN_C, IN_D, IN_E), bits):
                if bit: qc.x(wire)
            qc.compose(core, inplace=True)
            qc.measure(RESULT, 0)
            res = sim.run(transpile(qc, basis_gates=BASIS, optimization_level=1),
                          shots=1024).result().get_counts()
            ok += res.get(str(reference(*bits)), 0)
            total += 1024
        accuracy.append(ok / total)
        print(f"  p2={p2:<6} доля правильных = {ok/total:.4f}")
    plt.figure(figsize=(7, 5))
    plt.plot(p2_values, accuracy, 'o-', lw=2)
    plt.xlabel('p2'); plt.ylabel('доля правильных ответов')
    plt.title('Задание 3. Влияние шума (вариант 14)')
    plt.grid(True)
    plt.savefig('task3_noise.png', dpi=120, bbox_inches='tight')
    print("  график: task3_noise.png")


if __name__ == "__main__":
    main()
