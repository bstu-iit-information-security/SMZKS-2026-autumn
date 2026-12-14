"""Лабораторная работа №6. Задание 7. Полный прогон Гровера. Вариант 5."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from _grover import build_oracle, grover

VARIANT = 14
N_QUBITS = 6
TARGET = '010101'
BASIS = ['u', 'cx', 'x', 'h', 'rz', 'sx']


def main():
    N = 2 ** N_QUBITS
    idx = int(TARGET, 2)
    theta = np.arcsin(1 / np.sqrt(N))
    ks = list(range(16))
    backend = AerSimulator()

    p_exact = [Statevector(grover(N_QUBITS, TARGET, k, measure=False)).probabilities()[idx] for k in ks]
    circs = [transpile(grover(N_QUBITS, TARGET, k), backend) for k in ks]
    p_exp = [backend.run(circs[k], shots=1024, seed_simulator=7).result().get_counts().get(TARGET, 0) / 1024 for k in ks]
    p_theory = [np.sin((2 * k + 1) * theta) ** 2 for k in ks]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, p_theory, 'k--', label='теория')
    plt.plot(ks, p_exact, 'o-', label='P точн')
    plt.plot(ks, p_exp, 's-', label='P эксп')
    plt.xlabel('k'); plt.ylabel('P(|w>)')
    plt.title(f'Задание 7, вариант {VARIANT}: N={N}, |w>={TARGET}')
    plt.legend(); plt.grid(True)
    plt.savefig('task7_variant.png', dpi=120, bbox_inches='tight')

    k_theor = int(np.floor(np.pi / 4 * np.sqrt(N)))
    print(f"[ Сводная таблица, вариант {VARIANT} ]")
    print(" вариант | N  | |w>   | k_теор | k_точн | k_эксп | max P")
    print(f"   {VARIANT}    | {N} | {TARGET} |   {k_theor}    |   "
          f"{int(np.argmax(p_exact))}    |   {int(np.argmax(p_exp))}    | {max(p_exact):.4f}")

    print(f"\n[ Влияние шума, N=2^{N_QUBITS} ]")
    ks_s = list(range(10))
    p_ideal = [Statevector(grover(N_QUBITS, TARGET, k, measure=False)).probabilities()[idx] for k in ks_s]

    def run_noise(p2):
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ['u', 'x', 'h', 'rz', 'sx'])
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
        sim = AerSimulator(noise_model=nm, basis_gates=BASIS)
        out = []
        for k in ks_s:
            tq = transpile(grover(N_QUBITS, TARGET, k), basis_gates=BASIS, optimization_level=1)
            out.append(sim.run(tq, shots=1024).result().get_counts().get(TARGET, 0) / 1024)
        return out

    p05, p20 = run_noise(0.005), run_noise(0.02)
    print(f"  без шума: оптимум k={int(np.argmax(p_ideal))}, max P={max(p_ideal):.4f}")
    print(f"  p2=0.005: оптимум k={int(np.argmax(p05))}, max P={max(p05):.4f}")
    print(f"  p2=0.02:  оптимум k={int(np.argmax(p20))}, max P={max(p20):.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(ks_s, p_ideal, 'k--', label='без шума')
    plt.plot(ks_s, p05, 'o-', label='p2=0.005')
    plt.plot(ks_s, p20, 's-', label='p2=0.02')
    plt.xlabel('k'); plt.ylabel('P(|w>)')
    plt.title(f'Задание 7. Влияние шума (N=2^{N_QUBITS})')
    plt.legend(); plt.grid(True)
    plt.savefig('task7_noise.png', dpi=120, bbox_inches='tight')
    print("  графики: task7_variant.png, task7_noise.png")


if __name__ == "__main__":
    main()
