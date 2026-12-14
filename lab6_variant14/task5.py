"""Лабораторная работа №6. Задание 5. Число итераций для |1010011>."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from _grover import grover

N_QUBITS, TARGET = 7, '1010011'


def main():
    N = 2 ** N_QUBITS
    idx = int(TARGET, 2)
    theta = np.arcsin(1 / np.sqrt(N))
    ks = list(range(16))
    backend = AerSimulator()

    p_exact = [Statevector(grover(N_QUBITS, TARGET, k, measure=False)).probabilities()[idx] for k in ks]
    circs = [transpile(grover(N_QUBITS, TARGET, k), backend) for k in ks]
    p_exp = [backend.run(circs[k], shots=1024, seed_simulator=42).result().get_counts().get(TARGET, 0) / 1024 for k in ks]
    p_theory = [np.sin((2 * k + 1) * theta) ** 2 for k in ks]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, p_theory, 'k--', label='теория')
    plt.plot(ks, p_exact, 'o-', label='P точн')
    plt.plot(ks, p_exp, 's-', label='P эксп')
    plt.xlabel('k'); plt.ylabel('P(|w>)')
    plt.title(f'Задание 5: N={N}, |w>={TARGET}')
    plt.legend(); plt.grid(True)
    plt.savefig('task5_prob.png', dpi=120, bbox_inches='tight')

    k_round = round(np.pi / 4 * np.sqrt(N))
    k_floor = int(np.floor(np.pi / 4 * np.sqrt(N)))
    k_best = int(np.argmax(p_exact))
    print("[ Оптимальное число итераций ]")
    print(f"  pi/4*sqrt(N)={np.pi/4*np.sqrt(N):.3f}")
    print(f"  round={k_round} (P={p_exact[k_round]:.4f}), "
          f"floor={k_floor} (P={p_exact[k_floor]:.4f})")
    print(f"  макс P точн при k={k_best} (P={p_exact[k_best]:.4f})")
    print(f"  соседние: k={k_best-1}:{p_exact[k_best-1]:.4f} "
          f"k={k_best}:{p_exact[k_best]:.4f} k={k_best+1}:{p_exact[k_best+1]:.4f}")

    print("\n[ Надёжность оптимума от числа shots (20 запусков) ]")
    levels = [16, 64, 256, 1024]
    fracs = []
    for shots in levels:
        match = 0
        for seed in range(20):
            pe = [backend.run(circs[k], shots=shots, seed_simulator=1000 + seed
                              ).result().get_counts().get(TARGET, 0) / shots for k in ks]
            if int(np.argmax(pe)) == k_best:
                match += 1
        fracs.append(match / 20)
        print(f"  shots={shots:<5} доля совпадений={match/20:.2f}")
    min_shots = next((s for s, f in zip(levels, fracs) if f >= 0.9), None)
    print(f"  минимальное shots при доле >=90%: {min_shots}")

    plt.figure(figsize=(7, 5))
    plt.plot(levels, fracs, 'o-', lw=2)
    plt.axhline(0.9, color='r', ls='--', label='90%')
    plt.xscale('log', base=2)
    plt.xlabel('shots'); plt.ylabel('доля совпадений')
    plt.title('Задание 5. Надёжность оптимума')
    plt.legend(); plt.grid(True)
    plt.savefig('task5_shots.png', dpi=120, bbox_inches='tight')
    print("  графики: task5_prob.png, task5_shots.png")


if __name__ == "__main__":
    main()
