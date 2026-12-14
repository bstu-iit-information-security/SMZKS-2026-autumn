"""Лабораторная работа №6. Задание 6. Несколько решений: проверка sqrt(N/M)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from _grover import build_oracle, build_diffuser

N_QUBITS = 6


def grover_multi(n, targets, k):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    diff = build_diffuser(n)
    oracles = [build_oracle(n, t) for t in targets]
    for _ in range(k):
        for oc in oracles:
            qc.compose(oc, inplace=True)
        qc.compose(diff, inplace=True)
    return qc


def prob_targets(n, targets, k):
    probs = Statevector(grover_multi(n, targets, k)).probabilities()
    return sum(probs[int(t, 2)] for t in targets)


def first_local_max(ps):
    for k in range(1, len(ps) - 1):
        if ps[k] >= ps[k - 1] and ps[k] >= ps[k + 1]:
            return k
    return int(np.argmax(ps))


def main():
    N = 2 ** N_QUBITS
    ks = list(range(16))

    print(f"[ Проверка формулы k ~ floor(pi/4 sqrt(N/M)), N={N} ]")
    print("  M | k_теор | k_первый_макс | P")
    plt.figure(figsize=(9, 6))
    for M in (1, 2, 3, 4, 8):
        rng = np.random.default_rng(123)
        chosen = set()
        while len(chosen) < M:
            chosen.add(int(rng.integers(0, N)))
        targets = [format(x, f'0{N_QUBITS}b') for x in chosen]
        ps = [prob_targets(N_QUBITS, targets, k) for k in ks]
        k_theor = int(np.floor(np.pi / 4 * np.sqrt(N / M)))
        k_first = first_local_max(ps)
        print(f"  {M} |   {k_theor}    |      {k_first}       | {ps[k_first]:.4f}")
        plt.plot(ks, ps, 'o-', label=f'M={M}')
    plt.xlabel('k'); plt.ylabel('P(любое решение)')
    plt.title(f'Задание 6: разное число решений M (N={N})')
    plt.legend(); plt.grid(True)
    plt.savefig('task6_multi.png', dpi=120, bbox_inches='tight')

    print("\n[ Глобальный максимум != первый локальный ]")
    for M in (1, 2, 3, 4, 8):
        rng = np.random.default_rng(123)
        chosen = set()
        while len(chosen) < M:
            chosen.add(int(rng.integers(0, N)))
        targets = [format(x, f'0{N_QUBITS}b') for x in chosen]
        ps = [prob_targets(N_QUBITS, targets, k) for k in ks]
        g, f = int(np.argmax(ps)), first_local_max(ps)
        if g != f:
            print(f"  M={M}: первый лок. k={f} (P={ps[f]:.4f}), глобальный k={g} (P={ps[g]:.4f})")

    print("\n[ M=N/2 и M=3N/4 ]")
    for M in (N // 2, 3 * N // 4):
        rng = np.random.default_rng(7)
        chosen = set()
        while len(chosen) < M:
            chosen.add(int(rng.integers(0, N)))
        targets = [format(x, f'0{N_QUBITS}b') for x in chosen]
        ps = [prob_targets(N_QUBITS, targets, k) for k in ks]
        print(f"  M={M}: оптимум k={int(np.argmax(ps))}, P(k=0)={ps[0]:.4f}, max P={max(ps):.4f}")
    print("  график: task6_multi.png")


if __name__ == "__main__":
    main()
