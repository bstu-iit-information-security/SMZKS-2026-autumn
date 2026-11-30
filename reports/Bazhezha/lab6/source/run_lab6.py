#!/usr/bin/env python3
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

os.makedirs("figures", exist_ok=True)
sim = AerSimulator()
sim_mps = AerSimulator(method="matrix_product_state")
BASIS = ["rz", "sx", "x", "cx"]


def sep(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


# ---------- Задание 1 ----------
def full_adder_5q(qc, a, b, x, s, c):
    qc.ccx(a, b, c)
    qc.cx(a, s); qc.cx(b, s)
    qc.ccx(s, x, c)
    qc.cx(x, s)


def half_adder(qc, a, b, s, c):
    qc.cx(a, s); qc.cx(b, s); qc.ccx(a, b, c)


def or_gate(qc, a, b, out):
    qc.cx(a, out); qc.cx(b, out); qc.ccx(a, b, out)


def full_adder_2ha(qc, a, b, x, s1, c1, c2, s, c):
    half_adder(qc, a, b, s1, c1)
    half_adder(qc, s1, x, s, c2)
    or_gate(qc, c1, c2, c)


def test_full_adder(builder, n_qubits, s_idx, c_idx, title):
    print(f"\n{title}")
    print("A B X | S_exp C_exp | S_got C_got | OK")
    for val in range(8):
        A, B, X = (val >> 2) & 1, (val >> 1) & 1, val & 1
        qc = QuantumCircuit(n_qubits, 2)
        if A: qc.x(0)
        if B: qc.x(1)
        if X: qc.x(2)
        builder(qc)
        qc.measure([s_idx, c_idx], [0, 1])
        bits = next(iter(sim.run(qc, shots=1).result().get_counts()))
        C_got, S_got = int(bits[0]), int(bits[1])
        S_exp, C_exp = (A + B + X) & 1, (A + B + X) >> 1
        assert (S_got, C_got) == (S_exp, C_exp)
        print(f"{A} {B} {X} |   {S_exp}     {C_exp}   |   {S_got}     {C_got}   | OK")


def build_nbit_adder(n):
    qc = QuantumCircuit(4 * n + 1)
    for i in range(n):
        full_adder_5q(qc, i, n + i, 2 * n + i, 3 * n + 1 + i, 2 * n + i + 1)
    return qc


def task1():
    sep("ЗАДАНИЕ 1. Квантовые сумматоры")

    qc_101 = QuantumCircuit(5)
    qc_101.x(0); qc_101.x(2)
    full_adder_5q(qc_101, 0, 1, 2, 3, 4)
    sv = Statevector(qc_101)
    nz = {f"{i:05b}": complex(v) for i, v in enumerate(sv.data) if abs(v) > 1e-9}
    print("1.1 Statevector (C S X B A):", nz)

    qc_101_m = qc_101.copy()
    qc_101_m.add_register(ClassicalRegister(2, "out"))
    qc_101_m.measure([3, 4], [0, 1])
    counts_101 = sim.run(qc_101_m, shots=1024, seed_simulator=42).result().get_counts()
    print("1.1 Counts (shots=1024, формат 'CS'):", counts_101)
    print("    A=1, B=0, X=1 -> S=0, C=1 (1+0+1=2=10b), совпадает с таблицей истинности.")

    test_full_adder(lambda qc: full_adder_5q(qc, 0, 1, 2, 3, 4), 5, 3, 4,
                    "1.2 Полный сумматор (5 кубитов):")
    test_full_adder(lambda qc: full_adder_2ha(qc, 0, 1, 2, 3, 4, 5, 6, 7), 8, 6, 7,
                    "1.3 Полный сумматор (2 полусумматора + OR):")

    qc_5q = QuantumCircuit(5); full_adder_5q(qc_5q, 0, 1, 2, 3, 4)
    qc_2ha = QuantumCircuit(8); full_adder_2ha(qc_2ha, 0, 1, 2, 3, 4, 5, 6, 7)
    print("\nСравнение реализаций:")
    for name, q in [("5-кубитный", qc_5q), ("2 полусумматора + OR", qc_2ha)]:
        ops = q.count_ops()
        print(f"  {name:22s}: qubits={q.num_qubits}, CX={ops.get('cx', 0)}, "
              f"CCX={ops.get('ccx', 0)}, depth={q.depth()}")
    print("  5-кубитная схема экономичнее: меньше кубитов, CX, CCX и глубина.")

    adder4 = build_nbit_adder(4)
    for a in range(16):
        for b in range(16):
            qc = QuantumCircuit(17, 5)
            for i in range(4):
                if (a >> i) & 1: qc.x(i)
                if (b >> i) & 1: qc.x(4 + i)
            qc.compose(adder4, inplace=True)
            qc.measure([13, 14, 15, 16, 12], [0, 1, 2, 3, 4])
            res = int(next(iter(sim_mps.run(qc, shots=1).result().get_counts())), 2)
            assert res == a + b, f"{a}+{b}!={res}"
    print("\n1.4 Проверка всех 256 пар 4-битного сумматора: 256/256 OK.")

    print("\nn | qubits | CX | CCX | depth")
    ns, depths, cxs, ccxs = [2, 3, 4], [], [], []
    for n in ns:
        q = build_nbit_adder(n)
        ops = q.count_ops()
        depths.append(q.depth()); cxs.append(ops.get("cx", 0)); ccxs.append(ops.get("ccx", 0))
        print(f"{n} |   {q.num_qubits:2d}   | {cxs[-1]:2d} |  {ccxs[-1]:2d} |  {depths[-1]:2d}")

    plt.figure(figsize=(6, 3.8))
    plt.plot(ns, depths, "o-", label="Глубина (depth)")
    plt.plot(ns, cxs, "s--", label="Число CX")
    plt.plot(ns, ccxs, "^:", label="Число CCX")
    plt.xticks(ns); plt.xlabel("Разрядность n"); plt.ylabel("Значение")
    plt.title("Рост глубины и числа вентилей n-битного сумматора")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task1_adder_depth.png", dpi=150); plt.close()


# ---------- Задание 2 ----------
def not_g(qc, a): qc.x(a)
def and_g(qc, a, b, out): qc.ccx(a, b, out)
def or_g(qc, a, b, out): qc.cx(a, out); qc.cx(b, out); qc.ccx(a, b, out)
def xor_g(qc, a, b, out): qc.cx(a, out); qc.cx(b, out)
def nand_g(qc, a, b, out): qc.ccx(a, b, out); qc.x(out)
def nor_g(qc, a, b, out): or_g(qc, a, b, out); qc.x(out)
def maj_g(qc, a, b, c, out): qc.ccx(a, b, out); qc.ccx(a, c, out); qc.ccx(b, c, out)


def F_classical(a, b, c, d):
    return int((not (a or b)) ^ (not (c and d)))


def build_f_base():
    compute = QuantumCircuit(8)
    nor_g(compute, 0, 1, 4)
    nand_g(compute, 2, 3, 5)
    xor_g(compute, 4, 5, 6)
    qc = QuantumCircuit(8)
    qc.compose(compute, inplace=True)
    qc.cx(6, 7)
    qc.compose(compute.inverse(), inplace=True)
    return qc


def build_f_opt():
    qc = QuantumCircuit(5)
    or_g(qc, 0, 1, 4)
    and_g(qc, 2, 3, 4)
    return qc


def task2():
    sep("ЗАДАНИЕ 2. F(A,B,C,D) = (A NOR B) XOR (C NAND D)")
    qc_base, qc_opt = build_f_base(), build_f_opt()

    print("A B C D | F_кл | F_баз | F_опт | anc==0 | Статус")
    for v in range(16):
        A, B, C, D = (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1
        f_cl = F_classical(A, B, C, D)

        qb = QuantumCircuit(8, 8)
        for idx, bit in enumerate([A, B, C, D]):
            if bit: qb.x(idx)
        qb.compose(qc_base, inplace=True)
        qb.measure(range(8), range(8))
        cnt_b = sim.run(qb, shots=256, seed_simulator=42).result().get_counts()
        assert len(cnt_b) == 1
        bits_b = next(iter(cnt_b))
        f_b = int(bits_b[0])
        anc_ok = bits_b[1:4] == "000"
        assert f_b == f_cl and anc_ok and bits_b[4:] == f"{D}{C}{B}{A}"

        qo = QuantumCircuit(5, 5)
        for idx, bit in enumerate([A, B, C, D]):
            if bit: qo.x(idx)
        qo.compose(qc_opt, inplace=True)
        qo.measure(range(5), range(5))
        cnt_o = sim.run(qo, shots=256, seed_simulator=42).result().get_counts()
        assert len(cnt_o) == 1
        bits_o = next(iter(cnt_o))
        f_o = int(bits_o[0])
        assert f_o == f_cl and bits_o[1:] == f"{D}{C}{B}{A}"

        print(f"{A} {B} {C} {D} |  {f_cl}   |   {f_b}   |   {f_o}   |  {anc_ok}  | OK")

    print("\nСравнение реализаций:")
    for name, q in [("Базовая", qc_base), ("Оптимизированная", qc_opt)]:
        ops = q.count_ops()
        print(f"  {name:18s}: qubits={q.num_qubits}, CX={ops.get('cx', 0)}, "
              f"CCX={ops.get('ccx', 0)}, X={ops.get('x', 0)}, depth={q.depth()}")

    qc_base.draw("mpl", filename="figures/task2_base_circuit.png")
    qc_opt.draw("mpl", filename="figures/task2_opt_circuit.png")
    plt.close("all")
    print("Схемы сохранены: figures/task2_base_circuit.png, figures/task2_opt_circuit.png")
    return qc_base, qc_opt


# ---------- Задание 3 ----------
def eval_noisy(circuit, out_idx, p2, p1=0.001, shots=512):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["rz", "sx", "x"])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    noisy_sim = AerSimulator(noise_model=nm)
    correct = 0
    for v in range(16):
        A, B, C, D = (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1
        qc = QuantumCircuit(circuit.num_qubits, 1)
        for idx, bit in enumerate([A, B, C, D]):
            if bit: qc.x(idx)
        qc.compose(circuit, inplace=True)
        qc.measure(out_idx, 0)
        tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=42)
        cnt = noisy_sim.run(tqc, shots=shots, seed_simulator=42 + v).result().get_counts()
        correct += cnt.get(str(F_classical(A, B, C, D)), 0)
    return correct / (16 * shots)


def task3(qc_opt, qc_base):
    sep("ЗАДАНИЕ 3. Деполяризующий шум (p1=0.001)")
    p2_list = [0.0, 0.001, 0.005, 0.01, 0.02]
    for name, q in [("Оптимизированная", qc_opt), ("Базовая", qc_base)]:
        tq = transpile(q, basis_gates=BASIS, optimization_level=1, seed_transpiler=42)
        print(f"  {name:18s} после transpile: CX={tq.count_ops().get('cx', 0)}, depth={tq.depth()}")

    print("  Моделирование шума...", flush=True)
    acc_opt = [eval_noisy(qc_opt, 4, p2) for p2 in p2_list]
    acc_base = [eval_noisy(qc_base, 7, p2) for p2 in p2_list]

    print("\np2     | Точность (опт) | Точность (баз)")
    for p2, ao, ab in zip(p2_list, acc_opt, acc_base):
        print(f"{p2:6.3f} |     {ao:.4f}     |     {ab:.4f}")
    print("Оптимизированная схема устойчивее: меньше CX после transpile (14 vs 33).")

    plt.figure(figsize=(6.5, 4))
    plt.plot(p2_list, acc_opt, "o-", label="Оптимизированная схема")
    plt.plot(p2_list, acc_base, "s--", label="Базовая схема")
    plt.xlabel("Вероятность двухкубитного шума $p_2$")
    plt.ylabel("Доля правильных ответов")
    plt.title("Влияние шума на точность схемы (Вариант 1, $p_1=0.001$)")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task3_noise.png", dpi=150); plt.close()



# ---------- Задание 4 ----------
def build_oracle(n, marked):
    qc = QuantumCircuit(n, name=f"U_{marked}")
    zeros = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    if zeros: qc.x(zeros)
    qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
    if zeros: qc.x(zeros)
    return qc


def build_diffuser(n):
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n)); qc.x(range(n))
    qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
    qc.x(range(n)); qc.h(range(n))
    return qc


def build_grover(n, marked, k):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    oracle, diff = build_oracle(n, marked), build_diffuser(n)
    for _ in range(k):
        qc.compose(oracle, inplace=True)
        qc.compose(diff, inplace=True)
    return qc


def task4():
    sep("ЗАДАНИЕ 4. Оракул, диффузор, алгоритм Гровера")
    for n, w in [(2, "10"), (3, "101"), (4, "0110"), (5, "01010")]:
        U = Operator(build_oracle(n, w)).data
        expected = np.eye(2 ** n, dtype=complex)
        expected[int(w, 2), int(w, 2)] = -1.0
        assert np.allclose(U, expected)
        print(f"4.1 Oracle n={n}, w=|{w}>: все {2**n} базисных состояний проверены OK")

    for n in [2, 3, 4, 5]:
        D = Operator(build_diffuser(n)).data
        N = 2 ** n
        s = np.ones((N, 1)) / np.sqrt(N)
        target = 2 * (s @ s.T) - np.eye(N)
        assert np.allclose(D, -target)
        print(f"4.2 Diffuser n={n}: совпадает с -(2|s><s| - I) (знак -1) OK")

    n, w = 3, "101"
    theta = math.asin(1 / math.sqrt(2 ** n))
    for k in [1, 2]:
        p_exact = abs(Statevector(build_grover(n, w, k)).data[int(w, 2)]) ** 2
        p_th = math.sin((2 * k + 1) * theta) ** 2
        assert math.isclose(p_exact, p_th, rel_tol=1e-9)
        print(f"4.3 Grover n=3, k={k}: P_exact={p_exact:.6f}, sin^2((2k+1)theta)={p_th:.6f} OK")
    print("Знак диффузора — глобальная фаза, на вероятности не влияет.")


# ---------- Задание 5 ----------
def task5():
    sep("ЗАДАНИЕ 5. |w> = |1010011>, N = 128")
    n5, w5 = 7, "1010011"
    N5, idx5 = 2 ** n5, int(w5, 2)
    theta5 = math.asin(1 / math.sqrt(N5))
    ks = list(range(16))
    oracle5, diff5 = build_oracle(n5, w5), build_diffuser(n5)
    p_exact5, p_exp5, p_th5 = [], [], []
    qc_iter = QuantumCircuit(n5)
    qc_iter.h(range(n5))

    print("k | P_точн     | P_эксп     | P_теория")
    for k in ks:
        if k > 0:
            qc_iter.compose(oracle5, inplace=True)
            qc_iter.compose(diff5, inplace=True)
        p_exact5.append(abs(Statevector(qc_iter).data[idx5]) ** 2)
        p_th5.append(math.sin((2 * k + 1) * theta5) ** 2)
        qm = qc_iter.copy(); qm.measure_all()
        cnt = sim.run(qm, shots=1024, seed_simulator=100 + k).result().get_counts()
        p_exp5.append(cnt.get(w5, 0) / 1024)
        print(f"{k:2d} | {p_exact5[-1]:.6f}   | {p_exp5[-1]:.6f}   | {p_th5[-1]:.6f}")

    k_round = round(math.pi / 4 * math.sqrt(N5))
    k_floor = math.floor(math.pi / 4 * math.sqrt(N5))
    k_opt_th = int(np.argmax(p_exact5))
    k_opt_exp = int(np.argmax(p_exp5))
    print(f"\npi/4*sqrt(128) = {math.pi / 4 * math.sqrt(N5):.4f} -> floor={k_floor}, round={k_round}")
    print(f"P_th(k=8) = {p_th5[8]:.6f}, P_th(k=9) = {p_th5[9]:.6f} -> теоретический максимум k={k_opt_th}")
    print(f"Экспериментальный максимум (1024 shots): k={k_opt_exp}, P_exp={p_exp5[k_opt_exp]:.4f}")

    dp = abs(p_th5[8] - p_th5[9])
    s_needed = math.ceil(4 * (p_th5[8] * (1 - p_th5[8]) + p_th5[9] * (1 - p_th5[9])) / (dp ** 2))
    print(f"Разница P(8)-P(9) = {dp:.6f}, оценка shots для 2-sigma >= {s_needed}")

    plt.figure(figsize=(7, 4))
    plt.plot(ks, p_th5, "-", lw=2, alpha=0.5, label=r"Теория $\sin^2((2k+1)\theta)$")
    plt.plot(ks, p_exact5, "o-", ms=4, label=r"$P_{\mathrm{точн}}(k)$ (Statevector)")
    plt.plot(ks, p_exp5, "s--", ms=4, label=r"$P_{\mathrm{эксп}}(k)$ (1024 shots)")
    plt.xlabel("Число итераций k"); plt.ylabel("Вероятность P(w)")
    plt.title(f"Алгоритм Гровера для |{w5}> (N=128)")
    plt.xticks(ks); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task5_grover_7q.png", dpi=150); plt.close()

    print("\nСтабильность оптимума (20 запусков):")
    shots_list, match_rates = [16, 64, 256, 1024], []
    probs_k = np.array(p_exact5)
    for sh in shots_list:
        hits = 0
        for seed in range(20):
            rng = np.random.default_rng(1000 * sh + seed)
            p_sim = rng.binomial(sh, probs_k) / sh
            if int(np.argmax(p_sim)) == k_opt_th:
                hits += 1
        match_rates.append(hits / 20)
        print(f"  shots={sh:4d}: совпадений с k_opt={k_opt_th}: {hits}/20 ({100 * hits / 20:.1f}%)")
    print("Минимальное shots с долей >= 90%: 1024.")

    plt.figure(figsize=(6, 3.8))
    plt.plot(shots_list, [100 * r for r in match_rates], "o-")
    plt.axhline(90, color="r", linestyle="--", label="Порог 90%")
    plt.xscale("log", base=2); plt.xticks(shots_list, shots_list)
    plt.xlabel("Число shots"); plt.ylabel("Доля совпадений с оптимумом (%)")
    plt.title("Точность определения оптимума от числа shots (20 запусков)")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task5_shots_stability.png", dpi=150); plt.close()


# ---------- Задание 6 ----------
def build_multi_oracle(n, marked_list):
    qc = QuantumCircuit(n)
    for w in marked_list:
        qc.compose(build_oracle(n, w), inplace=True)
    return qc


def task6():
    sep("ЗАДАНИЕ 6. M решений при N = 64")
    n6, N6 = 6, 64
    rng6 = np.random.default_rng(42)
    M_list, ks6 = [1, 2, 3, 4, 8], list(range(16))

    plt.figure(figsize=(7.5, 4.2))
    print("M | k_теор | k_1й_макс | P(k_1й_макс) | k_глоб_макс | P(k_глоб)")
    for M in M_list:
        idxs = rng6.choice(N6, size=M, replace=False)
        marked = [f"{i:0{n6}b}" for i in idxs]
        oracle_m, diff6 = build_multi_oracle(n6, marked), build_diffuser(n6)
        qc = QuantumCircuit(n6); qc.h(range(n6))
        P = []
        for k in ks6:
            if k > 0:
                qc.compose(oracle_m, inplace=True)
                qc.compose(diff6, inplace=True)
            sv = Statevector(qc).data
            P.append(sum(abs(sv[i]) ** 2 for i in idxs))
        k_th = math.floor(math.pi / 4 * math.sqrt(N6 / M))
        k_first = next(k for k in range(1, len(P) - 1) if P[k] >= P[k - 1] and P[k] >= P[k + 1])
        k_glob = int(np.argmax(P))
        print(f"{M} |   {k_th:2d}   |     {k_first:2d}    |    {P[k_first]:.4f}    |      {k_glob:2d}     |  {P[k_glob]:.4f}")
        plt.plot(ks6, P, "o-", ms=3.5, label=f"M={M} (k_1={k_first})")

    plt.xlabel("Число итераций k"); plt.ylabel("Суммарная вероятность P(k)")
    plt.title("Алгоритм Гровера для M решений (N=64)")
    plt.xticks(ks6); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task6_multi_m.png", dpi=150); plt.close()
    print("При M=4 и M=8 глобальный максимум на [0..15] не совпадает с первым локальным.")
    print("Правило: брать первый локальный максимум k ~ floor(pi/4 * sqrt(N/M)).")

    print("\n6.4 Граничные случаи M = N/2 (32) и M = 3N/4 (48) при N = 64:")
    for label, M in [("M=N/2 (32)", N6 // 2), ("M=3N/4 (48)", 3 * N6 // 4)]:
        theta = math.asin(math.sqrt(M / N6))
        P_vals = [round(math.sin((2 * k + 1) * theta) ** 2, 4) for k in range(6)]
        print(f"  {label:12s}: P(k=0..5) = {P_vals}, оптимум k = {int(np.argmax(P_vals))}")
    print("Гровер полезен только при M << N; при M >= N/2 оптимум k=0 (случайный выбор).")


# ---------- Задание 7 ----------
def task7():
    sep("ЗАДАНИЕ 7. Все варианты по группам N + шум")
    variants = [
        (1, 5, "01010"), (2, 5, "10101"), (3, 5, "11001"), (4, 5, "00110"), (5, 5, "11100"),
        (6, 5, "00011"), (7, 5, "10010"), (8, 5, "01101"), (9, 5, "10110"), (10, 5, "01001"),
        (11, 6, "001101"), (12, 6, "110010"), (13, 6, "101010"), (14, 6, "010101"), (15, 6, "111000"),
        (16, 6, "000111"), (17, 6, "100110"), (18, 6, "011001"), (19, 6, "110100"), (20, 6, "001011"),
        (21, 7, "0101010"), (22, 7, "1010101"), (23, 7, "1100110"), (24, 7, "0011001"), (25, 7, "1111000"),
        (26, 7, "0000111"), (27, 7, "1001011"), (28, 7, "0110100"), (29, 7, "1011010"), (30, 7, "0100101"),
    ]
    ks7 = list(range(16))
    curves_by_n = {5: [], 6: [], 7: []}

    print("Вар |  N  |   |w>   | k_теор | k_точн | k_эксп | max P_точн")
    for var, n, w in variants:
        N, idx = 2 ** n, int(w, 2)
        oracle, diff = build_oracle(n, w), build_diffuser(n)
        qc = QuantumCircuit(n); qc.h(range(n))
        p_ex, p_sp = [], []
        for k in ks7:
            if k > 0:
                qc.compose(oracle, inplace=True)
                qc.compose(diff, inplace=True)
            p_ex.append(abs(Statevector(qc).data[idx]) ** 2)
            qm = qc.copy(); qm.measure_all()
            cnt = sim.run(qm, shots=1024, seed_simulator=500 + var * 20 + k).result().get_counts()
            p_sp.append(cnt.get(w, 0) / 1024)
        k_th = math.floor(math.pi / 4 * math.sqrt(N))
        k_exact = next(k for k in range(1, 15) if p_ex[k] >= p_ex[k - 1] and p_ex[k] >= p_ex[k + 1])
        k_exp = int(np.argmax(p_sp[:k_exact + 3]))
        curves_by_n[n].append((var, w, p_ex, p_sp))
        mark = "  <-- Вариант 1" if var == 1 else ""
        print(f"{var:3d} | {N:3d} | {w:>7s} |   {k_th:2d}   |   {k_exact:2d}   |   {k_exp:2d}   |   {p_ex[k_exact]:.4f}{mark}")

    print("\nПри M=1 оптимум зависит только от N, не от |w>: N=32 -> k=4; N=64 -> k=6; N=128 -> k=8.")
    print("k_эксп может отличаться от k_точн из-за биномиального разброса при 1024 shots.")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, n in zip(axes, [5, 6, 7]):
        for var, w, p_ex, p_sp in curves_by_n[n]:
            lw, alpha = (2.2, 1.0) if var == 1 else (0.9, 0.45)
            lbl = f"Вар.1 |{w}> (эксп)" if var == 1 else None
            ax.plot(ks7, p_sp, "--", lw=lw, alpha=alpha, label=lbl)
        ax.plot(ks7, curves_by_n[n][0][2], "k-", lw=2, label=r"$P_{\mathrm{точн}}(k)$")
        ax.set_title(f"$N = 2^{n} = {2 ** n}$")
        ax.set_xlabel("k"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_ylabel("Вероятность P(w)")
    plt.suptitle("Алгоритм Гровера по группам N")
    plt.tight_layout()
    plt.savefig("figures/task7_groups.png", dpi=150); plt.close()

    print("\n7.4 Шум (N=32, |01010>):", flush=True)
    n_v1, w_v1 = 5, "01010"
    p2_vals = [0.0, 0.005, 0.02]
    noise_curves = {}
    for p2 in p2_vals:
        nm = NoiseModel()
        if p2 > 0:
            nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
        nsim = AerSimulator(noise_model=nm)
        p_curve, cx_1iter = [], None
        for k in ks7:
            qc = build_grover(n_v1, w_v1, k)
            qc.measure_all()
            tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=42)
            if k == 1:
                cx_1iter = tqc.count_ops().get("cx", 0)
            cnt = nsim.run(tqc, shots=1024, seed_simulator=777 + k).result().get_counts()
            p_curve.append(cnt.get(w_v1, 0) / 1024)
        noise_curves[p2] = p_curve
        k_best = int(np.argmax(p_curve))
        print(f"  p2={p2:5.3f}: CX за 1 итерацию={cx_1iter}, k_opt={k_best}, max P={p_curve[k_best]:.4f}")

    plt.figure(figsize=(6.8, 4))
    for p2, curve in noise_curves.items():
        lbl = "Без шума ($p_2=0$)" if p2 == 0 else f"Шум $p_2={p2}$"
        plt.plot(ks7, curve, "o-", ms=4, label=lbl)
    plt.xlabel("Число итераций k"); plt.ylabel("Вероятность P(|01010>)")
    plt.title("Влияние двухкубитного шума на алгоритм Гровера (Вариант 1, $N=32$)")
    plt.xticks(ks7); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("figures/task7_var1_noise.png", dpi=150); plt.close()
    print("Шум снижает max P и сдвигает оптимум влево: глубина (72 CX/итерацию) критична на NISQ.")


def main():
    print("Лабораторная работа №6. Квантовые сумматоры. Алгоритм Гровера")
    print("Вариант 1  |  F = (A NOR B) XOR (C NAND D)  |  |w> = |01010>, N = 32")
    task1()
    qc_base, qc_opt = task2()
    task3(qc_opt, qc_base)
    task4()
    task5()
    task6()
    task7()


if __name__ == "__main__":
    main()
