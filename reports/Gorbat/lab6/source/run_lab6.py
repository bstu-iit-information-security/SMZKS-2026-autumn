import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

sim = AerSimulator()


def count_gates(qc):
    ops = qc.count_ops()
    return {
        "qubits": qc.num_qubits,
        "cx": int(ops.get("cx", 0)),
        "ccx": int(ops.get("ccx", 0)),
        "x": int(ops.get("x", 0)),
        "depth": int(qc.depth()),
        "total_ops": int(sum(v for k, v in ops.items() if k not in ("barrier", "measure"))),
    }


def save_circuit_img(qc, filename):
    fig = qc.draw(output="mpl", fold=-1)
    fig.savefig(os.path.join(PLOTS_DIR, filename), dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ЗАДАНИЕ 1:
# ==============================================================================
def build_full_adder_5q(a=0, b=0, x_in=0, measure=True):
    """
    5-кубитный полный сумматор (A=0, B=1, X=2, S=3, C=4)
    только из вентилей X, CX, CCX, без вспомогательных кубитов и промежуточных измерений.
    """
    qc = QuantumCircuit(5, 2 if measure else 0)
    if a:
        qc.x(0)
    if b:
        qc.x(1)
    if x_in:
        qc.x(2)
    qc.barrier()
    qc.ccx(0, 1, 4)
    qc.cx(0, 1)
    qc.ccx(1, 2, 4)
    # S = (A ^ B) ^ X
    qc.cx(1, 3)
    qc.cx(2, 3)
    qc.cx(0, 1)
    if measure:
        qc.barrier()
        qc.measure(3, 0)  # c[0] = S
        qc.measure(4, 1)  # c[1] = C
    return qc


def build_full_adder_two_ha(a=0, b=0, x_in=0, measure=True):
    qc = QuantumCircuit(8, 2 if measure else 0)
    if a:
        qc.x(0)
    if b:
        qc.x(1)
    if x_in:
        qc.x(2)
    qc.barrier()
    # Полусумматор 1: A, B -> S1 (q3), C1 (q4)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.ccx(0, 1, 4)
    qc.barrier()
    # Полусумматор 2: S1, X -> S (q5), C2 (q6)
    qc.cx(3, 5)
    qc.cx(2, 5)
    qc.ccx(3, 2, 6)
    qc.barrier()
    # Вентиль ИЛИ: C1 (q4), C2 (q6) -> C (q7)
    qc.cx(4, 7)
    qc.cx(6, 7)
    qc.ccx(4, 6, 7)
    if measure:
        qc.barrier()
        qc.measure(5, 0)  # c[0] = S
        qc.measure(7, 1)  # c[1] = C
    return qc


def build_nbit_ripple_adder(n_bits, a_val=0, b_val=0, measure=True):
    """
    n-битный сумматор с цепочкой переноса (ripple-carry) на базе 5-кубитных полных сумматоров.
    """
    qr_a = QuantumRegister(n_bits, "a")
    qr_b = QuantumRegister(n_bits, "b")
    qr_c = QuantumRegister(n_bits, "c")
    qr_s = QuantumRegister(n_bits + 1, "s")
    if measure:
        cr = ClassicalRegister(n_bits + 1, "out")
        qc = QuantumCircuit(qr_a, qr_b, qr_c, qr_s, cr)
    else:
        qc = QuantumCircuit(qr_a, qr_b, qr_c, qr_s)

    for i in range(n_bits):
        if (a_val >> i) & 1:
            qc.x(qr_a[i])
        if (b_val >> i) & 1:
            qc.x(qr_b[i])

    for i in range(n_bits):
        c_out = qr_c[i + 1] if i < n_bits - 1 else qr_s[n_bits]
        qc.ccx(qr_a[i], qr_b[i], c_out)
        qc.cx(qr_a[i], qr_b[i])
        qc.ccx(qr_b[i], qr_c[i], c_out)
        qc.cx(qr_b[i], qr_s[i])
        qc.cx(qr_c[i], qr_s[i])
        qc.cx(qr_a[i], qr_b[i])

    if measure:
        qc.measure(qr_s, cr)
    return qc


def run_task1():
    print("=== Задание 1 ===")
    res = {}

    # 1.1: A=1, B=0, X=1
    qc_sv = build_full_adder_5q(1, 0, 1, measure=False)
    sv = Statevector.from_instruction(qc_sv)
    probs_dict = sv.probabilities_dict()
    nonzero_sv = {k: complex(v) for k, v in zip(
        [format(i, "05b") for i in range(32)], sv.data
    ) if abs(v) > 1e-10}

    qc_m = build_full_adder_5q(1, 0, 1, measure=True)
    counts = sim.run(qc_m, shots=1024, seed_simulator=42).result().get_counts()
    save_circuit_img(qc_m, "task1_fa_101.png")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    keys = list(counts.keys())
    vals = [counts[k] for k in keys]
    bars = ax.bar(keys, vals, color="#2b6cb0", width=0.4)
    ax.set_xlabel("Результат измерения (CS, биты c[1]c[0])")
    ax.set_ylabel("Число запусков (shots)")
    ax.set_title("Полный сумматор для A=1, B=0, X=1 (shots=1024)")
    ax.set_ylim(0, 1150)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 25, str(v), ha="center", fontweight="bold")
    fig.savefig(os.path.join(PLOTS_DIR, "task1_hist_101.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    res["part1_1"] = {
        "statevector_nonzero": {k: [float(v.real), float(v.imag)] for k, v in nonzero_sv.items()},
        "counts": {k: int(v) for k, v in counts.items()},
    }
    print("1.1 Statevector nonzero:", res["part1_1"]["statevector_nonzero"])
    print("1.1 Counts:", counts)

    table_5q = []
    for a in (0, 1):
        for b in (0, 1):
            for x_in in (0, 1):
                exp_s = a ^ b ^ x_in
                exp_c = (a & b) | (a & x_in) | (b & x_in)
                qc = build_full_adder_5q(a, b, x_in, measure=True)
                cnt = sim.run(qc, shots=256, seed_simulator=42).result().get_counts()
                assert len(cnt) == 1, f"Unexpected superposition: {cnt}"
                bitstr = next(iter(cnt.keys()))  # c[1]c[0] = C S
                got_c = int(bitstr[0])
                got_s = int(bitstr[1])
                assert got_s == exp_s and got_c == exp_c, f"Mismatch for {a},{b},{x_in}"
                table_5q.append({
                    "A": a, "B": b, "X": x_in,
                    "exp_S": exp_s, "exp_C": exp_c,
                    "got_S": got_s, "got_C": got_c,
                    "ok": True
                })
    stats_5q = count_gates(build_full_adder_5q(0, 0, 0, measure=False))
    save_circuit_img(build_full_adder_5q(0, 0, 0, measure=False), "task1_fa_5q.png")
    res["part1_2"] = {"table": table_5q, "stats": stats_5q}
    print("1.2 5q stats:", stats_5q)

    table_2ha = []
    for a in (0, 1):
        for b in (0, 1):
            for x_in in (0, 1):
                exp_s = a ^ b ^ x_in
                exp_c = (a & b) | (a & x_in) | (b & x_in)
                qc = build_full_adder_two_ha(a, b, x_in, measure=True)
                cnt = sim.run(qc, shots=256, seed_simulator=42).result().get_counts()
                assert len(cnt) == 1
                bitstr = next(iter(cnt.keys()))
                got_c = int(bitstr[0])
                got_s = int(bitstr[1])
                assert got_s == exp_s and got_c == exp_c
                table_2ha.append({
                    "A": a, "B": b, "X": x_in,
                    "exp_S": exp_s, "exp_C": exp_c,
                    "got_S": got_s, "got_C": got_c,
                    "ok": True
                })
    stats_2ha = count_gates(build_full_adder_two_ha(0, 0, 0, measure=False))
    save_circuit_img(build_full_adder_two_ha(0, 0, 0, measure=False), "task1_fa_2ha.png")
    res["part1_3"] = {"table": table_2ha, "stats": stats_2ha}
    print("1.3 2HA+OR stats:", stats_2ha)

    passed = 0
    for a_val in range(16):
        for b_val in range(16):
            qc = build_nbit_ripple_adder(4, a_val, b_val, measure=True)
            cnt = sim.run(qc, shots=16, seed_simulator=42).result().get_counts()
            assert len(cnt) == 1
            got = int(next(iter(cnt.keys())), 2)
            assert got == a_val + b_val, f"4-bit fail: {a_val}+{b_val} != {got}"
            passed += 1
    assert passed == 256

    scaling = []
    for n_bits in (2, 3, 4):
        qc_n = build_nbit_ripple_adder(n_bits, 0, 0, measure=False)
        st = count_gates(qc_n)
        st["n_bits"] = n_bits
        scaling.append(st)
        if n_bits == 4:
            save_circuit_img(qc_n, "task1_adder_4bit.png")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ns = [s["n_bits"] for s in scaling]
    depths = [s["depth"] for s in scaling]
    qubits = [s["qubits"] for s in scaling]
    ax.plot(ns, depths, "o-", linewidth=2, markersize=8, color="#2b6cb0", label="Глубина схемы (depth)")
    ax.plot(ns, qubits, "s--", linewidth=2, markersize=8, color="#c53030", label="Число кубитов")
    for x, y in zip(ns, depths):
        ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    for x, y in zip(ns, qubits):
        ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, -15), ha="center", fontweight="bold")
    ax.set_xticks(ns)
    ax.set_xlabel("Разрядность сумматора (бит)")
    ax.set_ylabel("Значение метрики")
    ax.set_title("Рост глубины и числа кубитов цепочечного сумматора")
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task1_scaling.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    res["part1_4"] = {"passed_256": passed, "scaling": scaling}
    print("1.4 passed:", passed, "scaling:", scaling)
    return res


# ==============================================================================
# ЗАДАНИЕ 2:
# ==============================================================================
def gate_not(qc, target):
    qc.x(target)


def gate_not_copy(qc, src, dst):
    """Записывает ~src в чистый кубит dst, не изменяя src."""
    qc.cx(src, dst)
    qc.x(dst)


def gate_and(qc, a, b, dst):
    qc.ccx(a, b, dst)


def gate_nand(qc, a, b, dst):
    qc.ccx(a, b, dst)
    qc.x(dst)


def gate_xor(qc, a, b, dst):
    qc.cx(a, dst)
    qc.cx(b, dst)


def gate_or(qc, a, b, dst):
    qc.cx(a, dst)
    qc.cx(b, dst)
    qc.ccx(a, b, dst)


def gate_or_demorgan(qc, a, b, dst):
    """OR через закон де Моргана: ~(~a & ~b), 0 CX, 1 CCX, сохраняет a и b."""
    gate_not(qc, a)
    gate_not(qc, b)
    gate_and(qc, a, b, dst)
    gate_not(qc, dst)
    gate_not(qc, a)
    gate_not(qc, b)


def gate_nor(qc, a, b, dst):
    gate_or(qc, a, b, dst)
    qc.x(dst)


def gate_maj(qc, a, b, c, dst):
    qc.ccx(a, b, dst)
    qc.ccx(a, c, dst)
    qc.ccx(b, c, dst)


def classical_F(a, b, c, d):
    return int((a and (not b)) or ((not c) and d))


def build_basic(a_val=0, b_val=0, c_val=0, d_val=0, measure=True):
    qr_in = QuantumRegister(4, "in")
    qr_anc = QuantumRegister(5, "anc")
    qr_out = QuantumRegister(1, "out")
    if measure:
        cr_out = ClassicalRegister(1, "c_out")
        cr_anc = ClassicalRegister(5, "c_anc")
        qc = QuantumCircuit(qr_in, qr_anc, qr_out, cr_out, cr_anc)
    else:
        qc = QuantumCircuit(qr_in, qr_anc, qr_out)

    for idx, val in enumerate((a_val, b_val, c_val, d_val)):
        if val:
            qc.x(qr_in[idx])

    compute = QuantumCircuit(9, name="compute_basic")
    # t1 = ~B -> anc[0] (idx 4)
    gate_not_copy(compute, 1, 4)
    # t2 = A & t1 -> anc[1] (idx 5)
    gate_and(compute, 0, 4, 5)
    # t3 = ~C -> anc[2] (idx 6)
    gate_not_copy(compute, 2, 6)
    # t4 = t3 & D -> anc[3] (idx 7)
    gate_and(compute, 6, 3, 7)
    # t5 = t2 | t4 -> anc[4] (idx 8)
    gate_or(compute, 5, 7, 8)

    qc.compose(compute, list(range(9)), inplace=True)
    qc.barrier()
    qc.cx(qr_anc[4], qr_out[0])
    qc.barrier()
    qc.compose(compute.inverse(), list(range(9)), inplace=True)

    if measure:
        qc.barrier()
        qc.measure(qr_out[0], cr_out[0])
        qc.measure(qr_anc, cr_anc)
    return qc


def build_optimized(a_val=0, b_val=0, c_val=0, d_val=0, measure=True):
    qr_in = QuantumRegister(4, "in")
    qr_anc = QuantumRegister(2, "anc")
    qr_out = QuantumRegister(1, "out")
    if measure:
        cr_out = ClassicalRegister(1, "c_out")
        cr_anc = ClassicalRegister(2, "c_anc")
        qc = QuantumCircuit(qr_in, qr_anc, qr_out, cr_out, cr_anc)
    else:
        qc = QuantumCircuit(qr_in, qr_anc, qr_out)

    for idx, val in enumerate((a_val, b_val, c_val, d_val)):
        if val:
            qc.x(qr_in[idx])

    compute = QuantumCircuit(6, name="compute_opt")
    gate_not(compute, 1)
    gate_and(compute, 0, 1, 4)
    gate_not(compute, 1)
    gate_not(compute, 2)
    gate_and(compute, 2, 3, 5)
    gate_not(compute, 2)

    qc.compose(compute, list(range(6)), inplace=True)
    qc.barrier()
    gate_or_demorgan(qc, qr_anc[0], qr_anc[1], qr_out[0])
    qc.barrier()
    qc.compose(compute.inverse(), list(range(6)), inplace=True)

    if measure:
        qc.barrier()
        qc.measure(qr_out[0], cr_out[0])
        qc.measure(qr_anc, cr_anc)
    return qc


def verify_circuit(builder, n_anc, shots=1024):
    rows = []
    for x in range(16):
        a = (x >> 3) & 1
        b = (x >> 2) & 1
        c = (x >> 1) & 1
        d = x & 1
        f_cls = classical_F(a, b, c, d)
        qc = builder(a, b, c, d, measure=True)
        cnt = sim.run(qc, shots=shots, seed_simulator=42).result().get_counts()
        assert len(cnt) == 1, f"Non-deterministic output: {cnt}"
        bitstr = next(iter(cnt.keys()))  # format: "<c_anc> <c_out>"
        anc_bits, out_bit = bitstr.split(" ")
        f_q = int(out_bit)
        anc_ok = (anc_bits == "0" * n_anc)
        assert f_q == f_cls, f"Mismatch at {a}{b}{c}{d}: {f_q} != {f_cls}"
        assert anc_ok, f"Ancilla not reset at {a}{b}{c}{d}: {anc_bits}"
        rows.append({
            "A": a, "B": b, "C": c, "D": d,
            "F_cls": f_cls, "F_q": f_q, "anc_zero": anc_ok, "status": "OK"
        })
    return rows


def run_task2():
    print("=== Задание 2 (Вариант 3) ===")
    rows_basic = verify_circuit(build_basic, n_anc=5, shots=1024)
    rows_opt = verify_circuit(build_optimized, n_anc=2, shots=1024)

    qc_basic = build_basic(0, 0, 0, 0, measure=False)
    qc_opt = build_optimized(0, 0, 0, 0, measure=False)
    save_circuit_img(qc_basic, "task2_basic.png")
    save_circuit_img(qc_opt, "task2_optimized.png")

    stats_basic = count_gates(qc_basic)
    stats_opt = count_gates(qc_opt)

    basis = ['rz', 'sx', 'x', 'cx']
    t_basic = transpile(qc_basic, basis_gates=basis, optimization_level=1, seed_transpiler=42)
    t_opt = transpile(qc_opt, basis_gates=basis, optimization_level=1, seed_transpiler=42)
    stats_basic["transpiled_cx"] = int(t_basic.count_ops().get("cx", 0))
    stats_basic["transpiled_depth"] = int(t_basic.depth())
    stats_opt["transpiled_cx"] = int(t_opt.count_ops().get("cx", 0))
    stats_opt["transpiled_depth"] = int(t_opt.depth())

    print("Basic stats:", stats_basic)
    print("Optimized stats:", stats_opt)

    return {
        "rows_basic": rows_basic,
        "rows_opt": rows_opt,
        "stats_basic": stats_basic,
        "stats_opt": stats_opt,
    }


# ==============================================================================
# ЗАДАНИЕ 3:
# ==============================================================================
def make_noise_model(p1, p2):
    nm = NoiseModel()
    if p1 > 0:
        err1 = depolarizing_error(p1, 1)
        nm.add_all_qubit_quantum_error(err1, ['rz', 'sx', 'x', 'u', 'u1', 'u2', 'u3', 'h'])
    if p2 > 0:
        err2 = depolarizing_error(p2, 2)
        nm.add_all_qubit_quantum_error(err2, ['cx'])
    return nm


def eval_noise(builder, p1, p2_list, shots=1024):
    basis = ['rz', 'sx', 'x', 'cx']
    accs = []
    cx_counts = []
    for p2 in p2_list:
        nm = make_noise_model(p1, p2)
        noisy_sim = AerSimulator(noise_model=nm)
        correct_total = 0
        total_shots = 0
        cx_sample = 0
        for x in range(16):
            a, b, c, d = (x >> 3) & 1, (x >> 2) & 1, (x >> 1) & 1, x & 1
            f_cls = classical_F(a, b, c, d)
            qc = builder(a, b, c, d, measure=True)
            tqc = transpile(qc, basis_gates=basis, optimization_level=1, seed_transpiler=42)
            if x == 0:
                cx_sample = int(tqc.count_ops().get("cx", 0))
            cnt = noisy_sim.run(tqc, shots=shots, seed_simulator=100 + x).result().get_counts()
            for bitstr, count in cnt.items():
                _, out_bit = bitstr.split(" ")
                if int(out_bit) == f_cls:
                    correct_total += count
                total_shots += count
        accs.append(correct_total / total_shots)
        cx_counts.append(cx_sample)
    return accs, cx_counts[0]


def run_task3():
    print("=== Задание 3 (Шум) ===")
    p1 = 0.001
    p2_list = [0.0, 0.001, 0.005, 0.01, 0.02]
    acc_opt, cx_opt = eval_noise(build_optimized, p1, p2_list, shots=1024)
    acc_basic, cx_basic = eval_noise(build_basic, p1, p2_list, shots=1024)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(p2_list, [a * 100 for a in acc_opt], "o-", linewidth=2.2, markersize=7,
            color="#2b6cb0", label=f"Оптимизированная схема (CX={cx_opt})")
    ax.plot(p2_list, [a * 100 for a in acc_basic], "s--", linewidth=2.2, markersize=7,
            color="#c53030", label=f"Базовая схема (CX={cx_basic})")
    for idx, (p2, ao, ab) in enumerate(zip(p2_list, acc_opt, acc_basic)):
        dx = -10 if idx == 0 else (10 if idx == 1 else 0)
        ax.annotate(f"{ao*100:.1f}%", (p2, ao*100), textcoords="offset points", xytext=(dx, 8), ha="center", fontsize=8.5, color="#2b6cb0")
        ax.annotate(f"{ab*100:.1f}%", (p2, ab*100), textcoords="offset points", xytext=(dx, -15), ha="center", fontsize=8.5, color="#c53030")
    ax.set_xlabel("Вероятность двухкубитной деполяризующей ошибки $p_2$")
    ax.set_ylabel("Доля правильных ответов (%)")
    ax.set_title("Влияние шума на точность схем варианта 3 ($p_1 = 0.001$)")
    ax.set_ylim(50, 105)
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task3_noise.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    res = {
        "p1": p1,
        "p2_list": p2_list,
        "acc_opt": acc_opt,
        "acc_basic": acc_basic,
        "cx_opt": cx_opt,
        "cx_basic": cx_basic,
    }
    print("Task 3 opt:", [round(x, 4) for x in acc_opt], "CX:", cx_opt)
    print("Task 3 basic:", [round(x, 4) for x in acc_basic], "CX:", cx_basic)
    return res


# ==============================================================================
# ЗАДАНИЕ 4:
# ==============================================================================
def apply_mcz(qc, qubits):
    n = len(qubits)
    if n == 1:
        qc.z(qubits[0])
    elif n == 2:
        qc.cz(qubits[0], qubits[1])
    else:
        qc.h(qubits[-1])
        qc.mcx(qubits[:-1], qubits[-1])
        qc.h(qubits[-1])


def build_oracle(n, marked):
    if isinstance(marked, str):
        marked_list = [marked]
    else:
        marked_list = list(marked)

    qc = QuantumCircuit(n, name="Oracle")
    qubits = list(range(n))
    for w in marked_list:
        assert len(w) == n, f"Length mismatch: {len(w)} != {n}"
        zeros = [i for i, ch in enumerate(reversed(w)) if ch == "0"]
        for q in zeros:
            qc.x(q)
        apply_mcz(qc, qubits)
        for q in zeros:
            qc.x(q)
    return qc


def build_diffuser(n):
    qc = QuantumCircuit(n, name="Diffuser")
    qubits = list(range(n))
    qc.h(qubits)
    qc.x(qubits)
    apply_mcz(qc, qubits)
    qc.x(qubits)
    qc.h(qubits)
    return qc


def build_grover_circuit(n, marked, k, measure=True):
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(range(n))
    oracle = build_oracle(n, marked)
    diffuser = build_diffuser(n)
    for _ in range(k):
        qc.compose(oracle, range(n), inplace=True)
        qc.compose(diffuser, range(n), inplace=True)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def exact_prob_grover(n, marked, k):
    qc = build_grover_circuit(n, marked, k, measure=False)
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    if isinstance(marked, str):
        return float(probs.get(marked, 0.0))
    return float(sum(probs.get(w, 0.0) for w in marked))


def run_task4():
    print("=== Задание 4 ===")
    oracle_tests = []
    test_marked = {2: "10", 3: "101", 4: "0110", 5: "10110"}
    for n, w in test_marked.items():
        ora = build_oracle(n, w)
        mat = Operator(ora).data
        w_idx = int(w, 2)
        expected_diag = np.ones(2**n, dtype=complex)
        expected_diag[w_idx] = -1.0
        expected_mat = np.diag(expected_diag)
        max_err = float(np.max(np.abs(mat - expected_mat)))
        assert max_err < 1e-12, f"Oracle error for n={n}: {max_err}"
        oracle_tests.append({"n": n, "marked": w, "states_checked": 2**n, "max_err": max_err})

    diffuser_tests = []
    for n in (2, 3, 4, 5):
        diff = build_diffuser(n)
        mat = Operator(diff).data
        N = 2**n
        s = np.ones((N, 1), dtype=complex) / np.sqrt(N)
        target = 2 * (s @ s.conj().T) - np.eye(N, dtype=complex)
        err_minus = float(np.max(np.abs(mat + target)))
        err_plus = float(np.max(np.abs(mat - target)))
        assert err_minus < 1e-12, f"Diffuser mismatch for n={n}: {err_minus}"
        diffuser_tests.append({
            "n": n, "err_vs_minus_Us": err_minus, "err_vs_plus_Us": err_plus
        })

    n = 3
    N = 2**n
    w = "101"
    theta = math.asin(1.0 / math.sqrt(N))
    grover_n3 = []
    for k in (1, 2):
        p_exact = exact_prob_grover(n, w, k)
        p_theor = math.sin((2 * k + 1) * theta) ** 2
        assert abs(p_exact - p_theor) < 1e-12
        grover_n3.append({"k": k, "p_exact": p_exact, "p_theor": p_theor, "diff": abs(p_exact - p_theor)})

    save_circuit_img(build_grover_circuit(3, "101", 1, measure=True), "task4_grover_n3.png")

    print("Oracle tests OK:", oracle_tests)
    print("Diffuser tests OK:", diffuser_tests)
    print("Grover n=3 OK:", grover_n3)
    return {
        "oracle_tests": oracle_tests,
        "diffuser_tests": diffuser_tests,
        "grover_n3": grover_n3,
    }


# ==============================================================================
# ЗАДАНИЕ 5:
# ==============================================================================
def run_task5():
    print("=== Задание 5 ===")
    n = 7
    N = 2**n
    w = "1010011"
    theta = math.asin(1.0 / math.sqrt(N))
    ks = list(range(16))

    p_exact = []
    p_theor = []
    p_exp = []
    for k in ks:
        pe = exact_prob_grover(n, w, k)
        pt = math.sin((2 * k + 1) * theta) ** 2
        qc = build_grover_circuit(n, w, k, measure=True)
        cnt = sim.run(qc, shots=1024, seed_simulator=42 + k).result().get_counts()
        p_exact.append(pe)
        p_theor.append(pt)
        p_exp.append(cnt.get(w, 0) / 1024.0)

    k_formula_float = (math.pi / 4.0) * math.sqrt(N)
    k_floor = math.floor(k_formula_float)
    k_round = round(k_formula_float)
    k_opt_exact = int(np.argmax(p_exact))
    k_opt_exp = int(np.argmax(p_exp))

    k_dense = np.linspace(0, 15, 400)
    p_dense = np.sin((2 * k_dense + 1) * theta) ** 2

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(k_dense, p_dense, "-", color="#a0aec0", linewidth=1.8, label=r"Теория $\sin^2((2k+1)\theta)$")
    ax.plot(ks, p_exact, "o-", color="#2b6cb0", linewidth=2, markersize=6, label=r"$P_{\mathrm{точн}}(k)$ (Statevector)")
    ax.plot(ks, p_exp, "s--", color="#c53030", linewidth=1.6, markersize=6, label=r"$P_{\mathrm{эксп}}(k)$ (1024 shots)")
    ax.axvline(k_opt_exact, color="#2b6cb0", linestyle=":", alpha=0.6, label=f"Теор. оптимум k={k_opt_exact}")
    ax.set_xticks(ks)
    ax.set_xlabel("Число итераций k")
    ax.set_ylabel("Вероятность обнаружения |1010011⟩")
    ax.set_title("Алгоритм Гровера для |w⟩ = |1010011⟩ (N = 128)")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(PLOTS_DIR, "task5_probs.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    shots_levels = [16, 64, 256, 1024]
    svs = [Statevector.from_instruction(build_grover_circuit(n, w, k, measure=False)) for k in ks]
    match_rates = {}
    for sh in shots_levels:
        matches = 0
        for run_idx in range(20):
            rng = np.random.default_rng(1000 * sh + run_idx)
            run_probs = []
            for k in ks:
                hits = rng.binomial(sh, p_exact[k])
                run_probs.append(hits / sh)
            best_k = int(np.argmax(run_probs))
            if best_k == k_opt_exact:
                matches += 1
        match_rates[sh] = matches / 20.0

    extra_rates = {}
    for sh in [2048, 4096, 8192]:
        matches = 0
        for run_idx in range(20):
            rng = np.random.default_rng(1000 * sh + run_idx)
            run_probs = [rng.binomial(sh, p_exact[k]) / sh for k in ks]
            if int(np.argmax(run_probs)) == k_opt_exact:
                matches += 1
        extra_rates[sh] = matches / 20.0

    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = shots_levels
    ys = [match_rates[s] * 100 for s in xs]
    ax.plot(xs, ys, "o-", linewidth=2.2, markersize=8, color="#2b6cb0", label="Доля совпадений (20 запусков)")
    ax.axhline(90, color="#c53030", linestyle="--", linewidth=1.5, label="Порог 90%")
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in xs])
    ax.set_xlabel("Число измерений (shots)")
    ax.set_ylabel("Доля совпадений с теор. оптимумом (%)")
    ax.set_title("Устойчивость определения оптимума k от числа shots (N = 128)")
    ax.set_ylim(0, 110)
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task5_shots_stability.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    res = {
        "ks": ks,
        "p_exact": p_exact,
        "p_theor": p_theor,
        "p_exp": p_exp,
        "k_formula_float": k_formula_float,
        "k_floor": k_floor,
        "k_round": k_round,
        "p_at_floor": p_exact[k_floor],
        "p_at_round": p_exact[k_round],
        "k_opt_exact": k_opt_exact,
        "k_opt_exp": k_opt_exp,
        "match_rates": match_rates,
        "extra_rates": extra_rates,
    }
    print(f"Task 5: floor={k_floor} (P={p_exact[k_floor]:.5f}), round={k_round} (P={p_exact[k_round]:.5f}), opt_exact={k_opt_exact}, opt_exp={k_opt_exp}")
    print("Match rates:", match_rates, "Extra:", extra_rates)
    return res


# ==============================================================================
# ЗАДАНИЕ 6:
# ==============================================================================
def first_local_max(arr):
    for i in range(1, len(arr) - 1):
        if arr[i] >= arr[i - 1] and arr[i] > arr[i + 1]:
            return i
    return int(np.argmax(arr))


def run_task6():
    print("=== Задание 6 ===")
    n = 6
    N = 2**n
    ks = list(range(16))
    M_list = [1, 2, 3, 4, 8]
    rng = np.random.default_rng(2026)

    curves = {}
    summary = []
    for M in M_list:
        indices = rng.choice(N, size=M, replace=False)
        marked = [format(int(idx), f"0{n}b") for idx in indices]
        probs = [exact_prob_grover(n, marked, k) for k in ks]
        curves[M] = probs
        k_theor = math.floor((math.pi / 4.0) * math.sqrt(N / M))
        k_first = first_local_max(probs)
        k_global = int(np.argmax(probs))
        summary.append({
            "M": M,
            "marked": marked,
            "k_theor": k_theor,
            "k_first_max": k_first,
            "p_first_max": probs[k_first],
            "k_global_max": k_global,
            "p_global_max": probs[k_global],
        })

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#2b6cb0", "#2f855a", "#d69e2e", "#c53030", "#805ad5"]
    for M, col in zip(M_list, colors):
        ax.plot(ks, curves[M], "o-", linewidth=2, markersize=5, color=col, label=f"M = {M}")
    ax.set_xticks(ks)
    ax.set_xlabel("Число итераций k")
    ax.set_ylabel("Вероятность успеха P(k)")
    ax.set_title("Зависимость вероятности успеха от числа итераций для M решений (N = 64)")
    ax.set_ylim(-0.02, 1.06)
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task6_multi_M.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    special = {}
    for label, M in [("N/2", N // 2), ("3N/4", 3 * N // 4)]:
        indices = rng.choice(N, size=M, replace=False)
        marked = [format(int(idx), f"0{n}b") for idx in indices]
        probs = [exact_prob_grover(n, marked, k) for k in ks[:8]]
        special[label] = {
            "M": M,
            "probs_k0_7": probs,
            "k_opt": int(np.argmax(probs)),
            "p_opt": float(max(probs)),
        }

    fig, ax = plt.subplots(figsize=(6.8, 4))
    ks8 = list(range(8))
    ax.plot(ks8, special["N/2"]["probs_k0_7"], "o-", linewidth=2, markersize=7, color="#2b6cb0", label="M = N/2 = 32")
    ax.plot(ks8, special["3N/4"]["probs_k0_7"], "s--", linewidth=2, markersize=7, color="#c53030", label="M = 3N/4 = 48")
    ax.set_xticks(ks8)
    ax.set_xlabel("Число итераций k")
    ax.set_ylabel("Вероятность успеха P(k)")
    ax.set_title("Алгоритм Гровера при большом числе решений (N = 64)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task6_special_M.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Task 6 summary:")
    for row in summary:
        print(f"  M={row['M']}: k_theor={row['k_theor']}, k_first={row['k_first_max']} (P={row['p_first_max']:.4f}), k_glob={row['k_global_max']} (P={row['p_global_max']:.4f})")
    print("Task 6 special:", {k: (v["k_opt"], round(v["p_opt"], 4), [round(x, 3) for x in v["probs_k0_7"][:5]]) for k, v in special.items()})

    return {"summary": summary, "curves": {str(k): v for k, v in curves.items()}, "special": special}


# ==============================================================================
# ЗАДАНИЕ 7:
# ==============================================================================
def run_task7():
    print("=== Задание 7 (Вариант 3) ===")
    var_id = 3
    n = 5
    N = 2**n
    w = "11001"
    ks = list(range(16))

    p_exact = []
    p_exp = []
    for k in ks:
        qc_sv = build_grover_circuit(n, w, k, measure=False)
        sv = Statevector.from_instruction(qc_sv)
        pe = float(sv.probabilities_dict().get(w, 0.0))
        p_exact.append(pe)

        qc_m = build_grover_circuit(n, w, k, measure=True)
        cnt = sim.run(qc_m, shots=1024, seed_simulator=300 + k).result().get_counts()
        p_exp.append(cnt.get(w, 0) / 1024.0)

    k_theor = math.floor((math.pi / 4.0) * math.sqrt(N))
    k_exact_first = first_local_max(p_exact)
    window_end = min(15, int(round(1.5 * k_exact_first)) + 1)
    k_exp_first = int(np.argmax(p_exp[:window_end + 1]))

    theta = math.asin(1.0 / math.sqrt(N))
    k_dense = np.linspace(0, 15, 400)
    p_dense = np.sin((2 * k_dense + 1) * theta) ** 2

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(k_dense, p_dense, "-", color="#a0aec0", linewidth=1.6, label=r"Теория $\sin^2((2k+1)\theta)$")
    ax.plot(ks, p_exact, "o-", color="#1a365d", linewidth=2.2, markersize=6, label=r"$P_{\mathrm{точн}}(k)$ (Statevector)")
    ax.plot(ks, p_exp, "s--", color="#c53030", linewidth=1.8, markersize=5.5, label=r"$P_{\mathrm{эксп}}(k)$ (1024 shots)")
    ax.axvline(k_exact_first, color="#2b6cb0", linestyle=":", alpha=0.7, label=f"Первый оптимум k = {k_exact_first}")
    ax.set_xticks(ks)
    ax.set_xlabel("Число итераций k")
    ax.set_ylabel("Вероятность обнаружения |11001⟩")
    ax.set_title("Алгоритм Гровера — Вариант 3 (N = 2⁵ = 32, |w⟩ = |11001⟩)")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(PLOTS_DIR, "task7.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "variant": var_id,
        "n": n,
        "N": N,
        "w": w,
        "k_theor": k_theor,
        "k_exact": k_exact_first,
        "k_exp": k_exp_first,
        "max_p_exact": max(p_exact[:window_end + 1]),
        "ks": ks,
        "p_exact": p_exact,
        "p_exp": p_exp,
    }

    basis = ['rz', 'sx', 'x', 'cx']
    ks_noise = list(range(11))
    noise_results = {"ks": ks_noise, "ideal": [], "p2_0.005": [], "p2_0.02": [], "cx_per_k": [], "depth_per_k": []}

    nm_005 = make_noise_model(0.0, 0.005)
    nm_020 = make_noise_model(0.0, 0.02)
    sim_005 = AerSimulator(noise_model=nm_005)
    sim_020 = AerSimulator(noise_model=nm_020)

    for k in ks_noise:
        noise_results["ideal"].append(p_exact[k])
        qc = build_grover_circuit(n, w, k, measure=True)
        tqc = transpile(qc, basis_gates=basis, optimization_level=1, seed_transpiler=42)
        noise_results["cx_per_k"].append(int(tqc.count_ops().get("cx", 0)))
        noise_results["depth_per_k"].append(int(tqc.depth()))

        cnt1 = sim_005.run(tqc, shots=1024, seed_simulator=700 + k).result().get_counts()
        cnt2 = sim_020.run(tqc, shots=1024, seed_simulator=800 + k).result().get_counts()
        noise_results["p2_0.005"].append(cnt1.get(w, 0) / 1024.0)
        noise_results["p2_0.02"].append(cnt2.get(w, 0) / 1024.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.plot(ks_noise, noise_results["ideal"], "o-", linewidth=2.2, color="#1a365d", label="Без шума (идеальный)")
    ax.plot(ks_noise, noise_results["p2_0.005"], "s--", linewidth=2.0, color="#d69e2e", label=r"Шум $p_2 = 0.005$")
    ax.plot(ks_noise, noise_results["p2_0.02"], "^:", linewidth=2.0, color="#c53030", label=r"Шум $p_2 = 0.02$")
    ax.axhline(1.0 / 32, color="#718096", linestyle="-.", linewidth=1.2, label="Случайное угадывание (1/32 ≈ 3.1%)")
    ax.set_xticks(ks_noise)
    ax.set_xlabel("Число итераций k")
    ax.set_ylabel("Вероятность обнаружения |11001⟩")
    ax.set_title("Влияние двухкубитного шума на алгоритм Гровера (Вариант 3, N = 32)")
    ax.set_ylim(-0.02, 1.06)
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "task7_noise.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Task 7 Var 3: k_theor={k_theor}, k_exact={k_exact_first}, k_exp={k_exp_first}, max_p={summary['max_p_exact']:.5f}")
    for i, k in enumerate(ks_noise):
        print(f"  k={k:2d}: CX={noise_results['cx_per_k'][i]:3d}, depth={noise_results['depth_per_k'][i]:3d}, ideal={noise_results['ideal'][i]:.3f}, p005={noise_results['p2_0.005'][i]:.3f}, p020={noise_results['p2_0.02'][i]:.3f}")

    return {"var3": summary, "noise": noise_results}


def main():
    all_res = {
        "task1": run_task1(),
        "task2": run_task2(),
        "task3": run_task3(),
        "task4": run_task4(),
        "task5": run_task5(),
        "task6": run_task6(),
        "task7": run_task7(),
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print("\nALL TASKS COMPLETED SUCCESSFULLY! Results saved to results.json")


if __name__ == "__main__":
    main()
