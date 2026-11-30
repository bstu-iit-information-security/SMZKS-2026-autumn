import os
import json
import math
from math import gcd, comb, ceil, log2
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sympy

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Statevector, partial_trace
from qiskit_aer import AerSimulator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

sim = AerSimulator()


def save_circuit_img(qc, filename):
    fig = qc.draw(output="mpl", fold=-1)
    fig.savefig(os.path.join(PLOTS_DIR, filename), dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# ЗАДАНИЕ 1:
# ==============================================================================
def twobit_function(case: int):
    if case not in (1, 2, 3, 4):
        raise ValueError("case must be 1..4")
    f = QuantumCircuit(2, name=f"f_{case}")
    if case in (2, 3):
        f.cx(0, 1)
    if case in (3, 4):
        f.x(1)
    return f


def classical_twobit_type(case: int):

    return "постоянная" if case in (1, 4) else "сбалансированная"


def build_deutsch_circuit(oracle, include_x=True, include_first_h=True, include_last_h=True, measure=True):
    qc = QuantumCircuit(2, 1 if measure else 0)
    if include_x:
        qc.x(1)
    if include_first_h:
        qc.h(0)
    qc.h(1)
    qc.barrier()
    gate = oracle.to_gate(label="U_f")
    qc.append(gate, [0, 1])
    qc.barrier()
    if include_last_h:
        qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc


def deutsch_decide(oracle):
    """Принимает схему оракула как чёрный ящик с ровно одним вызовом oracle.to_gate()."""
    qc = build_deutsch_circuit(oracle, include_x=True, include_first_h=True, include_last_h=True, measure=True)
    ops = qc.count_ops()
    assert ops.get(oracle.name, 0) == 1 or sum(1 for inst in qc.data if inst.operation.label == "U_f") == 1
    tqc = transpile(qc, sim)
    counts = sim.run(tqc, shots=1024, seed_simulator=42).result().get_counts()
    return "сбалансированная" if "1" in counts and counts.get("1", 0) > counts.get("0", 0) else "постоянная"


def run_task1():
    print("=== Задание 1 ( функция 3) ===")
    ora3 = twobit_function(3)
    qc3 = build_deutsch_circuit(ora3)
    save_circuit_img(qc3, "lab7_task1_deutsch_f3.png")
    tqc3 = transpile(qc3, sim)
    counts3 = sim.run(tqc3, shots=1024, seed_simulator=42).result().get_counts()
    decided3 = "сбалансированная" if counts3.get("1", 0) == 1024 else "постоянная"
    assert decided3 == classical_twobit_type(3)

    qc3_sv = build_deutsch_circuit(ora3, include_last_h=False, measure=False)
    sv3 = Statevector.from_instruction(qc3_sv.decompose())
    rho0 = partial_trace(sv3, [1])
    minus_state = np.array([1.0, -1.0]) / np.sqrt(2)
    rho_minus = np.outer(minus_state, minus_state.conj())
    err_rho = float(np.max(np.abs(rho0.data - rho_minus)))
    assert err_rho < 1e-12

    no_x_rows = []
    for c in (1, 2, 3, 4):
        qc = build_deutsch_circuit(twobit_function(c), include_x=False)
        cnt = sim.run(transpile(qc, sim), shots=1024, seed_simulator=42).result().get_counts()
        res_type = "сбалансированная" if cnt.get("1", 0) > cnt.get("0", 0) else "постоянная"
        no_x_rows.append({
            "case": c, "counts": cnt, "result": res_type,
            "true": classical_twobit_type(c), "correct": res_type == classical_twobit_type(c)
        })

    no_h0_rows = []
    for c in (1, 2, 3, 4):
        qc = build_deutsch_circuit(twobit_function(c), include_first_h=False)
        cnt = sim.run(transpile(qc, sim), shots=1024, seed_simulator=42).result().get_counts()
        no_h0_rows.append({
            "case": c, "counts": cnt, "p0": cnt.get("0", 0) / 1024.0, "p1": cnt.get("1", 0) / 1024.0,
            "true": classical_twobit_type(c)
        })

    for c in (1, 2, 3, 4):
        assert deutsch_decide(twobit_function(c)) == classical_twobit_type(c)
    rng = np.random.default_rng(777)
    for _ in range(100):
        c = int(rng.integers(1, 5))
        assert deutsch_decide(twobit_function(c)) == classical_twobit_type(c)

    print("1.1 counts f3:", counts3, "-> OK")
    print("1.2 rho0 vs |-> max err:", err_rho)
    print("1.3 no X:", [(r["case"], r["counts"], r["correct"]) for r in no_x_rows])
    print("1.4 no H0:", [(r["case"], r["counts"]) for r in no_h0_rows])
    print("1.5 deutsch_decide: 4 + 100 random OK")

    return {
        "p1_1_counts": counts3,
        "p1_1_type": decided3,
        "p1_2_rho0": [[float(x.real) for x in row] for row in rho0.data],
        "p1_2_err_vs_minus": err_rho,
        "p1_3_no_x": no_x_rows,
        "p1_4_no_h0": no_h0_rows,
        "p1_5_passed": 104,
    }


# ==============================================================================
# ЗАДАНИЕ 2:
# ==============================================================================
def dj_function(num_qubits, rng):
    qc_dj = QuantumCircuit(num_qubits + 1)
    if rng.integers(0, 2):
        if rng.integers(0, 2):
            qc_dj.x(num_qubits)
        return qc_dj
    on_states = rng.choice(range(2**num_qubits), 2**num_qubits // 2, replace=False)
    for state in on_states:
        bit_string = format(int(state), f"0{num_qubits}b")
        for qubit, bit in enumerate(reversed(bit_string)):
            if bit == "0":
                qc_dj.x(qubit)
        qc_dj.mcx(list(range(num_qubits)), num_qubits)
        for qubit, bit in enumerate(reversed(bit_string)):
            if bit == "0":
                qc_dj.x(qubit)
    return qc_dj


def dj_from_truth_table(f_vals):
    """Строит оракул U_f|x>|y> = |x>|y ^ f(x)> по таблице истинности длины 2^n."""
    N = len(f_vals)
    n = int(round(math.log2(N)))
    assert 2**n == N
    qc = QuantumCircuit(n + 1, name="U_f_tt")
    for x, val in enumerate(f_vals):
        if val == 1:
            bits = format(x, f"0{n}b")
            zeros = [q for q, ch in enumerate(reversed(bits)) if ch == "0"]
            for q in zeros:
                qc.x(q)
            qc.mcx(list(range(n)), n)
            for q in zeros:
                qc.x(q)
    return qc


def build_dj_circuit(oracle, n, measure=True):
    qc = QuantumCircuit(n + 1, n if measure else 0)
    qc.x(n)
    qc.h(range(n + 1))
    qc.barrier()
    qc.compose(oracle, inplace=True)
    qc.barrier()
    qc.h(range(n))
    if measure:
        qc.measure(range(n), range(n))
    return qc


def inspect_oracle_truth_table(oracle, n):
    """Определяет истинный тип функции по самой схеме оракула (на всех 2^n входах |x>|0>)."""
    vals = []
    for x in range(2**n):
        qc = QuantumCircuit(n + 1)
        bits = format(x, f"0{n}b")
        for q, ch in enumerate(reversed(bits)):
            if ch == "1":
                qc.x(q)
        qc.compose(oracle, inplace=True)
        sv = Statevector.from_instruction(qc)
        probs = sv.probabilities_dict()
        state_str = max(probs.items(), key=lambda kv: kv[1])[0]  # MSB is q[n] (output qubit)
        vals.append(int(state_str[0]))
    s = sum(vals)
    if s == 0 or s == 2**n:
        return "постоянная", vals
    elif s == 2**(n - 1):
        return "сбалансированная", vals
    return "смешанная", vals


def run_task2():
    print("=== Задание 2 ( n = 4) ===")
    rng = np.random.default_rng(2026)

    n = 4
    rows_21 = []
    for idx in range(5):
        ora = dj_function(n, rng)
        true_type, _ = inspect_oracle_truth_table(ora, n)
        qc = build_dj_circuit(ora, n)
        cnt = sim.run(transpile(qc, sim), shots=1024, seed_simulator=100 + idx).result().get_counts()
        top_str = max(cnt.items(), key=lambda kv: kv[1])[0]
        alg_type = "постоянная" if ("0" * n in cnt and cnt["0" * n] == 1024) else "сбалансированная"
        assert alg_type == true_type
        rows_21.append({
            "idx": idx + 1, "bitstr": top_str, "alg_type": alg_type, "true_type": true_type, "ok": True
        })

    tt_stats = []
    for nn in (2, 3, 4):
        N = 2**nn
        passed = 0
        for kind in ("const", "bal"):
            for i in range(50):
                if kind == "const":
                    val = int(rng.integers(0, 2))
                    f_vals = [val] * N
                    expected = "постоянная"
                else:
                    f_vals = [0] * (N // 2) + [1] * (N // 2)
                    rng.shuffle(f_vals)
                    expected = "сбалансированная"
                ora = dj_from_truth_table(f_vals)
                qc = build_dj_circuit(ora, nn, measure=False)
                sv = Statevector.from_instruction(qc)
                probs = sv.probabilities_dict()
                # Суммируем вероятности всех состояний, где первые n кубитов = 0...0 (в Qiskit младшие n битов)
                p_zero = sum(p for k, p in probs.items() if k[-nn:] == "0" * nn)
                alg = "постоянная" if p_zero > 0.5 else "сбалансированная"
                assert alg == expected
                passed += 1
        tt_stats.append({"n": nn, "tested": passed, "ok": True})

    mixed_rows = []
    for ones in (1, 2, 3):
        f_vals = [1] * ones + [0] * (8 - ones)
        ora = dj_from_truth_table(f_vals)
        qc = build_dj_circuit(ora, 3, measure=True)
        cnt = sim.run(transpile(qc, sim), shots=20000, seed_simulator=500 + ones).result().get_counts()
        p_sim = cnt.get("000", 0) / 20000.0
        sum_signed = sum((-1) ** v for v in f_vals)
        p_theor = (sum_signed / 8.0) ** 2
        assert abs(p_sim - p_theor) < 0.015
        mixed_rows.append({
            "ones": ones, "sum_signed": sum_signed, "p_theor": p_theor, "p_sim": p_sim,
            "diff": abs(p_sim - p_theor)
        })

    scaling_rows = []
    basis = ['rz', 'sx', 'x', 'cx']
    for nn in range(2, 8):
        ora = dj_function(nn, rng)
        qc = build_dj_circuit(ora, nn, measure=True)
        tqc = transpile(qc, basis_gates=basis, optimization_level=1, seed_transpiler=42)
        cnt = sim.run(tqc, shots=256, seed_simulator=42).result().get_counts()
        is_const = (nn % 2 == 0)
        if is_const:
            ora_chk = QuantumCircuit(nn + 1)
            ora_chk.x(nn)
            exp_type = "постоянная"
        else:
            ora_chk = QuantumCircuit(nn + 1)
            ora_chk.cx(0, nn) 
            exp_type = "сбалансированная"
        qc_chk = build_dj_circuit(ora_chk, nn, measure=True)
        cnt_chk = sim.run(transpile(qc_chk, sim), shots=256, seed_simulator=42).result().get_counts()
        got_type = "постоянная" if cnt_chk.get("0" * nn, 0) == 256 else "сбалансированная"
        assert got_type == exp_type

        det_queries = 2 ** (nn - 1) + 1
        N = 2**nn
        q_min = None
        for q in range(1, N // 2 + 2):
            p_err = 2.0 * comb(N // 2, q) / comb(N, q) if q <= N // 2 else 0.0
            if p_err <= 0.01:
                q_min = q
                break
        scaling_rows.append({
            "n": nn,
            "qubits": nn + 1,
            "depth_transpiled": int(tqc.depth()),
            "det_queries": det_queries,
            "prob_queries_001": q_min,
            "quantum_queries": 1,
        })

    p_err_theor_3_3 = 2.0 * comb(4, 3) / comb(8, 3)
    mc_trials = 100000
    bal_arr = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    mc_errs = 0
    for _ in range(mc_trials):
        sample = rng.choice(bal_arr, size=3, replace=False)
        if sample[0] == sample[1] == sample[2]:
            mc_errs += 1
    p_err_mc_3_3 = mc_errs / mc_trials
    assert abs(p_err_mc_3_3 - p_err_theor_3_3) < 0.005

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ns = [r["n"] for r in scaling_rows]
    ax.plot(ns, [r["det_queries"] for r in scaling_rows], "o-", linewidth=2, color="#c53030", label="Классический детерминированный (2ⁿ⁻¹ + 1)")
    ax.plot(ns, [r["prob_queries_001"] for r in scaling_rows], "s--", linewidth=2, color="#d69e2e", label="Классический вероятностный (P_err ≤ 0.01)")
    ax.plot(ns, [r["quantum_queries"] for r in scaling_rows], "^-", linewidth=2, color="#1a365d", label="Квантовый Дойча–Йожи (1 запрос)")
    ax.set_yscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xlabel("Число входных кубитов n")
    ax.set_ylabel("Число обращений к оракулу (лог. шкала)")
    ax.set_title("Сравнение числа запросов к оракулу для алгоритма Дойча–Йожи")
    ax.legend()
    fig.savefig(os.path.join(PLOTS_DIR, "lab7_task2_queries.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("2.1 5 random n=4 oracles OK:", [(r["bitstr"], r["alg_type"]) for r in rows_21])
    print("2.2 truth table tests OK:", tt_stats)
    print("2.3 mixed n=3:", [(r["ones"], round(r["p_theor"], 4), round(r["p_sim"], 4)) for r in mixed_rows])
    print(f"2.4 MC (n=3, q=3): theor={p_err_theor_3_3:.5f}, mc={p_err_mc_3_3:.5f}")
    print("2.4 scaling:", [(r["n"], r["qubits"], r["depth_transpiled"], r["det_queries"], r["prob_queries_001"]) for r in scaling_rows])

    return {
        "rows_21": rows_21,
        "tt_stats": tt_stats,
        "mixed_rows": mixed_rows,
        "mc_n3_q3": {"theor": p_err_theor_3_3, "mc": p_err_mc_3_3, "trials": mc_trials},
        "scaling": scaling_rows,
    }


# ==============================================================================
# ЗАДАНИЯ 3, 4, 6: 
# ==============================================================================
def mod_mult_gate(b, N):
    """Унитарный оператор умножения |x> -> |b*x mod N> для x < N и |x> для x >= N."""
    assert gcd(b, N) == 1
    n = ceil(log2(N))
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(N):
        U[(b * x) % N, x] = 1.0
    for x in range(N, dim):
        U[x, x] = 1.0
    for x in range(N):
        vec = np.zeros(dim, dtype=complex)
        vec[x] = 1.0
        out = U @ vec
        expected_idx = (b * x) % N
        assert abs(out[expected_idx] - 1.0) < 1e-12 and abs(np.sum(np.abs(out)) - 1.0) < 1e-12
    g = UnitaryGate(U, label=f"M_{b}")
    return g


def build_shor_order_circuit(N, a, m=None):
    n = ceil(log2(N))
    if m is None:
        m = 2 * n
    qr_c = QuantumRegister(m, "c")
    qr_t = QuantumRegister(n, "t")
    cr = ClassicalRegister(m, "out")
    qc = QuantumCircuit(qr_c, qr_t, cr)

    qc.x(qr_t[0])
    for k in range(m):
        qc.h(qr_c[k])
        b = pow(a, 2**k, N)
        if b != 1:
            g = mod_mult_gate(b, N).control(1)
            qc.append(g, [qr_c[k]] + list(qr_t))

    qc.append(QFTGate(m).inverse(), qr_c)
    qc.measure(qr_c, cr)
    return qc


def analyze_shor_counts(counts, N, a, m):
    total = sum(counts.values())
    accepted = 0
    r_hist = {}
    for bitstr, cnt in counts.items():
        y = int(bitstr, 2)
        frac = Fraction(y, 2**m).limit_denominator(N)
        r = frac.denominator
        if r > 1 and pow(a, r, N) == 1:
            accepted += cnt
            r_hist[r] = r_hist.get(r, 0) + cnt
    return accepted / total, accepted, total, r_hist


def euler_phi(r):
    return sum(1 for k in range(1, r + 1) if gcd(k, r) == 1)


def classical_order(a, N):
    r = 1
    val = a % N
    while val != 1:
        val = (val * a) % N
        r += 1
    return r


def run_task3_4_6():
    print("=== Задания 3, 4, 6 (Алгоритм Шора,  N = 21, a = 2) ===")
    N = 21
    a = 2
    n = ceil(log2(N))  # 5
    assert gcd(a, N) == 1
    r_true = classical_order(a, N)
    phi_over_r = euler_phi(r_true) / r_true

    m_full = 2 * n
    qc_full = build_shor_order_circuit(N, a, m=m_full)
    save_circuit_img(qc_full, "lab7_task3_shor_circuit.png")

    tqc_full = transpile(qc_full, sim)
    counts_2000 = sim.run(tqc_full, shots=2000, seed_simulator=42).result().get_counts()
    acc_rate, acc_cnt, tot_cnt, r_hist = analyze_shor_counts(counts_2000, N, a, m_full)

    thetas = []
    probs_plot = []
    for bitstr, cnt in sorted(counts_2000.items(), key=lambda kv: int(kv[0], 2)):
        thetas.append(int(bitstr, 2) / (2**m_full))
        probs_plot.append(cnt / tot_cnt)

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.bar(thetas, probs_plot, width=0.008, color="#1a365d")
    for k_peak in range(r_true):
        ax.axvline(k_peak / r_true, color="#c53030", linestyle=":", alpha=0.65, linewidth=1.2)
    ax.set_xlabel("Оценка фазы θ = y / 2¹⁰")
    ax.set_ylabel("Относительная частота")
    ax.set_title("Распределение фаз алгоритма Шора ( N = 21, a = 2, m = 10, shots = 2000)")
    fig.savefig(os.path.join(PLOTS_DIR, "lab7_task3_phases.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    x = pow(a, r_true // 2, N)
    d1 = gcd(x - 1, N)
    d2 = gcd(x + 1, N)
    assert d1 * d2 == N and 1 < d1 < N and 1 < d2 < N

    m_rows = []
    for m_val in (n + 1, 2 * n - 1, 2 * n):
        qc_m = build_shor_order_circuit(N, a, m=m_val)
        cnt_m = sim.run(transpile(qc_m, sim), shots=2000, seed_simulator=42).result().get_counts()
        rate_m, _, _, r_hist_m = analyze_shor_counts(cnt_m, N, a, m_val)
        se = math.sqrt(phi_over_r * (1 - phi_over_r) / 2000)
        within_2se = abs(rate_m - phi_over_r) <= 2 * se
        m_rows.append({
            "m": m_val, "rate": rate_m, "phi_over_r": phi_over_r,
            "diff": rate_m - phi_over_r, "se": se, "within_2se": within_2se
        })

    runs_t4 = []
    for s_idx in range(5):
        cnt_s = sim.run(tqc_full, shots=1024, seed_simulator=1000 + s_idx).result().get_counts()
        rate_s, acc_s, _, _ = analyze_shor_counts(cnt_s, N, a, m_full)
        runs_t4.append({"run": s_idx + 1, "seed": 1000 + s_idx, "accepted": acc_s, "rate": rate_s})
    mean_p = float(np.mean([r["rate"] for r in runs_t4]))
    std_p = float(np.std([r["rate"] for r in runs_t4], ddof=1))
    T_99 = ceil(math.log(0.01) / math.log(1.0 - phi_over_r))

    rng_exp = np.random.default_rng(42)
    keys_list = list(counts_2000.keys())
    probs_list = np.array([counts_2000[k] for k in keys_list]) / tot_cnt
    first_success_trials = []
    for _ in range(1000):
        t = 0
        while True:
            t += 1
            bstr = rng_exp.choice(keys_list, p=probs_list)
            y = int(bstr, 2)
            r_cand = Fraction(y, 2**m_full).limit_denominator(N).denominator
            if r_cand > 1 and pow(a, r_cand, N) == 1:
                first_success_trials.append(t)
                break
    avg_first_success = float(np.mean(first_success_trials))
    p99_first_success = int(np.percentile(first_success_trials, 99))

    def shor_factor(N_val, bases):
        n_val = ceil(log2(N_val))
        m_val = 2 * n_val
        attempts = 0
        for base in bases:
            attempts += 1
            g0 = gcd(base, N_val)
            if 1 < g0 < N_val:
                return (g0, N_val // g0), base, attempts
            qc_s = build_shor_order_circuit(N_val, base, m=m_val)
            cnt_s = sim.run(transpile(qc_s, sim), shots=256, seed_simulator=42 + attempts).result().get_counts()
            for bstr, _ in sorted(cnt_s.items(), key=lambda kv: -kv[1]):
                y = int(bstr, 2)
                if y == 0:
                    continue
                r_cand = Fraction(y, 2**m_val).limit_denominator(N_val).denominator
                if r_cand > 1 and r_cand % 2 == 0 and pow(base, r_cand, N_val) == 1:
                    xx = pow(base, r_cand // 2, N_val)
                    if xx == N_val - 1:
                        continue
                    f1 = gcd(xx - 1, N_val)
                    f2 = gcd(xx + 1, N_val)
                    for f in (f1, f2):
                        if 1 < f < N_val:
                            return (min(f, N_val // f), max(f, N_val // f)), base, attempts
        return None, None, attempts

    factors, used_base, attempts = shor_factor(21, [20, 2, 5])
    p_f, q_f = factors
    assert p_f * q_f == 21 and 1 < p_f < 21 and 1 < q_f < 21
    sympy_factors = sorted(sympy.factorint(21).keys())
    assert sorted([p_f, q_f]) == sympy_factors

    print(f"3.3 N=21, a=2, r={r_true}, phi(r)/r={phi_over_r:.4f}, acc_rate={acc_rate:.4f}")
    print(f"3.4 x={x}, d1={d1}, d2={d2}")
    print("3.5 m comparison:", [(r["m"], round(r["rate"], 4), r["within_2se"]) for r in m_rows])
    print(f"4.1 5 runs mean={mean_p:.4f}, std={std_p:.4f}, T_99={T_99}, avg_t={avg_first_success:.2f}, p99_t={p99_first_success}")
    print(f"6 shor_factor(21, [20, 2, 5]) -> {factors}, base={used_base}, attempts={attempts}, sympy={sympy_factors}")

    return {
        "N": N, "a": a, "n": n, "m": m_full, "r_true": r_true,
        "phi_over_r": phi_over_r,
        "acc_rate_2000": acc_rate, "acc_cnt_2000": acc_cnt,
        "x": x, "d1": d1, "d2": d2,
        "m_rows": m_rows,
        "task4_runs": runs_t4,
        "task4_mean": mean_p, "task4_std": std_p,
        "task4_T99": T_99, "task4_avg_first": avg_first_success, "task4_p99_first": p99_first_success,
        "task6": {"bases_tested": [20, 2, 5], "factors": [p_f, q_f], "used_base": used_base, "attempts": attempts},
    }


def main():
    res = {
        "task1": run_task1(),
        "task2": run_task2(),
        "shor": run_task3_4_6(),
    }
    out_json = os.path.join(BASE_DIR, "results_lab7.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nALL TASKS COMPLETED! Saved to {out_json}")


if __name__ == "__main__":
    main()
