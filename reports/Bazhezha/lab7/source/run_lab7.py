#!/usr/bin/env python3
"""Лабораторная работа №7. Вариант 1. Все задания, вывод в консоль."""
from __future__ import annotations

import math
import os
from fractions import Fraction
from math import ceil, comb, gcd, log

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Statevector, partial_trace
from qiskit_aer import AerSimulator
import sympy

os.makedirs(os.path.join(os.path.dirname(__file__) or ".", "figures"), exist_ok=True)
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)

sim = AerSimulator()
BASIS = ["rz", "sx", "x", "cx"]
RNG = np.random.default_rng(1)

VAR, N_SHOR, A_SHOR, N_DJ = 1, 15, 7, 2


def sep(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def majority(counts):
    return max(counts, key=counts.get)


# ===================== Задание 1. Дойч =====================
def twobit_function(case: int) -> QuantumCircuit:
    if case not in (1, 2, 3, 4):
        raise ValueError("case in 1..4")
    f = QuantumCircuit(2)
    if case in (2, 3):
        f.cx(0, 1)
    if case in (3, 4):
        f.x(1)
    return f


def f_classical_2bit(case, x):
    table = {1: (0, 0), 2: (0, 1), 3: (1, 0), 4: (1, 1)}
    return table[case][x]


def deutsch_type_classical(case):
    return "постоянная" if f_classical_2bit(case, 0) == f_classical_2bit(case, 1) else "сбалансированная"


def deutsch_circuit(oracle, with_x=True, with_h0=True, measure=True):
    qc = QuantumCircuit(2, 1) if measure else QuantumCircuit(2)
    if with_x:
        qc.x(1)
    qc.h(1)
    if with_h0:
        qc.h(0)
    qc.barrier()
    qc.compose(oracle, inplace=True)
    qc.barrier()
    if measure:
        qc.h(0)
        qc.measure(0, 0)
    return qc


def deutsch_decide(oracle) -> str:
    g = oracle.to_gate()
    g.name = "Uf"
    qc = QuantumCircuit(2, 1)
    qc.x(1)
    qc.h([0, 1])
    qc.append(g, [0, 1])
    qc.h(0)
    qc.measure(0, 0)
    assert sum(inst.operation.name == "Uf" for inst in qc.data) == 1
    tqc = transpile(qc, sim, optimization_level=0)
    bit = majority(sim.run(tqc, shots=1024, seed_simulator=7).result().get_counts())
    return "сбалансированная" if bit[-1] == "1" else "постоянная"


def plus_dm():
    return np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)


def minus_dm():
    return np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)


def task1():
    sep("ЗАДАНИЕ 1. Алгоритм Дойча")
    case = VAR
    oracle = twobit_function(case)
    qc = deutsch_circuit(oracle)
    counts = sim.run(qc, shots=1024, seed_simulator=42).result().get_counts()
    bit = majority(counts)
    got = "сбалансированная" if bit[-1] == "1" else "постоянная"
    exp = deutsch_type_classical(case)
    assert got == exp
    print(f"1.1 f{case}: counts={counts}, ответ={got}, классика={exp}  OK")
    print("    «1» на кубите 0 <=> |-> после оракула <=> f(0)≠f(1) (сбалансированная),")
    print("    потому что H|+⟩=|0⟩ (постоянная), H|-⟩=|1⟩ (сбалансированная).")
    qc.draw("mpl", filename=os.path.join(FIG, "task1_deutsch_f1.png"))
    plt.close()

    print("\n1.2 Редуцированное состояние кубита 0 сразу после оракула (без H и измерения):")
    print("case | тип           | ⟨qubit0|  близко к |+⟩ / |−⟩")
    for c in range(1, 5):
        q = deutsch_circuit(twobit_function(c), measure=False)
        rho = np.array(partial_trace(Statevector(q), [1]).data)
        is_plus = np.allclose(rho, plus_dm(), atol=1e-8)
        is_minus = np.allclose(rho, minus_dm(), atol=1e-8)
        kind = deutsch_type_classical(c)
        label = "|+⟩" if is_plus else ("|-⟩" if is_minus else "?")
        assert (kind == "постоянная" and is_plus) or (kind == "сбалансированная" and is_minus)
        print(f"  {c}   | {kind:14s} | {label}")
    print("    Оракул не меняет базисные |0⟩,|1⟩ кубита 0 (он управляющий),")
    print("    но фазовый откат пишет (−1)^{f(x)} в амплитуды: |+⟩→|-⟩ при f(0)≠f(1).")

    print("\n1.3 Без вентиля X на целевом кубите:")
    print("функция | результат | верный | OK?")
    for c in range(1, 5):
        q = deutsch_circuit(twobit_function(c), with_x=False)
        bit = majority(sim.run(q, shots=1024, seed_simulator=10 + c).result().get_counts())
        got = "сбалансированная" if bit[-1] == "1" else "постоянная"
        exp = deutsch_type_classical(c)
        print(f"  f{c}     | {got:14s} | {exp:14s} | {'да' if got == exp else 'НЕТ'}")
    print("    Без X целевой в |+⟩, а X|+⟩=|+⟩: оракул ничего не делает, всегда «постоянная».")
    print("    Сбалансированные f2, f3 дают неверный ответ.")

    print("\n1.4 Без первого H на управляющем кубите:")
    print("функция | результат | верный | OK?")
    for c in range(1, 5):
        q = deutsch_circuit(twobit_function(c), with_h0=False)
        cnt = sim.run(q, shots=1024, seed_simulator=20 + c).result().get_counts()
        bit = majority(cnt)
        got = "сбалансированная" if bit[-1] == "1" else "постоянная"
        exp = deutsch_type_classical(c)
        p0 = cnt.get("0", 0) / 1024
        print(f"  f{c}     | {got:14s} (P0={p0:.2f}) | {exp:14s} | {'да' if got == exp else 'НЕТ'}")
    print("    Без H кубит 0 в |0⟩, оракул даёт лишь глобальную фазу (−1)^{f(0)},")
    print("    затем H|0⟩=|+⟩ → измерение 50/50, тип не определяется.")

    print("\n1.5 deutsch_decide как чёрный ящик:")
    for c in range(1, 5):
        d = deutsch_decide(twobit_function(c))
        assert d == deutsch_type_classical(c)
        print(f"  f{c}: {d} OK")
    n_ok = 0
    for i in range(100):
        f0, f1 = int(RNG.integers(0, 2)), int(RNG.integers(0, 2))
        oc = QuantumCircuit(2)
        if f0:
            oc.x(0); oc.cx(0, 1); oc.x(0)
        if f1:
            oc.cx(0, 1)
        exp = "постоянная" if f0 == f1 else "сбалансированная"
        assert deutsch_decide(oc) == exp
        n_ok += 1
    print(f"  100 случайных функций: {n_ok}/100 OK, оракул вызывается ровно 1 раз.")


# ===================== Задание 2. Дойч–Йожа =====================
def dj_function(n, rng=None):
    rng = RNG if rng is None else rng
    qc = QuantumCircuit(n + 1)
    if rng.integers(0, 2):
        if rng.integers(0, 2):
            qc.x(n)
        return qc
    on_states = rng.choice(2 ** n, 2 ** n // 2, replace=False)
    for state in on_states:
        bits = f"{state:0{n}b}"
        for i, bit in enumerate(reversed(bits)):
            if bit == "0":
                qc.x(i)
        qc.mcx(list(range(n)), n)
        for i, bit in enumerate(reversed(bits)):
            if bit == "0":
                qc.x(i)
    return qc


def dj_from_truth_table(f_vals):
    n = int(round(math.log2(len(f_vals))))
    qc = QuantumCircuit(n + 1)
    for x, fx in enumerate(f_vals):
        if not fx:
            continue
        bits = f"{x:0{n}b}"
        for i, bit in enumerate(reversed(bits)):
            if bit == "0":
                qc.x(i)
        qc.mcx(list(range(n)), n)
        for i, bit in enumerate(reversed(bits)):
            if bit == "0":
                qc.x(i)
    return qc


def oracle_true_type(oracle, n):
    vals = []
    for x in range(2 ** n):
        qc = QuantumCircuit(n + 1, 1)
        for i in range(n):
            if (x >> i) & 1:
                qc.x(i)
        qc.compose(oracle, inplace=True)
        qc.measure(n, 0)
        vals.append(int(next(iter(sim.run(qc, shots=1).result().get_counts()))))
    s = sum(vals)
    if s in (0, 2 ** n):
        return "постоянная", vals
    if s == 2 ** (n - 1):
        return "сбалансированная", vals
    return "прочая", vals


def dj_run(oracle, n, shots=1024, seed=0):
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    qc.compose(oracle, inplace=True)
    qc.h(range(n))
    qc.measure(range(n), range(n))
    counts = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    bits = majority(counts)
    kind = "постоянная" if bits == "0" * n else "сбалансированная"
    return bits, kind, qc, counts


def p_allzero(f_vals):
    n = int(round(math.log2(len(f_vals))))
    s = sum((-1) ** fx for fx in f_vals)
    return (s / 2 ** n) ** 2


def p_err_balanced(n, q):
    N, h = 2 ** n, 2 ** (n - 1)
    if q > h:
        return 0.0
    return 2 * comb(h, q) / comb(N, q)


def task2():
    sep(f"ЗАДАНИЕ 2. Алгоритм Дойча–Йожи  n = {N_DJ}")
    n = N_DJ
    print("2.1 Случайные оракулы dj_function(n), shots=1024:")
    print("  # | битовая строка | алгоритм        | истинный тип    | OK")
    local = np.random.default_rng(11)
    for i in range(5):
        oracle = dj_function(n, rng=local)
        true, _ = oracle_true_type(oracle, n)
        bits, got, qc, _ = dj_run(oracle, n, seed=100 + i)
        assert got == true
        print(f"  {i + 1} | {bits:>14s} | {got:16s} | {true:16s} | OK")
        if i == 0:
            qc.draw("mpl", filename=os.path.join(FIG, "task2_dj_n2.png"))
            plt.close()

    print("\n2.2 dj_from_truth_table, n=2,3,4; 50 постоянных + 50 сбалансированных:")
    for n_t in (2, 3, 4):
        N = 2 ** n_t
        ok = 0
        for t in range(50):
            const = [int(RNG.integers(0, 2))] * N
            bits, got, _, _ = dj_run(dj_from_truth_table(const), n_t, shots=256, seed=200 + n_t * 50 + t)
            assert got == "постоянная"
            ones = RNG.choice(N, N // 2, replace=False)
            bal = [0] * N
            for j in ones:
                bal[j] = 1
            bits, got, _, _ = dj_run(dj_from_truth_table(bal), n_t, shots=256, seed=400 + n_t * 50 + t)
            assert got == "сбалансированная"
            ok += 2
        print(f"  n={n_t}: {ok}/100 OK")

    print("\n2.3 n=3, функции ни постоянные, ни сбалансированные (w=1,2,3 единиц):")
    print("  w | формула P(|000⟩) | симуляция (20000) | |Δ|")
    n3 = 3
    for w in (1, 2, 3):
        f_vals = [1] * w + [0] * (8 - w)
        Pth = p_allzero(f_vals)
        _, _, _, counts = dj_run(dj_from_truth_table(f_vals), n3, shots=20000, seed=50 + w)
        Psim = counts.get("000", 0) / 20000
        print(f"  {w} | {Pth:.4f}            | {Psim:.4f}            | {abs(Pth - Psim):.4f}")
        assert abs(Pth - Psim) < 0.02
    print("  P(|0…0⟩) = |∑_x (−1)^{f(x)} / 2^n|² = ((2^n − 2w)/2^n)².")
    print("  При нарушении обещания «все нули» возможны и для непостоянных f (w≠0, w≠2^{n-1}).")

    print("\n2.4 n=2..7: кубиты, глубина, корректность, классические запросы:")
    print("  n | кубиты | depth | DJ OK | детерм. q | min q (Perr≤0.01)")
    ns, q_det, q_prob, q_quant = [], [], [], []
    for n_t in range(2, 8):
        oracle = dj_function(n_t, rng=np.random.default_rng(n_t + 3))
        true, _ = oracle_true_type(oracle, n_t)
        bits, got, qc, _ = dj_run(oracle, n_t, shots=256, seed=70 + n_t)
        assert got == true
        tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=1)
        det = 2 ** (n_t - 1) + 1
        qmin = next(q for q in range(1, 2 ** (n_t - 1) + 2) if p_err_balanced(n_t, q) <= 0.01)
        print(f"  {n_t} |   {qc.num_qubits:2d}   | {tqc.depth():5d} |  {got[:4]:4s} |    {det:4d}    | {qmin}")
        ns.append(n_t); q_det.append(det); q_prob.append(qmin); q_quant.append(1)

    # Монте-Карло P_err для n=3, q=3
    n_mc, q_mc, trials = 3, 3, 20000
    formula = p_err_balanced(n_mc, q_mc)
    err = 0
    Nmc, half = 2 ** n_mc, 2 ** (n_mc - 1)
    for _ in range(trials):
        ones = set(RNG.choice(Nmc, half, replace=False))
        xs = RNG.choice(Nmc, q_mc, replace=False)
        fs = [1 if int(x) in ones else 0 for x in xs]
        if len(set(fs)) == 1:
            err += 1
    pmc = err / trials
    print(f"\n  Монте-Карло n=3,q=3: P_err формула={formula:.4f}, MC={pmc:.4f} (trials={trials})")
    assert abs(pmc - formula) < 0.02

    plt.figure(figsize=(6.4, 4))
    plt.plot(ns, q_det, "s--", label="Классический детерминированный ($2^{n-1}+1$)")
    plt.plot(ns, q_prob, "o-", label=r"Классический вероятностный ($P_{err}\leq 0.01$)")
    plt.plot(ns, q_quant, "^", label="Квантовый (Дойч–Йожа)")
    plt.xticks(ns); plt.xlabel("n"); plt.ylabel("Число запросов")
    plt.title("Число запросов vs n")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "task2_queries.png"), dpi=150); plt.close()
    print("  Вероятностный почти не уступает квантовому: достаточно нескольких проб,")
    print("  чтобы поймать оба значения сбалансированной f. Детерминированный требует")
    print("  2^{n-1}+1 для 100% гарантии — экспоненциальный разрыв только для уверенности 1.")


# ===================== Задания 3–4, 6. =====================
def phi(n):
    return sum(1 for k in range(1, n + 1) if gcd(k, n) == 1)


def order_classical(a, N):
    x, r = 1, 0
    for _ in range(N + 1):
        x = x * a % N
        r += 1
        if x == 1:
            return r
    return None


def mod_mult_gate(b, N):
    nq = ceil(log(N, 2))
    U = np.eye(2 ** nq, dtype=complex)
    for x in range(N):
        U[:, x] = 0
        U[(b * x) % N, x] = 1
    G = UnitaryGate(U)
    G.name = f"M_{b}"
    return G


def check_Mb_all(b, N):
    nq = ceil(log(N, 2))
    op = np.array(mod_mult_gate(b, N).to_matrix())
    for x in range(N):
        vec = np.zeros(2 ** nq); vec[x] = 1
        y = int(np.argmax(np.abs(op @ vec)))
        assert y == (b * x) % N


def build_order_circuit(a, N, m):
    n = ceil(log(N, 2))
    qc = QuantumCircuit(m + n, m)
    qc.x(m)
    for k in range(m):
        qc.h(k)
        b = pow(a, 1 << k, N)
        if b != 1:
            qc.append(mod_mult_gate(b, N).control(), [k] + list(range(m, m + n)))
    qc.append(QFTGate(m).inverse(), range(m))
    qc.measure(range(m), range(m))
    return qc


def run_order_finding(a, N, m, shots=2000, seed=1):
    qc = build_order_circuit(a, N, m)
    tqc = transpile(qc, sim, optimization_level=0)
    return tqc, sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()


def candidate_r(y, m, a, N):
    frac = Fraction(y, 1 << m).limit_denominator(N)
    r = frac.denominator
    if r > 1 and pow(a, r, N) == 1:
        return r, frac
    return None, frac


def success_stats(counts, m, a, N):
    total = sum(counts.values())
    ok = 0
    r_found = None
    rows = []
    for bits, c in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
        y = int(bits, 2)
        r, frac = candidate_r(y, m, a, N)
        if r:
            ok += c
            r_found = r
        rows.append((bits, y, y / (1 << m), str(frac), r if r else "—", c))
    ok = 0
    for bits, c in counts.items():
        y = int(bits, 2)
        r, _ = candidate_r(y, m, a, N)
        if r:
            ok += c
            r_found = r
    return ok / total, r_found, rows


def factors_from_r(a, r, N):
    if r % 2:
        return None, "r нечётный"
    x = pow(a, r // 2, N)
    if x == N - 1:
        return None, "a^{r/2} ≡ -1 (mod N)"
    d1, d2 = gcd(x - 1, N), gcd(x + 1, N)
    if 1 < d1 < N:
        return (d1, N // d1), None
    if 1 < d2 < N:
        return (d2, N // d2), None
    return None, "тривиальные gcd"


def task3():
    sep(f"ЗАДАНИЕ 3. Алгоритм Шора  N={N_SHOR}, a={A_SHOR}")
    N, a = N_SHOR, A_SHOR
    g = gcd(a, N)
    print(f"3.1 gcd({a},{N}) = {g}", "OK" if g == 1 else "FAIL")
    assert g == 1
    factors = sympy.factorint(N)
    r = order_classical(a, N)
    print(f"    N = {N} = " + " · ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in factors.items()))
    print(f"    порядок r числа {a} по модулю {N}: r = {r}  (перебор)")
    print("    N должно быть составным: иначе нетривиальных множителей нет,")
    print("    и шаг gcd(a^{r/2}±1, N) всегда даёт 1 или N.")

    n = ceil(log(N, 2))
    m = 2 * n
    print(f"\n3.2 Схема: n={n}, m=2n={m}, всего кубитов {m + n}")
    for k in range(m):
        b = pow(a, 1 << k, N)
        if b != 1:
            check_Mb_all(b, N)
            print(f"    M_{b} : |x⟩ → |{b}x mod {N}⟩ для всех x < {N}  OK")
        else:
            print(f"    k={k}: b=1, вентиль не нужен")

    tqc, counts = run_order_finding(a, N, m, shots=2000, seed=7)
    p_ok, r_q, rows = success_stats(counts, m, a, N)
    p_th = phi(r) / r
    print(f"\n3.3 shots=2000, уникальных исходов={len(counts)}")
    print("    bits       y    θ=y/2^m    дробь     r   count")
    for bits, y, th, fr, rr, c in rows[:8]:
        print(f"    {bits} {y:4d}  {th:8.4f}  {fr:8s}  {str(rr):3s} {c}")
    print(f"    доля засчитанных = {p_ok:.3f},  φ(r)/r = φ({r})/{r} = {p_th:.3f}")
    print("    φ(r)/r: k равномерно в {0..r-1}, знаменатель = r ⇔ gcd(k,r)=1.")
    assert r_q == r
    ys = sorted(((int(b, 2), c) for b, c in counts.items()))
    plt.figure(figsize=(6.2, 3.6))
    plt.bar([y for y, _ in ys], [c for _, c in ys], color="#4C72B0")
    plt.xlabel("y (измерение управляющего регистра)")
    plt.ylabel("Число shots")
    plt.title(f"Шор: распределение y при N={N}, a={a}, m={m}")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "task3_shor_hist.png"), dpi=150)
    plt.close()

    x = pow(a, r // 2, N)
    fac, reason = factors_from_r(a, r, N)
    print(f"\n3.4 x = a^{{r/2}} mod N = {x}, gcd(x-1,N)={gcd(x-1,N)}, gcd(x+1,N)={gcd(x+1,N)}")
    if fac:
        print(f"    Разложение удалось: {N} = {fac[0]} × {fac[1]}  (для a={a} условия выполнены)")
    else:
        print(f"    Разложение не удалось: {reason}")
        a2 = None
        for cand in range(2, N):
            if gcd(cand, N) != 1:
                continue
            rc = order_classical(cand, N)
            f2, _ = factors_from_r(cand, rc, N)
            if f2:
                a2 = cand
                break
        print(f"    Другое основание a'={a2}")

    print("\n3.5 Сравнение m = n+1, 2n-1, 2n:")
    print("    m | доля OK | φ(r)/r | |Δ|     | σ≈1/√shots")
    sigma = math.sqrt(p_th * (1 - p_th) / 2000)
    best_m = None
    for mm in (n + 1, 2 * n - 1, 2 * n):
        _, cnt = run_order_finding(a, N, mm, shots=2000, seed=30 + mm)
        p, _, _ = success_stats(cnt, mm, a, N)
        dlt = abs(p - p_th)
        mark = "  совпадает (±3σ)" if dlt <= 3 * math.sqrt(p_th * (1 - p_th) / 2000) else ""
        print(f"    {mm:2d} | {p:.4f}  | {p_th:.4f} | {dlt:.4f}{mark}")
        if best_m is None and dlt <= 3 * sigma:
            best_m = mm
    print(f"    Минимальное m в наборе с совпадением: {best_m}")
    print("    При малом m (2^m ≲ r²) y/2^m далеко от k/r, limit_denominator даёт чужой знаменатель.")
    print("    Здесь r=4, r²=16, уже 2^{n+1}=32 > 16, поэтому все три m точны.")
    return r, fac, p_ok, p_th


def task4(r, p_th):
    sep("ЗАДАНИЕ 4. Статистика повторов схемы Шора")
    N, a, n = N_SHOR, A_SHOR, ceil(log(N_SHOR, 2))
    m = 2 * n
    ps = []
    for i, seed in enumerate([101, 202, 303, 404, 505]):
        _, counts = run_order_finding(a, N, m, shots=1024, seed=seed)
        p, _, _ = success_stats(counts, m, a, N)
        ps.append(p)
        print(f"  запуск {i + 1} (seed={seed}): p̂ = {p:.4f}")
    mean, std = float(np.mean(ps)), float(np.std(ps, ddof=1))
    print(f"  среднее p̂ = {mean:.4f},  σ = {std:.4f},  φ(r)/r = {p_th:.4f}")

    p = p_th
    T = math.ceil(math.log(0.01) / math.log(1 - p))
    print(f"\n4.2 p={p:.3f}: нужно T ≥ {T} повторов, чтобы P(хотя бы 1 успех) ≥ 0.99")
    print(f"    В эксперименте 5 запусков по 1024 shots — успех в каждом (p̂≈0.5).")
    print("    Повторять измерения дешевле, чем увеличивать m: глубина и шум растут")
    print("    линейно с m, а вероятность промаха падает экспоненциально с T.")
    return mean, std, T


def shor_factor(N, bases):
    """Порядок r — только из квантовой схемы (таблица А) / без factorint внутри."""
    n = ceil(log(N, 2))
    m = 2 * n
    attempts = 0
    for a in bases:
        attempts += 1
        if gcd(a, N) != 1:
            d = gcd(a, N)
            if 1 < d < N:
                return (d, N // d), a, attempts
            continue
        _, counts = run_order_finding(a, N, m, shots=1024, seed=9 + attempts)
        rs = set()
        for bits in counts:
            r, _ = candidate_r(int(bits, 2), m, a, N)
            if r:
                rs.add(r)
        for r in sorted(rs, reverse=True):
            fac, _ = factors_from_r(a, r, N)
            if fac:
                p, q = fac
                assert p * q == N and 1 < p < N and 1 < q < N
                return (min(p, q), max(p, q)), a, attempts
    raise RuntimeError("множители не найдены")


def task6(fac):
    sep("ЗАДАНИЕ 6. Функция shor_factor")
    N = N_SHOR
    (p, q), a_used, n_try = shor_factor(N, [A_SHOR, 2, 4, 8, 11, 13, 14])
    fi = sympy.factorint(N)
    primes = []
    for pr, e in fi.items():
        primes += [pr] * e
    assert sorted([p, q]) == sorted(primes[:2]) if len(primes) == 2 else p * q == N
    print(f"  shor_factor({N}, bases=[7,2,...]) → (p,q)=({p},{q}), a={a_used}, попыток={n_try}")
    print(f"  assert p·q=N: {p}·{q}={p * q}  |  sympy.factorint={fi}  OK")
    print("  Внутри shor_factor factorint не вызывается, только порядок r из схемы.")

    print("\n  Вопросы:")
    print("  1. Простое N=1009: порядок r | (N−1) найти можно, но gcd(a^{r/2}±1, N)")
    print("     равен 1 или N — нетривиального множителя нет (их не существует).")
    print("  2. Нечётный r: тождество a^r−1=(a^{r/2}−1)(a^{r/2}+1) требует целого r/2.")
    print("  3. N длиной 2048 бит: 3⌈log2 N⌉ = 3·2048 = 6144 кубита (без арифм. ancilla).")


def main():
    print("Лабораторная работа №7. Алгоритмы Дойча, Дойча–Йожи. Алгоритм Шора")
    print(f"Вариант {VAR}:  Дойч f1 (постоянная 0)  |  DJ n={N_DJ}  |  Шор N={N_SHOR}, a={A_SHOR}")
    print("Задание 5 пропускается: оно для вариантов 16–30 (таблица Б).")
    task1()
    task2()
    r, fac, p_ok, p_th = task3()
    task4(r, p_th)
    task6(fac)

if __name__ == "__main__":
    main()
