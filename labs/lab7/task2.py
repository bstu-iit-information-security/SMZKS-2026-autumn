from math import comb
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

def dj_from_truth_table(f_vals: list) -> QuantumCircuit:
    total = len(f_vals)
    n = int(np.log2(total))
    qc = QuantumCircuit(n + 1, name="Oracle_DJ")
    for x_int, val in enumerate(f_vals):
        if val == 1:
            for bit_idx in range(n):
                if not ((x_int >> bit_idx) & 1):
                    qc.x(bit_idx)
            if n == 1:
                qc.cx(0, 1)
            elif n == 2:
                qc.ccx(0, 1, 2)
            else:
                qc.mcx(list(range(n)), n)
            for bit_idx in range(n):
                if not ((x_int >> bit_idx) & 1):
                    qc.x(bit_idx)
    return qc

def dj_function(n: int) -> tuple:
    is_constant = np.random.choice([True, False])
    if is_constant:
        val = np.random.choice([0, 1])
        f_vals = [val] * (2 ** n)
        func_type = "постоянная"
    else:
        half = (2 ** n) // 2
        f_vals = [0] * half + [1] * half
        np.random.shuffle(f_vals)
        func_type = "сбалансированная"
    return dj_from_truth_table(f_vals), func_type, f_vals

sim = AerSimulator()

print("=" * 80)
print("2.1. Алгоритм Дойча-Йожи для Варианта 4 (n = 2, 5 запусков)")
print("=" * 80)

n_var = 2
for run_idx in range(1, 6):
    oracle, true_type, f_vals = dj_function(n_var)

    measured_f = []
    for x_val in range(2 ** n_var):
        qc_test = QuantumCircuit(n_var + 1, 1)
        for b in range(n_var):
            if (x_val >> b) & 1:
                qc_test.x(b)
        qc_test.compose(oracle, inplace=True)
        qc_test.measure(n_var, 0)
        res_bit = int(list(sim.run(transpile(qc_test, sim), shots=1).result().get_counts().keys())[0])
        measured_f.append(res_bit)

    assert measured_f == f_vals

    qc_dj = QuantumCircuit(n_var + 1, n_var)
    qc_dj.x(n_var)
    qc_dj.h(range(n_var + 1))
    qc_dj.compose(oracle, inplace=True)
    qc_dj.h(range(n_var))
    qc_dj.measure(range(n_var), range(n_var))

    counts = sim.run(transpile(qc_dj, sim), shots=1024).result().get_counts()
    out_state = list(counts.keys())[0]
    algo_type = "постоянная" if out_state == '0' * n_var else "сбалансированная"

    print(f"Запуск {run_idx}: Таблица = {f_vals} | Измерено: '{out_state}' -> {algo_type} (Истина: {true_type})")
    assert algo_type == true_type

print("Assert Passed: все 5 независимых запусков распознаны корректно.")

print("\n" + "=" * 80)
print("2.2. Проверка dj_from_truth_table для n = 2, 3, 4")
print("=" * 80)

for n_test in [2, 3, 4]:
    total_len = 2 ** n_test
    for _ in range(50):
        val = np.random.choice([0, 1])
        f_tab = [val] * total_len
        qc_o = dj_from_truth_table(f_tab)
        qc_dj = QuantumCircuit(n_test + 1, n_test)
        qc_dj.x(n_test)
        qc_dj.h(range(n_test + 1))
        qc_dj.compose(qc_o, inplace=True)
        qc_dj.h(range(n_test))
        qc_dj.measure(range(n_test), range(n_test))
        counts = sim.run(transpile(qc_dj, sim), shots=100).result().get_counts()
        assert list(counts.keys())[0] == '0' * n_test

    for _ in range(50):
        f_tab = [0] * (total_len // 2) + [1] * (total_len // 2)
        np.random.shuffle(f_tab)
        qc_o = dj_from_truth_table(f_tab)
        qc_dj = QuantumCircuit(n_test + 1, n_test)
        qc_dj.x(n_test)
        qc_dj.h(range(n_test + 1))
        qc_dj.compose(qc_o, inplace=True)
        qc_dj.h(range(n_test))
        qc_dj.measure(range(n_test), range(n_test))
        counts = sim.run(transpile(qc_dj, sim), shots=100).result().get_counts()
        assert '0' * n_test not in counts

    print(f"n = {n_test}: 50 постоянных и 50 сбалансированных функций успешно проверены (Assert Passed)")

print("\n" + "=" * 80)
print("2.3. Несбалансированные функции для n = 3 (1, 2, 3 единицы)")
print("=" * 80)
print("Формула вероятности: P(|0...0>) = (1 / 2^(2n)) * (Sum_x (-1)^f(x))^2\n")

for k_ones in [1, 2, 3]:
    f_tab = [1] * k_ones + [0] * (8 - k_ones)
    sum_terms = (8 - k_ones) * 1 + k_ones * (-1)
    p_theor = (1.0 / (2 ** 6)) * (sum_terms ** 2)

    qc_o = dj_from_truth_table(f_tab)
    qc_dj = QuantumCircuit(4, 3)
    qc_dj.x(3)
    qc_dj.h(range(4))
    qc_dj.compose(qc_o, inplace=True)
    qc_dj.h(range(3))
    qc_dj.measure(range(3), range(3))

    shots_count = 20000
    counts = sim.run(transpile(qc_dj, sim), shots=shots_count).result().get_counts()
    p_sim = counts.get('000', 0) / shots_count
    print(f"Единиц: {k_ones} | P_теор(|000>) = {p_theor:.5f} | P_симуляция = {p_sim:.5f} | Разница = {abs(p_theor - p_sim):.5f}")

print("\nОбъяснение к 2.3:")
print("Если функция не является строго постоянной или сбалансированной,")
print("исход |0...0> появляется с вероятностью строго больше нуля, но меньше единицы.")
print("Поэтому наблюдение нулевого исхода не гарантирует постоянство произвольной функции.")

print("\n" + "=" * 80)
print("2.4. Сравнение квантового и классических подходов для n = 2..7")
print("=" * 80)

p_err_theor_n3_q3 = 2.0 * comb(4, 3) / comb(8, 3)
mc_trials = 100000
mc_errors = 0
for _ in range(mc_trials):
    balanced_sample = np.random.choice([0, 0, 0, 0, 1, 1, 1, 1], size=3, replace=False)
    if np.all(balanced_sample == 0) or np.all(balanced_sample == 1):
        mc_errors += 1
p_err_mc = mc_errors / mc_trials
print(f"Монте-Карло для n=3, q=3: P_теор = {p_err_theor_n3_q3:.5f}, P_МК = {p_err_mc:.5f}")

n_values = list(range(2, 8))
q_classical_rand = []
q_classical_determ = []

print(f"\n{'n':<3} | {'Кубиты':<8} | {'Глубина':<9} | {'Классич. детерм.':<18} | {'Классич. вероятн. (P_err <= 0.01)':<32}")
print("-" * 80)

for n_idx in n_values:
    dummy_tab = [0] * (2 ** (n_idx - 1)) + [1] * (2 ** (n_idx - 1))
    qc_o = dj_from_truth_table(dummy_tab)
    qc_dj = QuantumCircuit(n_idx + 1, n_idx)
    qc_dj.x(n_idx)
    qc_dj.h(range(n_idx + 1))
    qc_dj.compose(qc_o, inplace=True)
    qc_dj.h(range(n_idx))
    qc_dj.measure(range(n_idx), range(n_idx))

    qc_trans = transpile(qc_dj, sim)
    depth = qc_trans.depth()

    c_det = 2 ** (n_idx - 1) + 1
    q_classical_determ.append(c_det)

    q_min = 1
    for q_cand in range(2, 2 ** (n_idx - 1) + 1):
        p_err = 2.0 * comb(2 ** (n_idx - 1), q_cand) / comb(2 ** n_idx, q_cand)
        if p_err <= 0.01:
            q_min = q_cand
            break
    q_classical_rand.append(q_min)

    print(f"{n_idx:<3} | {n_idx + 1:<8} | {depth:<9} | {c_det:<18} | q = {q_min:<30}")

plt.figure(figsize=(8, 4.8))
plt.plot(n_values, [1] * len(n_values), 'g-o', linewidth=2, label="Квантовый (1 запрос)")
plt.plot(n_values, q_classical_rand, 'b-s', linewidth=2, label="Классический вероятностный (P_err <= 0.01)")
plt.plot(n_values, q_classical_determ, 'r--^', linewidth=2, label="Классический детерминированный (2^(n-1)+1)")
plt.yscale('log')
plt.title("Число запросов к оракулу от числа входов n", fontsize=11)
plt.xlabel("Число входных кубитов n", fontsize=10)
plt.ylabel("Число запросов (log scale)", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=10)
plt.show()

print("\nОбъяснение к 2.4:")
print("Вероятность того, что q независимых запросов к сбалансированной функции")
print("случайно дадут одинаковый результат, спадает экспоненциально: P_err <= 2^(1-q).")
print("Поэтому для достижения ошибки P_err <= 1% классическому вероятностному")
print("алгоритму требуется всего q = 8 запросов независимо от размерности n.")
print("Детерминированный же алгоритм обязан перебрать строго более половины входов")
print("(2^(n-1) + 1), что приводит к экспоненциальному отставанию.")