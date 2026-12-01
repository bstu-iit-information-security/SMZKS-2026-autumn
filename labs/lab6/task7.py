import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

def apply_mcz(qc, qubits):
    """Многоуправляемый Z-вентиль (MCZ)."""
    n = len(qubits)
    if n == 1:
        qc.z(qubits[0])
    elif n == 2:
        qc.cz(qubits[0], qubits[1])
    else:
        qc.h(qubits[-1])
        qc.mcx(qubits[:-1], qubits[-1])
        qc.h(qubits[-1])


def build_oracle(n: int, marked: str) -> QuantumCircuit:
    """Фазовый оракул для состояния marked."""
    qc = QuantumCircuit(n, name=f"Oracle({marked})")
    for i in range(n):
        if marked[n - 1 - i] == '0':
            qc.x(i)
    apply_mcz(qc, list(range(n)))
    for i in range(n):
        if marked[n - 1 - i] == '0':
            qc.x(i)
    return qc


def build_diffuser(n: int) -> QuantumCircuit:
    """Диффузор Гровера."""
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))
    apply_mcz(qc, list(range(n)))
    qc.x(range(n))
    qc.h(range(n))
    return qc


if __name__ == "__main__":

    var_id = 4
    n = 5
    N = 2 ** n  # 32
    target = "00110"
    k_range = list(range(16))

    print("=" * 80)
    print(f"ЗАДАНИЕ 7 ( ВАРИАНТ {var_id})")
    print(f"Параметры: n = {n} кубитов, N = {N}, отмеченное состояние |w> = |{target}>")
    print("=" * 80)

    oracle = build_oracle(n, target)
    diffuser = build_diffuser(n)
    sim = AerSimulator()

    p_exact = []
    p_theor = []
    circuits_meas = []

    theta = np.arcsin(1.0 / np.sqrt(N))

    for k in k_range:
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(k):
            qc.compose(oracle, inplace=True)
            qc.compose(diffuser, inplace=True)


        sv = Statevector.from_instruction(qc)
        p_exact.append(sv.probabilities_dict().get(target, 0.0))


        p_theor.append(np.sin((2 * k + 1) * theta) ** 2)


        qc_m = qc.copy()
        qc_m.measure_all()
        circuits_meas.append(qc_m)


    transpiled = transpile(circuits_meas, sim)
    job = sim.run(transpiled, shots=1024, seed_simulator=42)
    res = job.result()
    p_exp = [res.get_counts(k).get(target, 0) / 1024.0 for k in k_range]


    plt.figure(figsize=(9, 4.8))
    plt.plot(k_range, p_theor, 'k--', label=r"Теория $\sin^2((2k+1)\theta)$", alpha=0.7)
    plt.plot(k_range, p_exact, 'b-o', label=r"Точная $P_{\mathrm{точн}}(k)$ (Statevector)", markersize=6)
    plt.plot(k_range, p_exp, 'r--s', label=r"Эксперимент $P_{\mathrm{эксп}}(k)$ (1024 shots)", markersize=5)
    plt.title(f"Вариант 4: Алгоритм Гровера для $N=32$, состояние $|{target}\\rangle$", fontsize=11)
    plt.xlabel("Число итераций $k$", fontsize=10)
    plt.ylabel("Вероятность обнаружения", fontsize=10)
    plt.xticks(k_range)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

    k_theor = int(np.floor((np.pi / 4.0) * np.sqrt(N)))
    k_exact_opt = int(np.argmax(p_exact[:k_theor + 3]))
    k_exp_opt = int(np.argmax(p_exp[:k_theor + 3]))
    max_p_exact = p_exact[k_exact_opt]

    print("\n--- СВОДНАЯ ТАБЛИЦА (ПУНКТ 2) ---")
    print(f"{'Вариант':<8} | {'N':<4} | {'|w>':<8} | {'k_теор':<8} | {'k_точн':<8} | {'k_эксп':<8} | {'max P_точн':<10}")
    print("-" * 70)
    print(f"{var_id:<8} | {N:<4} | |{target}> | {k_theor:<8} | {k_exact_opt:<8} | {k_exp_opt:<8} | {max_p_exact:<10.4f}")

    print("\n" + "=" * 80)
    print("ОТВЕТ НА ПУНКТ 3:")
    print("=" * 80)
    print("1. Зависит ли оптимальное число итераций от отмеченного состояния при M = 1?")
    print("   Ответ: Строго НЕ зависит.")
    print("   Обоснование: Начальное состояние |s> представляет собой симметричную равномерную")
    print("   суперпозицию всех базисных состояний. Угол поворота theta = arcsin(1/sqrt(N))")
    print("   определяется исключительно размерностью базы N (для N=32 угол theta ≈ 0.177 рад).")
    print("   Поэтому для любого из 32 состояний точный максимум всегда приходится на k_точн = 4.")
    print("\n2. Почему k_эксп может отличаться от k_точн?")
    print("   Ответ: Из-за дробового шума конечной выборки (1024 shots). Вблизи оптимума (k=3, 4, 5)")
    print(f"   вероятности очень близки: P(3) = {p_exact[3]:.4f}, P(4) = {p_exact[4]:.4f}, P(5) = {p_exact[5]:.4f}.")
    print("   Статистическая погрешность при 1024 shots составляет sigma ≈ 1-3%, поэтому случайная")
    print("   флуктуация измерения может сделать значение при k=3 или k=5 случайно выше.")

    print("\n" + "=" * 80)
    print("ПУНКТ 4: Моделирование шума на вентилях CX (Вариант 4)")
    print("=" * 80)

    p2_list = [0.005, 0.02]
    plt.figure(figsize=(9, 4.8))
    plt.plot(k_range, p_exact, 'k--', linewidth=2, label="Без шума (идеал)")

    for p2 in p2_list:
        noise_model = NoiseModel()
        error_cx = depolarizing_error(p2, 2)
        noise_model.add_all_qubit_quantum_error(error_cx, ['cx'])

        sim_noisy = AerSimulator(noise_model=noise_model)

        circuits_noisy = []
        for k in k_range:
            qc = QuantumCircuit(n)
            qc.h(range(n))
            for _ in range(k):
                qc.compose(oracle, inplace=True)
                qc.compose(diffuser, inplace=True)
            qc.measure_all()
            circuits_noisy.append(qc)

        # Раскладываем MCZ во множество вентилей CX через transpile
        transpiled_noisy = transpile(circuits_noisy, sim_noisy, basis_gates=['sx', 'x', 'rz', 'cx'])
        job_noisy = sim_noisy.run(transpiled_noisy, shots=1024, seed_simulator=42)
        res_noisy = job_noisy.result()

        p_noisy = [res_noisy.get_counts(k).get(target, 0) / 1024.0 for k in k_range]
        k_noisy_opt = int(np.argmax(p_noisy))

        print(f"Шум p2 = {p2:<5} -> Оптимум сместился на k = {k_noisy_opt} | Макс P = {p_noisy[k_noisy_opt]:.4f}")
        plt.plot(k_range, p_noisy, marker='o', linewidth=1.8, label=f"Шум $p_2 = {p2}$ (пик при $k={k_noisy_opt}$)")

    plt.title(f"Влияние шума на алгоритм Гровера (Вариант 4, $|{target}\\rangle$)", fontsize=11)
    plt.xlabel("Число итераций $k$", fontsize=10)
    plt.ylabel("Вероятность обнаружения $P(k)$", fontsize=10)
    plt.xticks(k_range)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

    # Справка по вентилям после транспиляции
    qc_1step = QuantumCircuit(n)
    qc_1step.h(range(n))
    qc_1step.compose(oracle, inplace=True)
    qc_1step.compose(diffuser, inplace=True)
    qc_1step.measure_all()
    trans_1step = transpile(qc_1step, basis_gates=['sx', 'x', 'rz', 'cx'])
    cx_count = trans_1step.count_ops().get('cx', 0)

    print("\n[ОТВЕТЫ НА ВОПРОСЫ ПО ПУНКТУ 4]:")
    print(f"- Каждая 1 итерация Гровера после транспиляции требует ~{cx_count} вентилей CX.")
    print("1. Как шум меняет максимум P(k) и положение оптимума?")
    print("   Шум резко уменьшает максимальное значение P(k). Кроме того, положение оптимума")
    print("   сдвигается ВЛЕВО (в сторону меньших k, например с k=4 на k=3 или k=2).")
    print("2. Почему глубина схемы важна при шуме?")
    print("   С каждым шагом алгоритма накапливаются двухкубитные вентили CX. Вероятность")
    print("   сохранения когерентности падает экспоненциально: P_успеха ~ (1 - p2)^N_cx.")
    print("   При большой глубине шум начинает разрушать состояние быстрее, чем оракул и диффузор")
    print("   успевают усиливать амплитуду, поэтому ранняя остановка оказывается выгоднее.")
    print("=" * 80)