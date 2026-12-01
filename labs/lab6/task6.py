import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
def apply_mcz(qc, qubits):
    """Многоуправляемый Z-вентиль."""
    n = len(qubits)
    if n == 1:
        qc.z(qubits[0])
    elif n == 2:
        qc.cz(qubits[0], qubits[1])
    else:
        qc.h(qubits[-1])
        qc.mcx(qubits[:-1], qubits[-1])
        qc.h(qubits[-1])


def build_single_oracle(n: int, marked: str) -> QuantumCircuit:
    """Фазовый оракул для одного состояния |w>."""
    qc = QuantumCircuit(n, name=f"O({marked})")
    for i in range(n):
        if marked[n - 1 - i] == '0':
            qc.x(i)
    apply_mcz(qc, list(range(n)))
    for i in range(n):
        if marked[n - 1 - i] == '0':
            qc.x(i)
    return qc


def build_multi_oracle(n: int, marked_list: list) -> QuantumCircuit:
    """
    Оракул для набора состояний как произведение (последовательность)
    фазовых инверсий для всех w_i.
    """
    qc = QuantumCircuit(n, name="MultiOracle")
    for w in marked_list:
        qc.compose(build_single_oracle(n, w), inplace=True)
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


def get_grover_probabilities(n: int, marked_list: list, k_max: int = 15):
    """Вычисляет суммарную вероятность P(k) всех отмеченных состояний для k=0..k_max."""
    oracle = build_multi_oracle(n, marked_list)
    diffuser = build_diffuser(n)
    marked_set = set(marked_list)

    p_vals = []
    for k in range(k_max + 1):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(k):
            qc.compose(oracle, inplace=True)
            qc.compose(diffuser, inplace=True)

        sv = Statevector.from_instruction(qc)
        prob_dict = sv.probabilities_dict()


        total_p = sum(prob_dict.get(w, 0.0) for w in marked_set)
        p_vals.append(total_p)

    return p_vals


if __name__ == "__main__":
    n = 6
    N = 2 ** n  # N = 64
    k_range = list(range(16))

    print("=" * 80)
    print("ЗАДАНИЕ 6. Исследование алгоритма Гровера для нескольких решений M")
    print("Параметры: n = 6 кубитов, размер базы N = 64")
    print("=" * 80)

    M_values = [1, 2, 3, 4, 8]
    np.random.seed(42)  # Фиксированный seed

    plt.figure(figsize=(10, 5.5))
    table_data = []

    for M in M_values:

        chosen_ints = np.random.choice(N, size=M, replace=False)
        marked_states = [format(val, f'0{n}b') for val in sorted(chosen_ints)]


        p_k = get_grover_probabilities(n, marked_states, k_max=15)


        k_theor = int(np.floor((np.pi / 4.0) * np.sqrt(N / M)))

        first_loc_max_k = 0
        for k in range(1, 15):
            if p_k[k] >= p_k[k - 1] and p_k[k] >= p_k[k + 1]:
                first_loc_max_k = k
                break
        if first_loc_max_k == 0:
            first_loc_max_k = int(np.argmax(p_k[:k_theor + 2]))

        p_at_loc_max = p_k[first_loc_max_k]

        # Глобальный максимум на отрезке [0..15]
        glob_max_k = int(np.argmax(p_k))
        p_at_glob_max = p_k[glob_max_k]

        table_data.append({
            'M': M,
            'k_theor': k_theor,
            'k_first': first_loc_max_k,
            'p_first': p_at_loc_max,
            'k_glob': glob_max_k,
            'p_glob': p_at_glob_max,
            'p_k': p_k
        })

        plt.plot(k_range, p_k, marker='o', label=f"M = {M} (k_теор = {k_theor})")

    plt.title(r"Алгоритм Гровера при различном числе решений $M$ ($N = 64$)", fontsize=12)
    plt.xlabel("Число итераций $k$", fontsize=10)
    plt.ylabel("Суммарная вероятность $P(k)$", fontsize=10)
    plt.xticks(k_range)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()


    print("\n--- ТАБЛИЦА РЕЗУЛЬТАТОВ (Пункт 6.2) ---")
    print(f"{'M':<4} | {'k_теор (floor)':<16} | {'k_первый максимум':<18} | {'P в этом максимуме':<20}")
    print("-" * 65)
    for row in table_data:
        print(f"{row['M']:<4} | {row['k_theor']:<16} | {row['k_first']:<18} | {row['p_first']:<20.5f}")


    print("\n" + "=" * 80)
    print("ПУНКТ 6.3: Несовпадение первого локального и глобального максимума")
    print("=" * 80)
    mismatch_found = False
    for row in table_data:
        if row['k_first'] != row['k_glob']:
            mismatch_found = True
            print(f"-> Обнаружено для M = {row['M']}:")
            print(f"   - Первый локальный максимум:  k = {row['k_first']} с P = {row['p_first']:.5f}")
            print(f"   - Глобальный максимум [0..15]: k = {row['k_glob']} с P = {row['p_glob']:.5f}")

    print("\n[ОБЪЯСНЕНИЕ]:")
    print("1. Почему вероятность снова растет?")
    print("   Состояние системы в алгоритме Гровера вращается в двумерном подпространстве")
    print("   на постоянный угол 2*theta за каждый шаг. Вероятность строго подчиняется закону:")
    print("   P(k) = sin^2((2k + 1) * theta). Это периодическая функция (осцилляция).")
    print("   Пройдя через минимум, вектор состояния продолжает вращение по окружности и")
    print("   через период вновь приближается к целевому состоянию.")
    print("2. Почему глобальный максимум оказался дальше?")
    print("   При дискретном шаге вращения 2*theta вектор не всегда попадает точно в угол pi/2")
    print("   на первом полуобороте. На последующих периодах (например, при k = 6 для M = 8)")
    print("   дискретная сетка углов может оказаться ближе к pi/2, из-за чего пик чуть выше.")
    print("3. Правило выбора оптимального k:")
    print("   Всегда выбирается ПЕРВЫЙ локальный максимум (наименьшее k).")
    print("   Причина: выполнение дополнительных итераций ради выигрыша в доли процента")
    print("   в реальных квантовых системах не имеет смысла — накопление шума декогеренции")
    print("   и ошибок вентилей на длинных цепочках разрушит состояние сильнее любого выигрыша.")

    print("\n" + "=" * 80)
    print("ПУНКТ 6.4: Экстремальные случаи M = N/2 (32) и M = 3N/4 (48)")
    print("=" * 80)

    extreme_cases = {
        "M = N/2 (32)": 32,
        "M = 3N/4 (48)": 48
    }

    plt.figure(figsize=(9, 4.5))

    for name, m_count in extreme_cases.items():
        chosen_ints = np.random.choice(N, size=m_count, replace=False)
        marked_states = [format(val, f'0{n}b') for val in sorted(chosen_ints)]

        p_k = get_grover_probabilities(n, marked_states, k_max=15)
        theta_m = np.arcsin(np.sqrt(m_count / N))

        print(f"\nСлучай {name}:")
        print(f"  Угол theta = arcsin(sqrt({m_count}/{N})) = {theta_m:.4f} рад ({theta_m / np.pi:.3f} * pi)")
        print(f"  P(k=0) без итераций = {p_k[0]:.4f}")
        print(f"  P(k=1) после 1 шага = {p_k[1]:.4f}")
        print(f"  P(k=2) после 2 шага = {p_k[2]:.4f}")

        plt.plot(k_range, p_k, marker='s', linewidth=2, label=f"{name}")

    plt.title(r"Алгоритм Гровера при больших $M$ ($M = N/2$ и $M = 3N/4$)", fontsize=11)
    plt.xlabel("Число итераций $k$", fontsize=10)
    plt.ylabel("Суммарная вероятность $P(k)$", fontsize=10)
    plt.xticks(k_range)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

    print("\n[ВЫВОД ДЛЯ ПУНКТА 6.4]:")
    print("1. Для M = N/2 (32):")
    print("   Угол theta = pi/4. Вероятность P(k) = sin^2((2k+1)*pi/4) = 0.5 ДЛЯ ВСЕХ k!")
    print("   Никакого квантового усиления не происходит. Оптимальное число итераций k = 0.")
    print("2. Для M = 3N/4 (48):")
    print("   Угол theta = pi/3. Начальная вероятность P(0) = 0.75 (75%).")
    print("   После 1 итерации: P(1) = sin^2(3 * pi/3) = sin^2(pi) = 0 (упала до нуля!).")
    print("   Оптимальное число итераций k = 0.")
    print("3. Общий вывод (когда Гровер полезен):")
    print("   Алгоритм Гровера дает квадратичное ускорение ТОЛЬКО в режиме M << N (когда решений мало).")
    print("   Если же M >= N/2, то классический случайный поиск находит решение в среднем за 1-2 попытки")
    print("   (с вероятностью >= 50% вообще за 0 обращений к оракулу), и квантовый алгоритм бессмысленен.")
    print("=" * 80)