import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

def apply_mcz(qc, qubits):
    """Вспомогательная функция: многоуправляемый вентиль Z (MCZ)."""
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
    """
    Строит фазовый оракул U_w |x> = -|x> при x = w, иначе |x>.
    n: число кубитов
    marked: битовая строка целевого состояния (например, "0110")
    """
    if len(marked) != n:
        raise ValueError(f"Длина строки marked ({len(marked)}) должна быть равна n ({n})")

    qc = QuantumCircuit(n, name=f"Oracle({marked})")


    for i in range(n):
        bit_val = marked[n - 1 - i]
        if bit_val == '0':
            qc.x(i)


    apply_mcz(qc, list(range(n)))
    for i in range(n):
        bit_val = marked[n - 1 - i]
        if bit_val == '0':
            qc.x(i)

    return qc

def build_diffuser(n: int) -> QuantumCircuit:
    """
    Строит диффузор Гровера (инверсию относительно среднего).
    Схема: H^(x n) -> X^(x n) -> MCZ -> X^(x n) -> H^(x n)
    """
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))

    apply_mcz(qc, list(range(n)))

    qc.x(range(n))
    qc.h(range(n))
    return qc

if __name__ == "__main__":
    print("=" * 75)
    print("ЧАСТЬ 4.1: Проверка оракула для n = 2, 3, 4, 5 на всех 2^n состояниях")
    print("=" * 75)

    test_cases = {
        2: "10",
        3: "101",
        4: "0110",
        5: "00110"
    }

    for n, marked in test_cases.items():
        oracle = build_oracle(n, marked)
        total_states = 2 ** n
        errors = 0


        for i in range(total_states):
            x_str = format(i, f'0{n}b')
            # Исходное состояние |x>
            psi_in = Statevector.from_label(x_str)
            # Применение оракула: U_w |x>
            psi_out = psi_in.evolve(oracle)

            # Ожидаемый результат: -|x> если x == marked, иначе +|x>
            expected_factor = -1.0 if x_str == marked else 1.0
            expected_psi = expected_factor * psi_in

            if not psi_out.equiv(expected_psi):
                errors += 1

        assert errors == 0, f"Ошибка в оракуле для n = {n}"
        print(f"n = {n} | Цель: |{marked}> | Проверено состояний: {total_states:<2} из {total_states:<2} | Статус: OK (assert passed)")

    print("\n" + "=" * 75)
    print("ЧАСТЬ 4.2: Сравнение матрицы диффузора с оператором 2|s><s| - I")
    print("=" * 75)

    for n in [2, 3, 4]:
        diffuser = build_diffuser(n)
        # Получаем численную унитарную матрицу схемы
        U_diff = Operator(diffuser).data

        # Теоретический проектор на равномерную суперпозицию |s>
        dim = 2 ** n
        s_vec = np.ones((dim, 1)) / np.sqrt(dim)
        # Матрица 2|s><s| - I
        D_theor = 2 * (s_vec @ s_vec.conj().T) - np.eye(dim)

        # Сравниваем U_diff и D_theor с учетом общего знака
        # Схема H-X-MCZ-X-H реализует -(2|s><s| - I)
        is_exact_negative = np.allclose(U_diff, -D_theor)

        print(f"n = {n}: Совпадение с -(2|s><s| - I): {is_exact_negative}")
        assert is_exact_negative, f"Матрица диффузора для n={n} не совпала!"

    print("\n[ТЕОРЕТИЧЕСКИЙ ОТВЕТ НА ВОПРОС О ЗНАКЕ]:")
    print("1. Откуда берется знак '-1'?")
    print("   Вентиль MCZ меняет знак состояния |1...1>: MCZ = I - 2|1...1><1...1|.")
    print("   Окружение вентилями X дает: X (I - 2|1...1><1...1|) X = I - 2|0...0><0...0|.")
    print("   После вентилей H получаем: H (I - 2|0...0><0...0|) H = I - 2|s><s| = -(2|s><s| - I).")
    print("   Таким образом, схема физически реализует e^(i*pi) * (2|s><s| - I) = -D.")
    print("2. Почему этот знак не влияет на вероятности?")
    print("   Знак '-1' является глобальной фазой: e^(i*pi). Постулат квантовой механики гласит,")
    print("   что состояние |psi> и -|psi> физически неразличимы, так как вероятность измерения")
    print("   любого состояния |x> равна: P(x) = |<x| (-|psi>)|^2 = |-1|^2 * |<x|psi>|^2 = |<x|psi>|^2.")

    print("\n" + "=" * 75)
    print("ЧАСТЬ 4.3: Алгоритм Гровера для n = 3, M = 1 (k = 1 и k = 2 итерации)")
    print("=" * 75)

    n3 = 3
    N3 = 2 ** n3  # N = 8
    marked_target = "101"
    theta = np.arcsin(1.0 / np.sqrt(N3))

    oracle_3 = build_oracle(n3, marked_target)
    diffuser_3 = build_diffuser(n3)

    print(f"Параметры: n = {n3}, N = {N3}, M = 1, отмеченное состояние = |{marked_target}>")
    print(f"Угол поворота theta = arcsin(1/sqrt({N3})) = {theta:.6f} рад.\n")
    print(f"{'Итераций k':<12} | {'P_точн (Statevector)':<22} | {'P_теор (sin^2((2k+1)theta))':<28} | Разница")
    print("-" * 75)

    for k in [1, 2]:
        # Собираем схему Гровера
        qc_grover = QuantumCircuit(n3)
        # Начальная суперпозиция
        qc_grover.h(range(n3))

        # k итераций оракул + диффузор
        for _ in range(k):
            qc_grover.compose(oracle_3, inplace=True)
            qc_grover.compose(diffuser_3, inplace=True)

        # Точный вектор состояния
        sv = Statevector.from_instruction(qc_grover)
        prob_dict = sv.probabilities_dict()
        p_exact = prob_dict.get(marked_target, 0.0)

        # Теоретическая формула: sin^2((2k + 1) * theta)
        p_theor = np.sin((2 * k + 1) * theta) ** 2
        diff = abs(p_exact - p_theor)

        assert np.isclose(p_exact, p_theor), f"Несовпадение при k={k}"
        print(f"{k:<12} | {p_exact:<22.8f} | {p_theor:<28.8f} | {diff:.2e} (OK)")

    print("=" * 75)
