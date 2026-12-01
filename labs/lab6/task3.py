import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
def F_classic_var4(A, B, C, D):
    return int((not (A or B)) and (C ^ D))

def quantum_nor(qc, in1, in2, out):
    qc.x(in1)
    qc.x(in2)
    qc.ccx(in1, in2, out)
    qc.x(in1)
    qc.x(in2)


def build_optimized_circuit():
    qc = QuantumCircuit(6, 1)
    A, B, C, D, anc0, F = 0, 1, 2, 3, 4, 5


    quantum_nor(qc, A, B, anc0)

    qc.ccx(anc0, C, F)
    qc.ccx(anc0, D, F)


    quantum_nor(qc, A, B, anc0)


    qc.measure(F, 0)
    return qc

def build_basic_circuit():
    qc = QuantumCircuit(7, 1)
    A, B, C, D, anc0, anc1, F = 0, 1, 2, 3, 4, 5, 6
    quantum_nor(qc, A, B, anc0)
    qc.cx(C, anc1);
    qc.cx(D, anc1)
    qc.ccx(anc0, anc1, F)
    qc.cx(C, anc1);
    qc.cx(D, anc1)
    quantum_nor(qc, A, B, anc0)
    qc.measure(F, 0)
    return qc


p1 = 0.001
p2_list = [0.0, 0.001, 0.005, 0.01, 0.02]
shots_count = 1024

accuracies = []
base_opt_circuit = build_optimized_circuit()

print("=" * 80)
print("Задание 3. Моделирование шума на схеме Варианта 4")
print("=" * 80)

for p2 in p2_list:

    noise_model = NoiseModel()


    error_1 = depolarizing_error(p1, 1)
    noise_model.add_all_qubit_quantum_error(error_1, ['u', 'x', 'sx', 'rz'])


    if p2 > 0:
        error_2 = depolarizing_error(p2, 2)
        noise_model.add_all_qubit_quantum_error(error_2, ['cx'])

    sim_noisy = AerSimulator(noise_model=noise_model)

    correct_shots_total = 0
    total_shots = 16 * shots_count

    show_table = (p2 == 0.01)
    if show_table:
        print(f"\n--- Подробная таблица результатов для p2 = {p2} (1024 shots на вход) ---")
        print(f"{'A B C D':<9} | {'F_класс':<8} | {'P(верно)':<10} | {'F_квант (макс)':<14} | Статус")
        print("-" * 55)

    for i in range(16):

        bits = [(i >> (3 - b)) & 1 for b in range(4)]
        exp_f = F_classic_var4(*bits)


        qc = QuantumCircuit(6, 1)
        for b_idx, val in enumerate(bits):
            if val:
                qc.x(b_idx)
        qc.compose(base_opt_circuit, inplace=True)


        qc_trans = transpile(qc, sim_noisy)

        counts = sim_noisy.run(qc_trans, shots=shots_count).result().get_counts()
        correct_shots = counts.get(str(exp_f), 0)
        correct_shots_total += correct_shots

        if show_table:
            # Преобладающий ответ
            most_frequent = max(counts, key=counts.get)
            prob_correct = correct_shots / shots_count
            status = "OK" if most_frequent == str(exp_f) else "FAIL"
            print(f"{str(bits):<9} | {exp_f:<8} | {prob_correct:<10.3f} | {most_frequent:<14} | {status}")

    acc = correct_shots_total / total_shots
    accuracies.append(acc)
    print(f"p2 = {p2:<5} -> Средняя доля правильных ответов: {acc:.4f} ({acc * 100:.2f}%)")

print("=" * 80)

plt.figure(figsize=(8, 5))
plt.plot(p2_list, accuracies, marker='o', color='crimson', linewidth=2, markersize=7)
plt.title("Зависимость точности от вероятности двухкубитного шума $p_2$ (Вариант 4)", fontsize=11)
plt.xlabel("Вероятность двухкубитного шума $p_2$", fontsize=10)
plt.ylabel("Доля правильных ответов", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.ylim(0.5, 1.02)
for x, y in zip(p2_list, accuracies):
    plt.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9)
plt.tight_layout()
plt.show()

# Ответы на контрольные вопросы
print("\n" + "=" * 80)
print("ОТВЕТЫ НА ВОПРОСЫ К ЗАДАНИЮ 3:")
print("=" * 80)
print("1. Как доля правильных ответов связана с числом двухкубитных вентилей в схеме?")
print("   Ответ: Каждый вентиль CCX при транспиляции раскладывается в 6 вентилей CX.")
print("   Вероятность безошибочного прохождения схемы приближенно оценивается как:")
print("   P_успеха ≈ (1 - p1)^(N_1q) * (1 - p2)^(N_cx).")
print("   С ростом p2 влияние вентилей CX становится доминирующим, поэтому доля правильных")
print("   ответов экспоненциально спадает при увеличении числа двухкубитных операций.\n")

qc_bas_trans = transpile(build_basic_circuit(), AerSimulator())
qc_opt_trans = transpile(build_optimized_circuit(), AerSimulator())
cx_bas = qc_bas_trans.count_ops().get('cx', 0)
cx_opt = qc_opt_trans.count_ops().get('cx', 0)

print(f"   Сравнение транспилированных схем:")
print(f"   - Базовая схема:       CX вентилей = {cx_bas}, глубина = {qc_bas_trans.depth()}")
print(f"   - Оптимизированная:    CX вентилей = {cx_opt}, глубина = {qc_opt_trans.depth()}\n")

print("2. Какая из двух реализаций устойчивее к шуму и почему?")
print(f"   Ответ: Оптимизированная схема устойчивее к шуму. При транспиляции она содержит")
print(f"   {cx_opt} вентилей CX против {cx_bas} в базовой, а также меньшую общую глубину,")
print("   благодаря чему квантовые состояния меньше подвержены декогеренции и деполяризации.")
print("=" * 80)