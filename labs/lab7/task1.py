import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, partial_trace
from qiskit_aer import AerSimulator

def twobit_function(num: int) -> QuantumCircuit:
    qc = QuantumCircuit(2, name=f"f_{num}")
    if num == 1:
        pass
    elif num == 2:
        qc.x(1)
    elif num == 3:
        qc.cx(0, 1)
    elif num == 4:
        qc.x(0)
        qc.cx(0, 1)
        qc.x(0)
    return qc

sim = AerSimulator()

print("=" * 70)
print("1.1. Запуск алгоритма Дойча для оракула f_4 (Вариант 4)")
print("=" * 70)

oracle_4 = twobit_function(4)
qc_deutsch = QuantumCircuit(2, 1)
qc_deutsch.x(1)
qc_deutsch.h(0)
qc_deutsch.h(1)
qc_deutsch.compose(oracle_4, inplace=True)
qc_deutsch.h(0)
qc_deutsch.measure(0, 0)

counts = sim.run(transpile(qc_deutsch, sim), shots=1024).result().get_counts()
res_bit = list(counts.keys())[0]
func_type = "сбалансированная" if res_bit == '1' else "постоянная"

print(f"Результат измерения q0: '{res_bit}' -> Функция: {func_type}")
assert func_type == "сбалансированная"
print("Assert Passed: результат совпадает с классическим типом функции.")
print("\nОбъяснение к 1.1:")
print("Целевой кубит в состоянии |-> дает фазовый кикбэк: U_f|x>|-> = (-1)^f(x)|x>|->.")
print("Для сбалансированной функции фазы базисных состояний противоположны,")
print("что переводит управляющий кубит в состояние |->, дающее после H исход '1'.")

print("\n" + "=" * 70)
print("1.2. Редуцированное состояние кубита 0 сразу после оракула")
print("=" * 70)

qc_state = QuantumCircuit(2)
qc_state.x(1)
qc_state.h(0)
qc_state.h(1)
qc_state.compose(oracle_4, inplace=True)

sv = Statevector.from_instruction(qc_state)
rho_0 = partial_trace(sv, [1])
minus_state = Statevector.from_label('-')
is_minus = np.allclose(rho_0.data, np.outer(minus_state.data, minus_state.data.conj()))

print(f"Состояние кубита 0 строго равно |->: {is_minus}")
assert is_minus

print("\nОбъяснение к 1.2:")
print("В вычислительном базисе оракул не меняет значение управляющего кубита,")
print("но за счет фазового кикбэка от суперпозиции целевого кубита изменяется")
print("относительная фаза между компонентами, переводя вектор из |+> в |->.")

print("\n" + "=" * 70)
print("1.3. Схема без вентиля X (целевой кубит в |0>)")
print("=" * 70)
print(f"{'Функция':<10} | {'Результат':<10} | {'Верный ответ':<15} | Статус")
print("-" * 55)

for num in [1, 2, 3, 4]:
    qc_no_x = QuantumCircuit(2, 1)
    qc_no_x.h(0)
    qc_no_x.h(1)
    qc_no_x.compose(twobit_function(num), inplace=True)
    qc_no_x.h(0)
    qc_no_x.measure(0, 0)

    c = sim.run(transpile(qc_no_x, sim), shots=1024).result().get_counts()
    got_bit = list(c.keys())[0]
    correct_type = "постоянная" if num in [1, 2] else "сбалансированная"
    algo_type = "сбалансированная" if got_bit == '1' else "постоянная"
    status = "ВЕРНО" if algo_type == correct_type else "ОШИБКА"
    print(f"f_{num:<8} | {got_bit:<10} | {correct_type:<15} | {status}")

print("\nОбъяснение к 1.3:")
print("Если целевой кубит находится в |+>, фазовый сдвиг не возникает,")
print("поскольку X|+> = |+>. Управляющий кубит всегда остается в |+> и")
print("после H дает '0'. Из-за этого сбалансированные функции ошибочно")
print("определяются как постоянные.")

print("\n" + "=" * 70)
print("1.4. Схема без первого вентиля H на управляющем кубите")
print("=" * 70)
print(f"{'Функция':<10} | {'Результат':<10} | {'Верный ответ':<15} | Статус")
print("-" * 55)

for num in [1, 2, 3, 4]:
    qc_no_h = QuantumCircuit(2, 1)
    qc_no_h.x(1)
    qc_no_h.h(1)
    qc_no_h.compose(twobit_function(num), inplace=True)
    qc_no_h.h(0)
    qc_no_h.measure(0, 0)

    c = sim.run(transpile(qc_no_h, sim), shots=1024).result().get_counts()
    got_bit = list(c.keys())[0] if len(c) == 1 else "0 и 1 (50/50)"
    correct_type = "постоянная" if num in [1, 2] else "сбалансированная"
    print(f"f_{num:<8} | {got_bit:<10} | {correct_type:<15} | Неопределенно")

print("\nОбъяснение к 1.4:")
print("Без суперпозиции оракул вызывается только на одном значении x=0.")
print("Завершающий вентиль H переводит кубит в состояние (|0>+|1>)/sqrt(2),")
print("что дает равновероятный случайный шум вместо детерминированного ответа.")

print("\n" + "=" * 70)
print("1.5. Проверка функции deutsch_decide")
print("=" * 70)

def deutsch_decide(oracle: QuantumCircuit) -> str:
    qc = QuantumCircuit(2, 1)
    qc.x(1)
    qc.h(0)
    qc.h(1)
    qc.append(oracle.to_gate(), [0, 1])
    qc.h(0)
    qc.measure(0, 0)

    res = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
    return "сбалансированная" if list(res.keys())[0] == '1' else "постоянная"

expected = {1: "постоянная", 2: "постоянная", 3: "сбалансированная", 4: "сбалансированная"}
for num, exp_type in expected.items():
    ans = deutsch_decide(twobit_function(num))
    assert ans == exp_type
    print(f"f_{num}: '{ans}' (OK)")

np.random.seed(42)
for _ in range(100):
    rand_num = np.random.choice([1, 2, 3, 4])
    assert deutsch_decide(twobit_function(rand_num)) == expected[rand_num]

print("Assert Passed: 100 случайных тестов пройдены успешно.")