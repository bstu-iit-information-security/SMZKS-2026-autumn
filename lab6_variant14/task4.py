"""Лабораторная работа №6. Задание 4. Оракул, диффузор, сборка Гровера."""
import numpy as np
from qiskit.quantum_info import Operator, Statevector
from _grover import build_oracle, build_diffuser, grover


def check_oracle():
    print("[ Пункт 1 ] Проверка оракула для n=2..5")
    for n in (2, 3, 4, 5):
        marked = format((1 << n) - 3, f'0{n}b')
        mat = Operator(build_oracle(n, marked)).data
        idx = int(marked, 2)
        ok = all(np.isclose(mat[x, x], -1 if x == idx else 1) for x in range(2 ** n))
        assert ok
        print(f"  n={n}, marked={marked}: диагональный, -1 на отмеченном -> {ok}")


def check_diffuser():
    print("[ Пункт 2 ] Сравнение диффузора с 2|s><s|-I")
    for n in (2, 3, 4):
        size = 2 ** n
        s = np.ones((size, 1)) / np.sqrt(size)
        ideal = 2 * (s @ s.T) - np.eye(size)
        got = Operator(build_diffuser(n)).data.real
        same = np.allclose(got, ideal) or np.allclose(got, -ideal)
        assert same
        sign = '+' if np.allclose(got, ideal) else '-'
        print(f"  n={n}: совпадает с точностью до знака ({sign}) -> {same}")


def check_grover():
    print("[ Пункт 3 ] Сравнение с sin^2((2k+1)theta), n=3")
    n, N, marked = 3, 8, '101'
    theta = np.arcsin(1 / np.sqrt(N))
    idx = int(marked, 2)
    for k in (1, 2):
        p = Statevector(grover(n, marked, k, measure=False)).probabilities()[idx]
        th = np.sin((2 * k + 1) * theta) ** 2
        assert np.isclose(p, th)
        print(f"  k={k}: P точн={p:.5f}, теория={th:.5f}, совпало")


def main():
    check_oracle()
    check_diffuser()
    check_grover()
    print("Все проверки задания 4 пройдены.")


if __name__ == "__main__":
    main()
