from pathlib import Path
from fractions import Fraction
from math import gcd, comb, ceil, log
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate, QFTGate
from qiskit.quantum_info import Statevector, Operator, partial_trace
from qiskit_aer import AerSimulator
from sympy import factorint, totient

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 2607
RNG = np.random.default_rng(SEED)
SIM = AerSimulator(method="statevector", max_parallel_threads=4)
RESULT = {}


def run(qc, shots=1024, seed=SEED, memory=False):
    compiled = transpile(
        qc, SIM, optimization_level=0, seed_transpiler=SEED, num_processes=1
    )
    return SIM.run(
        compiled, shots=shots, seed_simulator=seed, memory=memory
    ).result()


def figure(qc, name, fold=35):
    fig = qc.draw("mpl", fold=fold, style="iqp", scale=0.8)
    fig.savefig(OUT / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def twobit_function(case):
    qc = QuantumCircuit(2, name="U_f")
    if case in (2, 3):
        qc.cx(0, 1)
    if case in (3, 4):
        qc.x(1)
    return qc


def deutsch_circuit(
    oracle, prepare_x=True, prepare_h=True, final_h=True, measure=True
):
    qc = QuantumCircuit(2, 1)
    if prepare_x:
        qc.x(1)
    if prepare_h:
        qc.h(0)
    qc.h(1)
    qc.append(oracle.to_gate(label="U_f"), [0, 1])
    if final_h:
        qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc


def truth_from_oracle(oracle):
    n = oracle.num_qubits - 1
    values = []
    for x in range(1 << n):
        state = Statevector.from_int(x, 1 << (n + 1)).evolve(oracle)
        probabilities = state.probabilities()
        index = int(np.argmax(probabilities))
        assert np.isclose(probabilities[index], 1)
        assert index % (1 << n) == x
        values.append(index >> n)
    return values


def constant(values):
    return len(set(values)) == 1


def deutsch_decide(oracle):
    qc = deutsch_circuit(oracle)
    assert sum(item.operation.label == "U_f" for item in qc.data) == 1
    counts = run(qc).get_counts()
    return "constant" if counts.get("0", 0) == 1024 else "balanced"


def task1():
    rows = []
    for case in range(1, 5):
        oracle = twobit_function(case)
        values = truth_from_oracle(oracle)
        counts = run(deutsch_circuit(oracle)).get_counts()
        answer = deutsch_decide(oracle)
        assert (answer == "constant") == constant(values)
        state = Statevector.from_instruction(
            deutsch_circuit(oracle, final_h=False, measure=False)
        )
        rho = partial_trace(state, [1]).data
        sign = 1 if constant(values) else -1
        assert np.allclose(rho, np.array([[1, sign], [sign, 1]]) / 2)
        no_x = run(deutsch_circuit(oracle, prepare_x=False)).get_counts()
        no_h = run(deutsch_circuit(oracle, prepare_h=False)).get_counts()
        rows.append(
            dict(
                case=case,
                truth=values,
                counts=counts,
                answer=answer,
                state=[[float(z.real), float(z.imag)] for z in state.data],
                rho=rho.real.tolist(),
                no_x=no_x,
                no_h=no_h,
            )
        )
    for case in RNG.integers(1, 5, size=100):
        oracle = twobit_function(int(case))
        assert (deutsch_decide(oracle) == "constant") == constant(
            truth_from_oracle(oracle)
        )
    figure(deutsch_circuit(twobit_function(1)), "deutsch")
    RESULT["task1"] = rows
    print("Задание 1. Четыре оракула, 1024 shots")
    for row in rows:
        print(row["case"], row["truth"], row["counts"], row["answer"], "OK")
    print("Случайные функции: 100/100, один вызов оракула")


def dj_from_truth_table(values):
    n = (len(values) - 1).bit_length()
    assert len(values) == 1 << n and set(values) <= {0, 1}
    qc = QuantumCircuit(n + 1, name="U_f")
    for x, value in enumerate(values):
        if value:
            zeros = [j for j in range(n) if not (x >> j & 1)]
            for j in zeros:
                qc.x(j)
            qc.mcx(list(range(n)), n)
            for j in zeros:
                qc.x(j)
    return qc


def dj_function(n):
    qc = QuantumCircuit(n + 1, name="U_f")
    if RNG.integers(2):
        if RNG.integers(2):
            qc.x(n)
        return qc
    on_states = RNG.choice(1 << n, 1 << (n - 1), replace=False)
    for x in on_states:
        ones = [j for j in range(n) if x >> j & 1]
        for j in ones:
            qc.x(j)
        qc.mcx(list(range(n)), n)
        for j in ones:
            qc.x(j)
    return qc


def dj_circuit(oracle):
    n = oracle.num_qubits - 1
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    qc.compose(oracle, inplace=True)
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def error_probability(n, q):
    return 2 * comb(1 << (n - 1), q) / comb(1 << n, q) if q <= 1 << (n - 1) else 0


def task2():
    rows = []
    for n in (2,):
        for j in range(5):
            oracle = dj_function(n)
            vals = truth_from_oracle(oracle)
            counts = run(dj_circuit(oracle), seed=SEED + j).get_counts()
            answer = counts.get("0" * n, 0) == 1024
            assert answer == constant(vals)
            rows.append(
                dict(n=n, run=j + 1, values=vals, counts=counts, constant=answer)
            )
    validation = []
    for n in (2, 3, 4):
        for kind in (0, 1):
            circuits = []
            for j in range(50):
                vals = (
                    [int(RNG.integers(2))] * (1 << n)
                    if kind == 0
                    else RNG.permutation(
                        [0] * (1 << (n - 1)) + [1] * (1 << (n - 1))
                    ).tolist()
                )
                oracle = dj_from_truth_table(vals)
                assert truth_from_oracle(oracle) == vals
                circuits.append(dj_circuit(oracle))
            result = run(circuits)
            for j in range(50):
                assert (result.get_counts(j).get("0" * n, 0) == 1024) == (kind == 0)
            validation.append([n, "constant" if kind == 0 else "balanced", 50, 50])
    broken = []
    for ones in (1, 2, 3):
        values = [1] * ones + [0] * (8 - ones)
        qc = dj_circuit(dj_from_truth_table(values))
        ideal = Statevector.from_instruction(
            qc.remove_final_measurements(inplace=False)
        ).probabilities([0, 1, 2])[0]
        counts = run(qc, shots=20000).get_counts()
        theory = ((8 - 2 * ones) / 8) ** 2
        assert np.isclose(ideal, theory)
        broken.append(
            [ones, theory, counts.get("000", 0), counts.get("000", 0) / 20000]
        )
    resources = []
    for n in range(2, 8):
        oracle = dj_function(n)
        vals = truth_from_oracle(oracle)
        qc = dj_circuit(oracle)
        compiled = transpile(
            qc, SIM, optimization_level=1, seed_transpiler=SEED, num_processes=1
        )
        counts = (
            SIM.run(compiled, shots=1024, seed_simulator=SEED).result().get_counts()
        )
        assert (counts.get("0" * n, 0) == 1024) == constant(vals)
        q = next(
            q for q in range(1, (1 << n) + 1) if error_probability(n, q) <= 0.01
        )
        resources.append([n, n + 1, compiled.depth(), (1 << (n - 1)) + 1, q, 1])
    trials = 50000
    errors = sum(
        len(set(RNG.choice(8, 3, replace=False) < 4)) == 1 for _ in range(trials)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, label in (
        (3, "Классический детерминированный"),
        (4, "Классический, ошибка ≤1%"),
        (5, "Квантовый"),
    ):
        ax.plot(
            [r[0] for r in resources],
            [r[col] for r in resources],
            "o-",
            label=label,
        )
    ax.set(xlabel="Входных кубитов n", ylabel="Запросов к оракулу", yscale="log")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "queries.png", dpi=180)
    plt.close(fig)
    figure(dj_circuit(dj_from_truth_table([0, 1, 1, 0])), "dj")
    RESULT["task2"] = dict(
        random=rows,
        validation=validation,
        broken=broken,
        resources=resources,
        monte_carlo=[trials, errors, errors / trials, error_probability(3, 3)],
    )
    print("Задание 2. Случайные оракулы: 5/5; таблицы истинности: 300/300")
    print("Нарушение обещания [единиц, P(000), нулей, частота]", broken)
    print(
        "Монте-Карло",
        errors,
        "/",
        trials,
        "=",
        errors / trials,
        "теория",
        error_probability(3, 3),
    )
    print("Ресурсы [n, кубиты, глубина, классич., вероятн., квант.]", resources)


def order(a, N):
    r = 1
    while pow(a, r, N) != 1:
        r += 1
    return r


def mod_mult_gate(b, N):
    n = (N - 1).bit_length()
    size = 1 << n
    matrix = np.zeros((size, size), complex)
    for x in range(size):
        matrix[b * x % N if x < N else x, x] = 1
    assert np.allclose(matrix.conj().T @ matrix, np.eye(size))
    for x in range(N):
        assert np.argmax(abs(matrix[:, x])) == b * x % N
    return UnitaryGate(matrix, label=f"M{b}")


def controlled_multiplier(b, N):
    gate = mod_mult_gate(b, N)
    matrix = gate.to_matrix()
    size = len(matrix)
    controlled = np.eye(2 * size, dtype=complex)
    controlled[1::2, 1::2] = matrix
    assert np.allclose(controlled[::2, ::2], np.eye(size))
    return UnitaryGate(controlled, label=f"cM{b}")


def shor_circuit(N, a, m):
    n = (N - 1).bit_length()
    control = QuantumRegister(m, "C")
    target = QuantumRegister(n, "T")
    bits = ClassicalRegister(m, "y")
    qc = QuantumCircuit(control, target, bits)
    qc.x(target[0])
    qc.h(control)
    for k in range(m):
        b = pow(a, 1 << k, N)
        if b != 1:
            qc.append(controlled_multiplier(b, N), [control[k], *target])
    qc.append(QFTGate(m).inverse(), control)
    qc.measure(control, bits)
    return qc


def process(counts, N, a, m):
    rows = []
    good = 0
    for key, count in sorted(counts.items(), key=lambda p: -p[1]):
        y = int(key, 2)
        frac = Fraction(y, 1 << m).limit_denominator(N)
        r = frac.denominator
        valid = r > 1 and pow(a, r, N) == 1
        good += count * valid
        rows.append([key, y, count, str(frac), r, bool(valid)])
    return good / sum(counts.values()), rows


def factors_from_order(N, a, r):
    if r % 2:
        return None
    x = pow(a, r // 2, N)
    p, q = gcd(x - 1, N), gcd(x + 1, N)
    return (p, q) if 1 < p < N and 1 < q < N and p * q == N else None


def task3():
    N = 33
    a = 2
    n = (N - 1).bit_length()
    r = order(a, N)
    assert gcd(a, N) == 1 and r == 10 and factorint(N) == {3: 1, 11: 1}
    data = []
    all_counts = {}
    for base in (2, 5):
        for m in ((n + 1, 2 * n - 1, 2 * n) if base == 2 else (2 * n,)):
            qc = shor_circuit(N, base, m)
            counts = run(qc, shots=2000).get_counts()
            p, rows = process(counts, N, base, m)
            rb = order(base, N)
            theory = float(totient(rb) / rb)
            se = (theory * (1 - theory) / 2000) ** 0.5
            data.append(
                dict(
                    a=base,
                    m=m,
                    r=rb,
                    p=p,
                    theory=theory,
                    within_95=abs(p - theory) <= 1.96 * se,
                    rows=rows,
                    factors=factors_from_order(N, base, rb),
                )
            )
            all_counts[(base, m)] = counts
            print(
                "Шор",
                N,
                "a=",
                base,
                "m=",
                m,
                "кубитов",
                qc.num_qubits,
                "засчитано",
                p,
                "теория",
                theory,
                flush=True,
            )
    figure(shor_circuit(33, 2, 12), "shor", fold=-1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for ax, base in zip(axes, (2, 5)):
        counts = all_counts[(base, 12)]
        top = sorted(counts.items(), key=lambda x: -x[1])[:20]
        ax.bar([int(k, 2) for k, v in top], [v / 2000 for k, v in top], width=28)
        ax.set(
            title=f"N=33, a={base}, m=12, 2000 shots",
            xlabel="Измеренное y",
            ylabel="Частота",
        )
    fig.tight_layout()
    fig.savefig(OUT / "shor_hist.png", dpi=180)
    plt.close(fig)
    RESULT["task3"] = data


def task4():
    qc = shor_circuit(33, 2, 12)
    compiled = transpile(qc, SIM, optimization_level=0, num_processes=1)
    rates = []
    first = []
    for seed in range(SEED, SEED + 5):
        result = SIM.run(
            compiled, shots=1024, seed_simulator=seed, memory=True
        ).result()
        rates.append(process(result.get_counts(), 33, 2, 12)[0])
        first.append(
            next(
                i
                for i, key in enumerate(result.get_memory(), 1)
                if process({key: 1}, 33, 2, 12)[0]
            )
        )
    p = 0.4
    T = ceil(log(0.01) / log(1 - p))
    RESULT["task4"] = dict(
        rates=rates,
        mean=float(np.mean(rates)),
        sd=float(np.std(rates, ddof=1)),
        first=first,
        T=T,
    )
    print("Задание 4", RESULT["task4"], flush=True)


def shor_factor(N, bases):
    n = (N - 1).bit_length()
    for attempt, a in enumerate(bases, 1):
        if gcd(a, N) != 1:
            continue
        counts = run(
            shor_circuit(N, a, 2 * n), shots=2000, seed=SEED + attempt
        ).get_counts()
        _, rows = process(counts, N, a, 2 * n)
        for key, y, count, frac, r, valid in rows:
            if valid:
                factors = factors_from_order(N, a, r)
                if factors:
                    return (*sorted(factors), a, attempt)
    return None


def task6():
    value = shor_factor(33, [2, 5])
    assert value is not None
    p, q, a, attempts = value
    assert p * q == 33 and 1 < p < 33 and 1 < q < 33
    assert {p: 1, q: 1} == factorint(33)
    RESULT["task6"] = dict(p=p, q=q, a=a, attempts=attempts)
    print("Задание 6. shor_factor(33, [2, 5]) =", value, "OK", flush=True)


if __name__ == "__main__":
    for task in (task1, task2, task3, task4, task6):
        task()
        (OUT / "results.json").write_text(
            json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("Все проверки завершены успешно.", flush=True)
