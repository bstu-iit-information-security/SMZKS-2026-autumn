import numpy as np
from qiskit import QuantumCircuit

def build_oracle(n, marked):
    qc = QuantumCircuit(n)
    for j in range(n):
        if marked[n - 1 - j] == '0':
            qc.x(j)
    qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
    for j in range(n):
        if marked[n - 1 - j] == '0':
            qc.x(j)
    return qc

def build_diffuser(n):
    qc = QuantumCircuit(n)
    qc.h(range(n)); qc.x(range(n))
    qc.h(n - 1); qc.mcx(list(range(n - 1)), n - 1); qc.h(n - 1)
    qc.x(range(n)); qc.h(range(n))
    return qc

def grover(n, marked, k, measure=True):
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(range(n))
    oc, df = build_oracle(n, marked), build_diffuser(n)
    for _ in range(k):
        qc.compose(oc, inplace=True); qc.compose(df, inplace=True)
    if measure:
        qc.measure(range(n), range(n))
    return qc
