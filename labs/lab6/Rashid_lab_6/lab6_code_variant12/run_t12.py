import json, time, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.visualization import plot_histogram
from qlib import *
plt.rcParams['font.family'] = 'DejaVu Sans'
R = {}

# ---------- Задание 1.1: A=1,B=0,X=1
def labelled_fa():
    A,B,X,S,C = [QuantumRegister(1,n) for n in 'ABXSC']
    qc = QuantumCircuit(A,B,X,S,C); fa_direct(qc,A[0],B[0],X[0],S[0],C[0]); return qc
labelled_fa().draw('mpl', filename='fig/t1_fa_direct.png', style='bw', scale=1.1)

def fa_halves_lab():
    regs = [QuantumRegister(1,n) for n in ['A','B','X','S','C','s1','c1','c2']]
    qc = QuantumCircuit(*regs); fa_from_halves(qc,*[r[0] for r in regs]); return qc
fa_halves_lab().draw('mpl', filename='fig/t1_fa_halves.png', style='bw', scale=1.0)

fa = circ_fa_direct()
sv = Statevector(with_inputs({0:1, 1:0, 2:1}, fa))
R['t1_statevector'] = {k: [float(v.real), float(v.imag)] for k, v in sv.to_dict().items()}
# измерения, shots=1024
qm = QuantumCircuit(5, 5); qm.x(0); qm.x(2); qm.compose(fa, inplace=True); qm.measure(range(5), range(5))
sim = AerSimulator(seed_simulator=12)
counts = sim.run(transpile(qm, sim), shots=1024).result().get_counts()
R['t1_counts'] = counts
fig = plot_histogram(counts, title='A=1, B=0, X=1 (порядок бит: C S X B A)', figsize=(6,3.6)); fig.savefig('fig/t1_hist.png', dpi=150, bbox_inches='tight'); plt.close('all')

# ---------- Задание 1.2 и 1.3: тесты на 8 наборах
def test_fa(circ, nq):
    rows = []
    for (A,B,X), (Se, Ce) in TRUTH.items():
        out = basis_output(with_inputs({0:A,1:B,2:X}, circ))
        Sg, Cg = out[3], out[4]
        assert (Sg, Cg) == (Se, Ce), (A,B,X,Sg,Cg,Se,Ce)
        assert tuple(out[:3]) == (A,B,X)
        rows.append(dict(A=A,B=B,X=X,Se=Se,Ce=Ce,Sg=Sg,Cg=Cg))
    return rows
R['t1_table_direct'] = test_fa(circ_fa_direct(), 5)
R['t1_table_halves'] = test_fa(circ_fa_halves(), 8)
R['t1_stats_direct'] = gate_stats(circ_fa_direct())
R['t1_stats_halves'] = gate_stats(circ_fa_halves())

# ---------- Задание 1.4: сумматор с цепочкой переноса
def test_adder(n):
    qc = ripple_adder(n); cnt = 0
    for a in range(2**n):
        for b in range(2**n):
            pre = {}
            for i in range(n):
                pre[i] = (a >> i) & 1; pre[n+i] = (b >> i) & 1
            out = basis_output(with_inputs(pre, qc))
            s = sum(out[2*n+i] << i for i in range(n)) + (out[4*n] << n)
            assert s == a + b, (n, a, b, s)
            assert all(out[i] == pre[i] for i in range(2*n))
            cnt += 1
    return cnt
t=time.time()
R['t1_adder'] = {}
for n in (2,3,4):
    pairs = test_adder(n); st = gate_stats(ripple_adder(n)); st['pairs'] = pairs
    R['t1_adder'][n] = st
print('adders ok', time.time()-t)
R['t1_depth_growth'] = {n: gate_stats(ripple_adder(n)) for n in range(1,9)}
ns = list(range(1,9)); dep = [R['t1_depth_growth'][n]['depth'] for n in ns]
plt.figure(figsize=(5.8,3.4)); plt.plot(ns, dep, 'o-', color='#1f4e9c')
for n,d in zip(ns,dep): plt.annotate(str(d),(n,d),textcoords='offset points',xytext=(0,6),ha='center',fontsize=8)
plt.xlabel('Разрядность n'); plt.ylabel('Глубина схемы qc.depth()'); plt.grid(alpha=.3)
plt.title('Рост глубины сумматора с цепочкой переноса'); plt.tight_layout(); plt.savefig('fig/t1_depth.png', dpi=170); plt.close()
ripple_adder(2).draw('mpl', filename='fig/t1_adder2.png', style='bw', scale=0.9)

# ---------- Задание 2 (вариант 12)
def labelled(circ_builder_name):
    pass
variants = {'base': build_F_base(), 'opt': build_F_opt(), 'opt2': build_F_opt2()}
R['t2_stats'] = {k: gate_stats(v) for k, v in variants.items()}
R['t2_tests'] = {}
for k, c in variants.items():
    rows, ok = test_F(c, shots=100, seed=12)
    assert ok, k
    R['t2_tests'][k] = dict(all_ok=ok, rows=rows)
# схемы
variants['base'].draw('mpl', filename='fig/t2_base.png', style='bw', fold=22, scale=0.8)
variants['opt'].draw('mpl', filename='fig/t2_opt.png', style='bw', scale=1.0)
variants['opt2'].draw('mpl', filename='fig/t2_opt2.png', style='bw', scale=1.0)
json.dump(R, open('results_t12.json','w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k:R[k] for k in ['t1_counts','t1_stats_direct','t1_stats_halves','t1_adder','t2_stats']}, ensure_ascii=False, indent=1))
print({n:(v['depth']) for n,v in R['t1_depth_growth'].items()})
print('all asserts passed;', time.time()-t)
