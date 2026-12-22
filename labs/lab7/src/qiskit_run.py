"""Qiskit/Aer implementation for tasks 1,2,3,4,6. Execute after installing requirements.
This mode was not executed in the packaging environment."""
from pathlib import Path
from math import gcd, ceil, log2
from fractions import Fraction
import csv
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate, QFT
from qiskit.quantum_info import Statevector, partial_trace
from qiskit_aer import AerSimulator
from sympy import factorint
from lab7 import CASES, kind, mod_mult_gate, factors_from_order, order_classical
ROOT=Path(__file__).resolve().parent/'results'/'qiskit'; ROOT.mkdir(parents=True,exist_ok=True)
SIM=AerSimulator(method='statevector'); rng=np.random.default_rng(2026)
def save(name,headers,rows):
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def twobit_function(case):
    qc=QuantumCircuit(2,name='Uf')
    if case in (2,3):qc.cx(0,1)
    if case in (3,4):qc.x(1)
    return qc
def dj_from_truth_table(vals):
    n=int(log2(len(vals))); assert len(vals)==2**n
    qc=QuantumCircuit(n+1,name='Uf')
    for i,b in enumerate(vals):
        if not b:continue
        zeros=[q for q in range(n) if not i&(1<<q)]
        for q in zeros:qc.x(q)
        qc.mcx(list(range(n)),n)
        for q in zeros:qc.x(q)
    return qc
def dj_function(n):
    vals=np.zeros(2**n,dtype=int)
    if rng.integers(2):vals[:]=rng.integers(2)
    else:vals[rng.choice(len(vals),len(vals)//2,replace=False)]=1
    return dj_from_truth_table(vals)
def read_truth(oracle):
    n=oracle.num_qubits-1;vals=[]
    for i in range(2**n):
        qc=QuantumCircuit(n+1)
        for q in range(n):
            if i&(1<<q):qc.x(q)
        qc.compose(oracle,inplace=True);s=Statevector.from_instruction(qc);probs=s.probabilities([n]);assert np.isclose(max(probs),1);vals.append(int(np.argmax(probs)))
    return vals
def dj_circuit(oracle,px=True,fh=True,last=True,measure=True):
    n=oracle.num_qubits-1;qc=QuantumCircuit(n+1,n if measure else 0)
    if px:qc.x(n)
    if fh:qc.h(range(n))
    qc.h(n); gate=oracle.to_gate(); gate.label='Uf'; qc.append(gate,range(n+1));assert sum(i.operation.label=='Uf' for i in qc.data)==1
    if last:qc.h(range(n))
    if measure:qc.measure(range(n),range(n))
    return qc
def run(qc,shots=1024,seed=2026):
    tr=transpile(qc,SIM,seed_transpiler=2026,optimization_level=0);return SIM.run(tr,shots=shots,seed_simulator=seed).result().get_counts()
def decide(oracle,seed=2026):
    n=oracle.num_qubits-1;c=run(dj_circuit(oracle),seed=seed);return ('constant' if c.get('0'*n,0)>512 else 'balanced'),c
def deutsch_decide(oracle):return decide(oracle)[0]
def shor_circuit(N,a,m):
    n=ceil(log2(N)); qc=QuantumCircuit(m+n,m);qc.h(range(m));qc.x(m)
    for k in range(m):
        b=pow(a,2**k,N)
        if b!=1:qc.append(UnitaryGate(mod_mult_gate(b,N),label=f'M{b}').control(),[k]+list(range(m,m+n)))
    qc.compose(QFT(m,do_swaps=True,inverse=True),list(range(m)),inplace=True);qc.measure(range(m),range(m));return qc
def shor_run(N,a,m,shots,seed):
    c=run(shor_circuit(N,a,m),shots,seed);rows=[]
    for b,count in sorted(c.items()):
        y=int(b,2); frac=Fraction(y,2**m).limit_denominator(N);r=frac.denominator;ok=r>1 and pow(a,r,N)==1;rows.append([y,count,str(Fraction(y,2**m)),str(frac),r,int(ok)])
    return rows,sum(x[1] for x in rows if x[-1])/shots
def shor_factor(N,bases):
    # Full-circuit implementation for table A (the assigned variant).
    if N>=64:raise ValueError('This implementation targets table A, N < 64')
    for i,a in enumerate(bases,1):
        if gcd(a,N)!=1 or not 1<a<N:continue
        rows,_=shor_run(N,a,2*ceil(log2(N)),2000,2026+i)
        for r in sorted({row[4] for row in rows if row[-1]}):
            pq=factors_from_order(N,a,r)
            if pq:return (*pq,a,i)
    return None
def main():
    for case in (1,2,3,4):
        s=Statevector.from_instruction(dj_circuit(twobit_function(case),last=False,measure=False));rho=partial_trace(s,[1]);expected=np.array([[1,1],[1,1]])/2 if kind(CASES[case])=='constant' else np.array([[1,-1],[-1,1]])/2;assert np.allclose(rho.data,expected)
        np.savetxt(ROOT/f'deutsch_state_{case}.txt',s.data,fmt='%s');np.savetxt(ROOT/f'deutsch_rho_{case}.txt',rho.data,fmt='%s')
    rows=[]
    for i in CASES:
        o=twobit_function(i);assert read_truth(o)==CASES[i]
        for mode,px,fh in [('normal',True,True),('no_X',False,True),('no_first_H',True,False)]:
            c=run(dj_circuit(o,px,fh));rows.append([i,mode,c.get('0',0),c.get('1',0),kind(CASES[i])])
    save('task1.csv',['case','mode','0','1','true_type'],rows)
    for i in list(CASES)+rng.integers(1,5,100).tolist():assert deutsch_decide(twobit_function(i))==kind(CASES[i])
    rows=[]
    for i in range(8):
        o=dj_function(3);v=read_truth(o);ans,c=decide(o,2026+i);assert ans==kind(v);rows.append([i+1,''.join(map(str,v)),str(c),ans,kind(v)])
    save('task2_random.csv',['run','truth','counts','answer','true_type'],rows)
    rows=[]
    for n in (2,3,4):
        for t in ('constant','balanced'):
            for i in range(50):
                v=np.zeros(2**n,dtype=int)
                if t=='constant':v[:]=rng.integers(2)
                else:v[rng.choice(len(v),len(v)//2,replace=False)]=1
                o=dj_from_truth_table(v);assert read_truth(o)==v.tolist();ans,_=decide(o,2026+i);assert ans==t;rows.append([n,t,i+1,''.join(map(str,v)),ans])
    save('task2_tests.csv',['n','type','run','truth','answer'],rows)
    rows=[]
    for ones in (1,2,3):
        o=dj_from_truth_table([1]*ones+[0]*(8-ones));c=run(dj_circuit(o),20000,2026+ones);rows.append([ones,((8-2*ones)/8)**2,c.get('000',0)/20000])
    save('task2_nonpromise.csv',['ones','theory','experimental'],rows)
    rows=[]
    with (ROOT.parent/'task2_queries.csv').open(encoding='utf-8-sig') as f:
        depth_inputs=list(csv.DictReader(f))
    for row in depth_inputs:
        n=int(row['n']);o=dj_from_truth_table([int(b) for b in row['truth']]);v=read_truth(o);ans,_=decide(o);assert ans==kind(v);qc=dj_circuit(o);tr=transpile(qc,basis_gates=['u','cx'],optimization_level=0,seed_transpiler=2026);rows.append([n,qc.num_qubits,tr.depth(),tr.count_ops().get('cx',0),ans])
    save('task2_depth.csv',['n','qubits','transpiled_depth','cx','answer'],rows)
    rows=[];precision=[];repeats=[]
    for a in (6,):
        for m in (7,11,12):
            rr,rate=shor_run(55,a,m,2000,2026+a+m);rows.extend([[a,m,*r] for r in rr]);precision.append([a,m,rate])
        for i in range(5):
            _,rate=shor_run(55,a,12,1024,2026+100*i+a);repeats.append([a,i+1,rate])
    save('task3_measurements.csv',['a','m','y','count','theta','fraction','r_candidate','accepted'],rows);save('task3_precision.csv',['a','m','rate'],precision);save('task4_repeats.csv',['a','run','rate'],repeats)
    result=shor_factor(55,[6]);assert result==(5,11,6,1) and 1<result[0]<55 and 1<result[1]<55 and result[0]*result[1]==55 and set(result[:2])==set(factorint(55));print('All Qiskit tests passed; factor:',result)
if __name__=='__main__':main()
