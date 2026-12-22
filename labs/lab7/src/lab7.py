"""Independent statevector simulation. Run from any directory: python lab7.py."""
from pathlib import Path
from fractions import Fraction
from math import gcd, ceil, log2, comb, log
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sympy import factorint
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'; G=ROOT/'figures'; R.mkdir(exist_ok=True); G.mkdir(exist_ok=True)
SEED=202612
CASES={1:[0,0],2:[0,1],3:[1,0],4:[1,1]}
def basis(n,x=0):
    s=np.zeros(2**n,complex); s[x]=1; return s
def h(s,q):
    i=np.arange(len(s)); a=i[(i&(1<<q))==0]; b=a|(1<<q)
    u=s[a].copy(); v=s[b].copy(); s[a]=(u+v)/np.sqrt(2); s[b]=(u-v)/np.sqrt(2)
    return s
def xgate(s,q):return s[np.arange(len(s))^(1<<q)]
class Oracle:
    def __init__(self, vals):
        self.vals=np.asarray(vals,dtype=int); self.n=int(log2(len(vals)))
        assert len(vals)==2**self.n and np.all((self.vals==0)|(self.vals==1))
        i=np.arange(2**(self.n+1)); self.perm=i^(self.vals[i%(2**self.n)]<<self.n)
        self.calls=0
    def __call__(self,s):
        self.calls+=1; return s[self.perm]
def dj_from_truth_table(vals):return Oracle(vals)
def dj_function(n,rng):
    vals=np.zeros(2**n,dtype=int)
    if rng.integers(2): vals[:]=rng.integers(2)
    else: vals[rng.choice(len(vals),len(vals)//2,replace=False)]=1
    return Oracle(vals)
def read_truth(oracle):
    n=oracle.n; return [int(np.argmax(abs(oracle(basis(n+1,i)))**2)>>n) for i in range(2**n)]
def kind(vals):return 'constant' if len(set(vals))==1 else 'balanced' if sum(vals)*2==len(vals) else 'other'
def dj_state(oracle,n,prepare_x=True,first_h=True,final_h=True):
    s=basis(n+1)
    if prepare_x:s=xgate(s,n)
    if first_h:
        for q in range(n):h(s,q)
    h(s,n); s=oracle(s)
    if final_h:
        for q in range(n):h(s,q)
    return s
def marginal(s,n):return (abs(s.reshape(2,-1))**2).sum(axis=0)
def shots(p,n,rng):return rng.multinomial(n,np.maximum(p,0)/sum(p))
def dj_decide(oracle,n,rng,shots_n=1024):
    start=oracle.calls; counts=shots(marginal(dj_state(oracle,n),n),shots_n,rng)
    assert oracle.calls-start==1
    return ('constant' if counts[0]>shots_n/2 else 'balanced'),counts
def deutsch_decide(oracle,rng=None):return dj_decide(oracle,1,np.random.default_rng(SEED) if rng is None else rng)[0]
def mod_mult_gate(b,N):
    n=ceil(log2(N)); perm=np.array([(b*x)%N if x<N else x for x in range(2**n)])
    assert len(set(perm))==len(perm)
    mat=np.zeros((len(perm),len(perm)),complex); mat[perm,np.arange(len(perm))]=1
    assert np.allclose(mat.conj().T@mat,np.eye(len(perm)))
    for i in range(N):assert np.argmax(abs(mat[:,i]))==(b*i)%N
    return mat
def shor_state(N,a,m):
    """Full joint state, controlled permutation gates, inverse QFT on control axis."""
    n=ceil(log2(N)); Q=2**m; state=np.zeros((Q,2**n),complex);state[:,1]=1/np.sqrt(Q)
    for k in range(m):
        b=pow(a,2**k,N)
        if b==1:continue
        M=mod_mult_gate(b,N); select=(np.arange(Q)&(1<<k))!=0
        state[select]=state[select][:,np.argmax(abs(M),axis=1)]
    state=np.fft.fft(state,axis=0)/np.sqrt(Q) # exact inverse QFT
    assert np.isclose(np.linalg.norm(state),1)
    return state
def order_classical(N,a):
    if gcd(a,N)!=1:raise ValueError('not coprime')
    for r in range(1,N+1):
        if pow(a,r,N)==1:return r
    raise ValueError('order not found')
def candidates(N,a,m,counts):
    out=[]
    for y,count in enumerate(counts):
        if not count:continue
        frac=Fraction(y,2**m).limit_denominator(N);r=frac.denominator
        ok=r>1 and pow(a,r,N)==1
        out.append([y,int(count),str(Fraction(y,2**m)),str(frac),r,int(ok)])
    return out
def order_run(N,a,m,num,seed):
    s=shor_state(N,a,m); p=(abs(s)**2).sum(axis=1);counts=shots(p,num,np.random.default_rng(seed)); rows=candidates(N,a,m,counts)
    return rows,sum(r[1] for r in rows if r[-1])/num,p

def factors_from_order(N,a,r):
    if r<2 or r%2:return None
    z=pow(a,r//2,N); p,q=gcd(z-1,N),gcd(z+1,N)
    if 1<p<N and 1<q<N and p*q==N:return tuple(sorted((p,q)))
    return None
def shor_factor(N,bases):
    for attempt,a in enumerate(bases,1):
        if not 1<a<N or gcd(a,N)!=1:continue
        m=2*ceil(log2(N)); rows,_,_=order_run(N,a,m,2000,SEED+attempt)
        for r in sorted({row[4] for row in rows if row[-1]}):
            pq=factors_from_order(N,a,r)
            if pq:return (*pq,a,attempt)
    return None
def save(name,headers,rows):
    with (R/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def chart(name,x,series,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(8,3.8));
    for label,y in series:ax.plot(x,y,'o-',label=label)
    ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(G/name,dpi=180);plt.close(fig)
def error(n,q):return 2*comb(2**(n-1),q)/comb(2**n,q) if q<=2**(n-1) else 0.
def main():
    rng=np.random.default_rng(SEED); summary={}; logs=[]
    # Task 1
    summary['deutsch']={};rows=[]
    for case in (1,2,3,4):
        o=Oracle(CASES[case]);ans,c=dj_decide(o,1,rng);assert ans==kind(CASES[case]);s=dj_state(o,1,final_h=False);rho=s.reshape(2,2).T@s.reshape(2,2).conj();expected=np.array([[1,1],[1,1]])/2 if kind(CASES[case])=='constant' else np.array([[1,-1],[-1,1]])/2;assert np.allclose(rho,expected)
        summary['deutsch'][str(case)]={'counts':c.tolist(),'state':s.real.tolist(),'rho':rho.real.tolist()}
    for case,vals in CASES.items():
        for mode,px,fh in [('normal',True,True),('no_X',False,True),('no_first_H',True,False)]:
            c=shots(marginal(dj_state(Oracle(vals),1,px,fh),1),1024,rng);rows.append([case,''.join(map(str,vals)),mode,*map(int,c),kind(vals)])
    save('task1_ablation.csv',['case','truth','mode','count_0','count_1','true_type'],rows)
    for case in list(CASES)+rng.integers(1,5,100).tolist():assert deutsch_decide(Oracle(CASES[case]),rng)==kind(CASES[case])
    logs.append('Task 1: all four cases state and reduced density; 104/104 black-box tests passed.')
    # Task 2
    rows=[]
    for i in range(8):
        o=dj_function(3,rng);v=read_truth(o);ans,c=dj_decide(o,3,rng);assert ans==kind(v);rows.append([i+1,''.join(map(str,v)),str(dict((format(j,'03b'),int(x)) for j,x in enumerate(c) if x)),ans,kind(v),'PASS'])
    save('task2_random.csv',['run','truth','counts','answer','true_type','status'],rows)
    tests=[]
    for n in (2,3,4):
        for t in ('constant','balanced'):
            for i in range(50):
                v=np.zeros(2**n,dtype=int)
                if t=='constant':v[:]=rng.integers(2)
                else:v[rng.choice(len(v),len(v)//2,replace=False)]=1
                o=dj_from_truth_table(v);assert read_truth(o)==v.tolist();ans,c=dj_decide(o,n,rng);assert ans==t;tests.append([n,t,i+1,''.join(map(str,v)),ans,'PASS'])
    save('task2_tests.csv',['n','type','run','truth','answer','status'],tests)
    rows=[]
    for ones in (1,2,3):
        v=[1]*ones+[0]*(8-ones);p=marginal(dj_state(Oracle(v),3),3);theory=((8-2*ones)/8)**2;assert np.isclose(p[0],theory);c=shots(p,20000,rng);rows.append([ones,theory,int(c[0]),c[0]/20000])
    save('task2_nonpromise.csv',['ones','theory','count_zero','experimental'],rows)
    chart('01_nonpromise.png',[1,2,3],[('Теория',[r[1] for r in rows]),('20 000 измерений',[r[3] for r in rows])],'Число единиц в таблице','P(000)')
    rows=[]; trials=50000; err=np.mean([len(set(rng.choice(8,3,replace=False)>=4))==1 for _ in range(trials)]);summary['mc']=[trials,float(err),error(3,3)]
    for n in range(2,8):
        o=dj_function(n,rng);v=read_truth(o);ans,_=dj_decide(o,n,rng);assert ans==kind(v);q=next(q for q in range(1,2**n+1) if error(n,q)<=.01);
        # Logical depth of an explicit truth-table circuit, treating MCX as one gate.
        levels=[1]*(n+1);levels[n]=2
        for j,b in enumerate(v):
            if not b:continue
            zeros=[i for i in range(n) if not j&(1<<i)]
            for i in zeros:levels[i]+=1
            levels=[max(levels)+1]*(n+1)
            for i in zeros:levels[i]+=1
        for i in range(n):levels[i]+=2 # final H and measurement
        rows.append([n,n+1,2**(n-1)+1,q,error(n,q),1,ans,max(levels),''.join(map(str,v))])
    save('task2_queries.csv',['n','qubits','deterministic','probabilistic','error','quantum','answer','logical_depth','truth'],rows)
    chart('02_queries.png',[r[0] for r in rows],[('Детерминированный',[r[2] for r in rows]),('Вероятностный',[r[3] for r in rows]),('Квантовый',[1]*6)],'n','Число запросов')
    logs.append('Task 2: 8/8 random oracles, 300/300 truth-table checks; 6/6 sizes passed.')
    # Tasks 3–4
    N=55; a=6; n=ceil(log2(N));r=order_classical(N,a);assert gcd(N,a)==1 and r==10
    pq=factors_from_order(N,a,r);assert pq==(5,11)
    summary['shor']={'N':N,'a':a,'n':n,'r':r,'factors':list(pq)}
    allrows=[]; precision=[]
    for a0 in (a,):
        r=order_classical(N,a0);p0=sum(gcd(k,r)==1 for k in range(1,r+1))/r
        for m in (n+1,2*n-1,2*n):
            rows,rate,p=order_run(N,a0,m,2000,SEED+a0+m);accepted=sum(p[y] for y in range(len(p)) if (rr:=Fraction(y,2**m).limit_denominator(N).denominator)>1 and pow(a0,rr,N)==1)
            allrows.extend([[a0,m,*row] for row in rows]);precision.append([a0,m,2000,rate,p0,accepted,1.96*np.sqrt(p0*(1-p0)/2000)])
            if m==2*n:
                fig,ax=plt.subplots(figsize=(8,3.8));ys=np.arange(len(p));ax.plot(ys,p,lw=1);ax.set(xlabel='y',ylabel='P(y)',title=f'N=55, a={a0}, m={m}');ax.grid(alpha=.25);fig.tight_layout();fig.savefig(G/f'03_shor_a{a0}.png',dpi=180);plt.close(fig)
    save('task3_measurements.csv',['a','m','y','count','theta','fraction','r_candidate','accepted'],allrows)
    save('task3_precision.csv',['a','m','shots','rate','phi_over_r','exact_accepted','ci_halfwidth'],precision)
    repeats=[]
    for a0 in (a,):
        r=order_classical(N,a0);p0=sum(gcd(k,r)==1 for k in range(1,r+1))/r;rates=[];first=[]
        for i in range(5):
            seed=SEED+100*i+a0;s=shor_state(N,a0,2*n);p=(abs(s)**2).sum(axis=1);ys=np.random.default_rng(seed).choice(len(p),1024,p=p/p.sum()); ok=[(d:=Fraction(int(y),2**(2*n)).limit_denominator(N).denominator)>1 and pow(a0,d,N)==1 for y in ys];rates.append(float(np.mean(ok)));first.append(next((j+1 for j,v in enumerate(ok) if v),None));repeats.append([a0,seed,1024,rates[-1],first[-1]])
        summary[f'repeat_{a0}']={'mean':float(np.mean(rates)),'sd':float(np.std(rates,ddof=1)),'theory':p0,'T99':ceil(log(.01)/log(1-p0)),'first':first}
    save('task4_repeats.csv',['a','seed','shots','rate','first_success'],repeats)
    chart('04_precision.png',[n+1,2*n-1,2*n],[(f'a={a0}',[r[3] for r in precision if r[0]==a0]) for a0 in (a,)],'m','Доля принятых измерений')
    logs.append('Tasks 3–4: unitary permutations verified, full joint state normalized, sampling and continued fractions completed.')
    # Task 6
    result=shor_factor(55,[6]);assert result==(5,11,6,1) and result[0]*result[1]==55 and set(result[:2])==set(factorint(55));summary['factor']=list(result);logs.append('Task 6: factorization 55 = 5 × 11; independent SymPy check PASS.')
    (R/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');(R/'run_log.txt').write_text('\n'.join(logs)+'\nALL OFFLINE CHECKS PASSED\n',encoding='utf-8');print('\n'.join(logs))
if __name__=='__main__':main()
