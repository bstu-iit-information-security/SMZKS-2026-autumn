from pathlib import Path
from itertools import product,combinations
import numpy as np, math,csv,json,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; FIG=ROOT/'figures'; OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
class Circuit:
 def __init__(self,n,ops=()):self.n=n;self.ops=list(ops)
 def add(self,g,*q):self.ops.append((g,q));return self
 def x(self,q):self.add('x',q)
 def cx(self,a,b):self.add('cx',a,b)
 def ccx(self,a,b,t):self.add('ccx',a,b,t)
 def extend(self,c):self.ops+=c.ops;return self
 def inverse(self):return Circuit(self.n,reversed(self.ops))
 def stats(self):
  d=[0]*self.n
  for g,q in self.ops:
   m=max(d[i] for i in q)+1
   for i in q:d[i]=m
  return [self.n,sum(g=='cx' for g,q in self.ops),sum(g=='ccx' for g,q in self.ops),max(d)]
 def qiskit(self):
  from qiskit import QuantumCircuit
  c=QuantumCircuit(self.n)
  for g,q in self.ops:
   if g=='mcz':c.h(q[-1]);c.mcx(list(q[:-1]),q[-1]);c.h(q[-1])
   else:getattr(c,g)(*q)
  return c
 def decompose(self):
  c=Circuit(self.n)
  for g,q in self.ops:
   if g in ('ccx','mcz'):
    if g=='ccx':c.add('h',q[-1])
    for k in range(1,len(q)+1):
     for sub in combinations(q,k):
      t=sub[-1]
      for a in sub[:-1]:c.cx(a,t)
      c.add('p'+str(np.pi*(-1)**(k-1)/2**(len(q)-1)),t)
      for a in reversed(sub[:-1]):c.cx(a,t)
    if g=='ccx':c.add('h',q[-1])
   else:c.add(g,*q)
  return c

def basis(n,i=0):s=np.zeros(2**n,complex);s[i]=1;return s
def apply(s,g,q):
 ix=np.arange(s.shape[-1]);b=1<<q[-1]
 if g in ('x','cx','ccx'):
  m=sum(1<<j for j in q[:-1]);i=ix[(ix&m)==m];s[...,i]=s[...,i^b].copy()
 elif g=='mcz':
  m=sum(1<<j for j in q);s[...,(ix&m)==m]*=-1
 elif g=='z':s[...,ix[(ix&b)!=0]]*=-1
 elif g.startswith('p'):s[...,ix[(ix&b)!=0]]*=np.exp(1j*float(g[1:]))
 else:
  lo=ix[(ix&b)==0];hi=lo|b;a=s[...,lo].copy();v=s[...,hi].copy()
  if g=='h':s[...,lo]=(a+v)/np.sqrt(2);s[...,hi]=(a-v)/np.sqrt(2)
  elif g=='y':s[...,lo]=-1j*v;s[...,hi]=1j*a
  else:raise ValueError(g)
def state(c,i=0):
 s=basis(c.n,i)
 for g,q in c.ops:apply(s,g,q)
 return s
def idx(v):return sum(int(b)<<i for i,b in enumerate(v))
def bits(x,n):return [(x>>i)&1 for i in range(n)]
def NOT(c,a,t):c.x(t);c.cx(a,t)
def AND(c,a,b,t):c.ccx(a,b,t)
def OR(c,a,b,t):c.cx(a,t);c.cx(b,t);c.ccx(a,b,t)
def XOR(c,a,b,t):c.cx(a,t);c.cx(b,t)
def NAND(c,a,b,t):c.x(t);AND(c,a,b,t)
def NOR(c,a,b,t):c.x(t);OR(c,a,b,t)
def MAJ(c,a,b,x,t):c.ccx(a,b,t);c.ccx(a,x,t);c.ccx(b,x,t)
def full(c,a,b,x,s,t):XOR(c,a,b,s);c.cx(x,s);MAJ(c,a,b,x,t)
def direct():c=Circuit(5);full(c,0,1,2,3,4);return c
def halves():
 c=Circuit(8);XOR(c,0,1,5);AND(c,0,1,6);XOR(c,5,2,3);AND(c,5,2,7);OR(c,6,7,4);return c
def ripple(n):
 c=Circuit(4*n+1)
 for i in range(n):full(c,i,n+i,3*n+i,2*n+i,3*n+i+1)
 return c
def classical(a,b,c,d,e):return int((a+b+c>=2) ^ (c+d+e>=2))
def fblock(opt):
 c=Circuit(7 if opt else 9)
 MAJ(c,0,1,2,6)
 if not opt:MAJ(c,2,3,4,7);XOR(c,6,7,8)
 return c
def f_circuit(opt):
 b=fblock(opt);c=Circuit(b.n).extend(b)
 if opt:
  c.cx(6,5);c.extend(b.inverse());a=Circuit(7);MAJ(a,2,3,4,6);c.extend(a);c.cx(6,5);return c.extend(a.inverse())
 c.cx(8,5);return c.extend(b.inverse())
def f_qiskit(opt):
 from qiskit import QuantumCircuit
 b=fblock(opt).qiskit();c=QuantumCircuit(b.num_qubits);c.compose(b,inplace=True)
 if opt:
  c.cx(6,5);c.compose(b.inverse(),inplace=True);a=Circuit(7);MAJ(a,2,3,4,6);a=a.qiskit();c.compose(a,inplace=True);c.cx(6,5);c.compose(a.inverse(),inplace=True)
 else:c.cx(8,5);c.compose(b.inverse(),inplace=True)
 return c
def prepare(c,v):
 t=Circuit(c.n)
 for i,b in enumerate(v):
  if b:t.x(i)
 return t.extend(c)
def build_oracle(n,marked):
 assert len(marked)==n and set(marked)<=set('01') and n>=2
 c=Circuit(n);z=[i for i,b in enumerate(reversed(marked)) if b=='0']
 for i in z:c.x(i)
 c.add('mcz',*range(n))
 for i in z:c.x(i)
 return c
def build_diffuser(n):
 c=Circuit(n)
 for i in range(n):c.add('h',i)
 for i in range(n):c.x(i)
 c.add('mcz',*range(n))
 for i in range(n):c.x(i)
 for i in range(n):c.add('h',i)
 return c
def grover(n,marked,k):
 if isinstance(marked,str):marked=[marked]
 c=Circuit(n)
 for i in range(n):c.add('h',i)
 for _ in range(k):
  for w in marked:c.extend(build_oracle(n,w))
  c.extend(build_diffuser(n))
 return c
def theory(n,m,k):return np.sin((2*k+1)*np.arcsin(np.sqrt(m/2**n)))**2
def peak(p):return next((i for i in range(len(p)-1) if (i==0 or p[i]>=p[i-1]-1e-12) and p[i]>=p[i+1]-1e-12),len(p)-1)
def exact(c,i=0):
 if BACKEND=='numpy':return state(c,i)
 from qiskit.quantum_info import Statevector
 return Statevector.from_int(i,2**c.n).evolve(c.qiskit()).data
def curve(n,w):
 if isinstance(w,str):w=[w]
 return np.array([np.clip(np.sum(abs(exact(grover(n,w,k))[[int(x,2) for x in w]])**2),0,1) for k in range(16)])
def sample(p,shots,seed):return np.random.default_rng(seed).binomial(shots,p)/shots

def grover_samples(n,w,p,shots,seed):
 if BACKEND=='numpy':return sample(p,shots,seed)
 return np.array([measure(grover(n,w,k),0,shots,int(seed+k)).get(int(w,2),0)/shots for k in range(16)])
def measure(c,i,shots,seed,custom=None):
 if BACKEND=='qiskit':
  from qiskit import QuantumCircuit,transpile
  from qiskit_aer import AerSimulator
  q=QuantumCircuit(c.n)
  for j,b in enumerate(bits(i,c.n)):
   if b:q.x(j)
  q.compose(custom if custom is not None else c.qiskit(),inplace=True);q.measure_all();sim=AerSimulator();counts=sim.run(transpile(q,sim),shots=shots,seed_simulator=seed).result().get_counts();return {int(k,2):v for k,v in counts.items()}
 p=abs(exact(c,i))**2;p/=p.sum();return {j:int(v) for j,v in enumerate(np.random.default_rng(seed).multinomial(shots,p)) if v}
def noise(c,indices,p1,p2,shots,seed):
 if BACKEND=='qiskit':
  from qiskit import transpile
  from qiskit_aer import AerSimulator
  from qiskit_aer.noise import NoiseModel,depolarizing_error
  model=NoiseModel()
  if p1:model.add_all_qubit_quantum_error(depolarizing_error(p1,1),['u'])
  if p2:model.add_all_qubit_quantum_error(depolarizing_error(p2,2),['cx'])
  q=c.qiskit();q.measure_all();q=transpile(q,basis_gates=['u','cx'],optimization_level=0);sim=AerSimulator(noise_model=model);counts=sim.run(q,shots=shots,seed_simulator=seed).result().get_counts();return sum(v for k,v in counts.items() if int(k,2) in indices)/shots
 rng=np.random.default_rng(seed);s=np.tile(basis(c.n),(shots,1))
 for g,q in c.decompose().ops:
  apply(s,g,q);p=p2 if len(q)==2 else p1
  if not p:continue
  rows=np.flatnonzero(rng.random(shots)<p);paulis=rng.integers(0,4,(len(rows),len(q)))
  for j,t in enumerate(q):
   for i,name in enumerate(('i','x','y','z')):
    if i==0:continue
    r=rows[paulis[:,j]==i]
    if len(r):v=s[r].copy();apply(v,name,(t,));s[r]=v
 p=np.clip(np.sum(abs(s[:,indices])**2,axis=1),0,1);return float(np.mean(rng.random(shots)<p))
def csvout(name,h,rows):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(h.split(','));w.writerows(rows)
def chart(name,title,xl,yl,series):
 fig,ax=plt.subplots(figsize=(8,4))
 for label,x,y in series:ax.plot(x,y,'o-',ms=3,label=label)
 ax.set(title=title,xlabel=xl,ylabel=yl);ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/name,dpi=180);plt.close(fig)
BACKEND='numpy'
def run(backend='numpy',shots=128):
 global BACKEND;BACKEND=backend;S={'backend':backend,'noise_shots':shots};K=np.arange(16);rng=np.random.default_rng(202612)
 rows=[];metrics=[]
 for name,c in [('direct',direct()),('halves',halves())]:
  metrics.append([name,*c.stats()])
  for v in product(range(2),repeat=3):
   counts=measure(c,idx(v),1024,100+idx(v));assert len(counts)==1;got=bits(next(iter(counts)),c.n);s,t=sum(v)%2,sum(v)//2;assert got[:3]==list(v) and got[3:5]==[s,t];rows.append([name,*v,s,t,*got[3:5],1024,'PASS'])
 csvout('task1_full.csv','circuit,A,B,X,S_expected,C_expected,S,C,shots,status',rows);S['state']=format(int(np.argmax(abs(exact(direct(),5)))),'05b');S['counts']=measure(direct(),5,1024,2026);pairs=[]
 for n in (2,3,4):
  c=ripple(n);metrics.append([f'ripple_{n}',*c.stats()])
  for a,b in product(range(2**n),repeat=2):
   v=bits(a,n)+bits(b,n)+[0]*(2*n+1)
   for g,q in c.ops:v[q[-1]]^=int(all(v[i] for i in q[:-1]))
   got=idx(v[2*n:3*n]+[v[4*n]]);assert got==a+b;pairs.append([n,a,b,got,'PASS'])
 csvout('task1_ripple.csv','n,a,b,sum,status',pairs);S['adder_metrics']=metrics;S['ripple_checks']=len(pairs);chart('01_depth.png','Глубина сумматора','Разрядность','Глубина',[('Глубина',[2,3,4],[m[-1] for m in metrics[2:]])]);print('Task 1 PASS',flush=True)
 rows=[];metrics=[]
 for opt in (False,True):
  c=f_circuit(opt);name='optimized' if opt else 'basic';metrics.append([name,*c.stats(),sum(g=='cx' for g,q in c.decompose().ops)])
  for v in product(range(2),repeat=5):
   f=classical(*v);i=idx(v);counts=measure(c,i,100,300+i,f_qiskit(opt) if backend=='qiskit' else None);assert counts=={i|(f<<5):100};rows.append([name,*v,f,(next(iter(counts))>>5)&1,0,100,'PASS'])
 csvout('task2_truth.csv','circuit,A,B,C,D,E,F_classical,F_measured,ancilla_nonzero,shots,status',rows);S['function_metrics']=metrics;print('Task 2 PASS',flush=True)
 for c in [Circuit(3).add('ccx',0,1,2),Circuit(5).add('mcz',0,1,2,3,4)]:
  for i in range(2**c.n):assert np.allclose(state(c,i),state(c.decompose(),i))
 p2s=[0,.001,.005,.01,.02];rows=[];series=[]
 for opt in (False,True):
  c=f_circuit(opt);name='optimized' if opt else 'basic';vs=[]
  for j,p in enumerate(p2s):
   vals=[]
   for i,v in enumerate(product(range(2),repeat=5)):
    f=classical(*v);inds=[x for x in range(2**c.n) if (x>>5)&1==f];a=noise(prepare(c,v),inds,.001,p,shots,1000+int(opt)*1000+j*32+i);vals.append(a);rows.append([name,p,*v,a])
   vs.append(float(np.mean(vals)))
  S['noise_'+name]=vs;series.append((name,p2s,vs))
 csvout('task3_noise.csv','circuit,p2,A,B,C,D,E,success',rows);chart('02_noise.png','Логическая схема: влияние шума','p₂','Доля верных ответов',series);print('Task 3 PASS',flush=True)
 checks=0
 for n in (2,3,4,5):
  for w in range(2**n):
   c=build_oracle(n,format(w,f'0{n}b'))
   for i in range(2**n):assert np.allclose(exact(c,i),basis(n,i)*(-1 if i==w else 1));checks+=1
  d=build_diffuser(n);mat=np.column_stack([exact(d,i) for i in range(2**n)]);assert np.allclose(mat,np.eye(2**n)-2/2**n)
 p=curve(3,'101');assert np.allclose(p,theory(3,1,K));S['oracle_checks']=checks;S['grover_n3']=p[1:3].tolist();print('Task 4 PASS',flush=True)
 p=curve(7,'1010011');th=theory(7,1,K);assert np.allclose(p,th);e=grover_samples(7,'1010011',p,1024,202612);best=peak(p);S['task5']=[best,int(np.argmax(e)),float(p[best]),float(p[best+1])];csvout('task5_curve.csv','k,exact,experimental,theory',zip(K,p,e,th));chart('03_grover.png','Гровер: N=128, w=1010011','Итерации','Вероятность',[('Точная',K,p),('1024 shots',K,e),('Теория',K,th)])
 rows=[];fractions=[]
 for nshots in (16,64,256,1024):
  count=0
  for seed in range(200,220):
   a=int(np.argmax(sample(p,nshots,seed)));count+=a==best;rows.append([nshots,seed,a,int(a==best)])
  fractions.append(count/20)
 S['repeats']=fractions;csvout('task5_repeats.csv','shots,seed,k,match',rows);chart('04_repeats.png','20 независимых повторов','Shots','Доля совпадений',[('Совпадение',[16,64,256,1024],fractions),('Порог',[16,64,256,1024],[.9]*4)]);print('Task 5 PASS',flush=True)
 rows=[];data=[];series=[]
 for m in (1,2,3,4,8,32,48):
  w=[format(int(x),'06b') for x in rng.choice(64,m,replace=False)];p=curve(6,w);assert np.allclose(p,theory(6,m,K));i=peak(p);j=int(np.argmax(np.round(p,12)));rows.append([m,math.floor(np.pi/4*np.sqrt(64/m)),i,float(p[i]),j,float(p[j]),' '.join(w)]);data.extend([m,k,float(v)] for k,v in zip(K,p));series.append((f'M={m}',K,p))
 csvout('task6_summary.csv','M,k_theory,k_first,P_first,k_global,P_global,marked',rows);csvout('task6_curves.csv','M,k,P',data);S['task6']=[r[:6] for r in rows];chart('05_multiple.png','Гровер: N=64','Итерации','Вероятность',series[:5]);chart('06_many.png','Большая доля решений','Итерации','Вероятность',series[5:]);print('Task 6 PASS',flush=True)
 groups=['01010 10101 11001 00110 11100 00011 10010 01101 10110 01001','001101 110010 101010 010101 111000 000111 100110 011001 110100 001011','0101010 1010101 1100110 0011001 1111000 0000111 1001011 0110100 1011010 0100101'];rows=[];data=[]
 for g,words in enumerate(groups):
  n=g+5;series=[]
  for j,w in enumerate(words.split()):
   v=g*10+j+1;p=curve(n,w);e=grover_samples(n,w,p,1024,2700+v);i=peak(p);rows.append([v,2**n,w,math.floor(np.pi/4*np.sqrt(2**n)),i,int(np.argmax(e)),float(p[i])]);data.extend([v,k,float(a),float(b)] for k,a,b in zip(K,p,e));series.append((str(v),K,e))
  chart(f'07_group_{n}.png',f'Варианты: N={2**n}','Итерации','Вероятность',[('Точная',K,p)]+series)
 csvout('task7_variants.csv','variant,N,marked,k_theory,k_exact,k_exp,P_first',rows);csvout('task7_curves.csv','variant,k,P_exact,P_exp',data);S['variant12']=rows[11];S['groups']=[[min(r[5] for r in rows if r[1]==N),max(r[5] for r in rows if r[1]==N)] for N in (32,64,128)]
 p=curve(5,'01010');series=[('Без шума',K,p)];rows=[]
 for j,p2 in enumerate((.005,.02)):
  v=[noise(grover(5,'01010',k),[10],0,p2,shots,30300+j*100+k) for k in K];rows.extend([p2,k,a] for k,a in zip(K,v));series.append((str(p2),K,v));S['grover_noise_'+str(p2)]=[int(np.argmax(v)),max(v)]
 csvout('task7_noise.csv','p2,k,P',rows);chart('08_grover_noise.png','Гровер: шум CX, вариант 1','Итерации','Вероятность',series);print('Task 7 PASS',flush=True)
 (OUT/'summary.json').write_text(json.dumps(S,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf-8');return S
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--backend',choices=['numpy','qiskit'],default='numpy');p.add_argument('--noise-shots',type=int,default=128);a=p.parse_args();run(a.backend,a.noise_shots)
