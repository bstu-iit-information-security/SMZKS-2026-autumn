import json, time, numpy as np
from qlib import *
t = time.time(); KMAX = 15; REPS = 100
reps = {}; sim = AerSimulator(); cache = {}
for n, w in ((5, '01010'), (6, '110010'), (7, '0101010')):
    N = 2 ** n; P = exact_curve(n, [w], KMAX); kex = int(np.argmax(P))
    srt = np.sort(P)[::-1]; second = int(np.argsort(P)[::-1][1])
    args = [int(np.argmax(sampled_curve(n, [w], KMAX, 1024, 5000 + s, sim, cache))) for s in range(REPS)]
    share = float(np.mean(np.array(args) == kex))
    reps[n] = dict(N=N, k_ex=kex, P_best=float(srt[0]), second_k=second, P_second=float(srt[1]), gap=float(srt[0] - srt[1]),
                   share=share, values={int(v): int(args.count(v)) for v in set(args)})
    print(n, reps[n], round(time.time() - t, 1))
json.dump(reps, open('results_t7b.json', 'w'), indent=1)
