"""ばらつきの中で、持ち方と動かし方（開き・押す力・閉じる速さなど）を一緒に育てる。世代ごとに現実を引き直すので、特定の条件だけに合わせ込めない。
  python evolve_real.py 種 世代 1粒の秒 候補.pkl[,..] [ばらつきの大きさ]"""
from fast import *
sd, G, T = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); LEV = float(sys.argv[5]) if len(sys.argv) > 5 else 1.
rng = np.random.default_rng(sd); par = []
for f in sys.argv[4].split(","):
    f, _, ix = f.partition(":"); B = pickle.load(open(f, "rb")); ix = [int(x) for x in ix.split("+")] if ix else range(min(len(B), 14))
    for i in ix: b = B[i]; par.append((b[1], b[2] if len(b) > 2 and isinstance(b[2], dict) and "gap_open" in b[2] else dict(CTL, regrasp=0)))
par = [(c, {**CTL, 'regrasp': 0, **{a: v for a, v in k.items() if a != 'retry'}, 'T': T, 'wang': .03, 'wrot': .02, 'omax': 2.5}) for c, k in par]   # わざと角度の合わない豆も取らせる
RNG = dict(gap_open=(10, 19, 1.), press=(.5, 2.2, .15), squeeze=(.5, 2., .15), creep=(.3, 1.6, .15), adapt=(.002, .02, .003), settle=(0, .3, .04), omax=(1.5, 5, .4))
def mutk(k, s):
    k = dict(k)
    for a, (lo, hi, sg) in RNG.items():
        if rng.random() < .4: k[a] = float(np.clip(k[a] + rng.normal(0, sg * s), lo, hi))
    return k
def fit(o, secs, T): return o[:, :, 1].mean(1) / ((secs - 4.5) / T) * .6 + (o[:, :, 0].mean(1) / secs) * .5 + (o[:, :, 0] >= secs - .1).mean(1) * .3 - .01 * np.median(o[:, :, 7], 1)
rc = {}
def reach_ok(c):
    key = (np.round(c["Rt"], 2).tobytes(), np.round(c["rear"], 3).tobytes(), round(c["tilt"]))
    if key not in rc:
        try: h1, h2, P = plan_reach(c); rc[key] = (len(h1), len(h2), len(P))
        except Exception: rc[key] = (0, 0, 0)
    return rc[key]
elite = []; t0 = time.time()
for g in range(G):
    s = (1., .8, .6, .5, .4)[min(4, g // 2)]; pool = [(c, k) for _, c, k, *_ in elite] or par; C1 = list(pool[:16])
    while len(C1) < 96: c, k = pool[int(len(pool) * rng.random() ** 1.6)]; C1.append((mutate2(c, rng, s) if rng.random() < .85 else c, mutk(k, s)))
    def ev(X, n, secs): RL = [real(rng, LEV) for _ in range(n)]; return run_batch([c for c, _ in X for _ in range(n)], [k for _, k in X for _ in range(n)], RL * len(X), list(rng.integers(1, 2**40, n)) * len(X), secs).reshape(len(X), n, 10)
    o = ev(C1, 4, 50.); f = fit(o, 50., T); X = [C1[i] for i in np.argsort(-f)[:18]]; o = ev(X, 10, 150.); f = fit(o, 150., T); L = []
    for i in np.argsort(-f)[:14]:
        r = reach_ok(X[i][0]); pen = 0 if r[0] >= 3 and r[1] >= 2 and r[2] else .25 if r[0] and r[1] and r[2] else .8; L.append((f[i] - pen, *X[i], o[i], r))
    # 前の世代の上位は点を少し残して混ぜる（運のよい1回だけで残らないように）
    elite = sorted(L + [(e[0] * .97 - .01, *e[1:]) for e in elite], key=lambda x: -x[0])[:14]; b = elite[0]; pickle.dump([(-e[0], e[1], e[2], e[3], e[4]) for e in elite], open(f"out/evr_{sd}.pkl", "wb"))
    print(f"世代{g} {time.time()-t0:.0f}s 最良 {b[0]:.2f} 上位の平均 {np.mean([e[0] for e in elite]):.2f} もった {np.mean(b[3][:,0]>149)*100:.0f}% 粒 {b[3][:,1].mean():.1f}/{(150-4.5)/T:.0f} 空 {b[3][:,2].mean():.1f} 落 {b[3][:,3].mean():.1f} ずれ {np.median(b[3][:,7]):.1f} 届く {b[4]}", {k: round(b[2][k], 3) for k in RNG}, b[1]["st"], f"傾き{b[1]['tilt']:.0f}", flush=True)
