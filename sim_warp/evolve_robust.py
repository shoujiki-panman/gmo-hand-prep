"""長く続けてもずれない持ち方へ育てる（10回の開け閉めでの、ずれの進み方を点数にする）。"""
from evolve import *
NC2, TC = 10, .30
PUSH = 0.25     # 開け閉めの間に、先端を突く力（N）。豆や皿に触れたときのぶん
def score3(C, rec):
    out = []
    for w, c in enumerate(C):
        try:
            r = {k: tool_in_hand(v[w]) for k, v in rec.items()}; f = lambda a, b: np.linalg.norm(r[a][0] - r[b][0]) * 1000
            z = lambda k: r[k][4]
            tw_ = np.degrees(np.arccos(np.clip(z("o9") @ z("o2"), -1, 1)))
            s = dict(e0=np.linalg.norm(r["rel"][0] - c["rear"] - TW["L"] * c["Rt"][:, 0]) * 1000, d_o=f("o9", "o2"), d_c=f("c9", "c2"), first=f("o2", "rel"), turn=float(tw_), shake=f("sh", "o9"), gap_o=min(r["o2"][2], r["o9"][2]), gap_c=max(r["c2"][2], r["c9"][2]), side=f("c9", "o9"))
            s["held"] = bool(np.isfinite(list(s.values())).all() and s["e0"] < 80 and s["d_o"] < 20 and s["d_c"] < 20 and s["shake"] < 15)
        except Exception: s = dict(held=False)
        out.append(s)
    return out
def cost3(s):
    if not s["held"]: return 1e3
    return 3 * (s["d_o"] + s["d_c"]) + .3 * s["turn"] + 1.5 * s["shake"] + .3 * s["first"] + .3 * max(s["side"] - 4, 0) + 2 * max(s["gap_c"] - 3, 0) + 2 * abs(s["gap_o"] - 14)
if __name__ == "__main__":
    seed, src, G = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(seed + 500); N = 256; P = []
    for f in src.split(","): P += pickle.load(open(f, "rb"))
    P.sort(key=lambda x: x[0]); par = [p[1] for p in P[:40]]; best = []; t0 = time.time()
    for g in range(G):
        C = [par[i] if i < len(par) and g == 0 else mutate(par[int(len(par) * rng.random() ** 1.6)], rng, (1.0, .8, .6, .5)[min(3, g // 2)]) for i in range(N)]
        for c in C:
            if rng.random() < .08: c["k"] = float(rng.choice([.6, 1.2, 2.0]))
            if rng.random() < .06 and len(c["S"]) == 2: c["S"], c["st"] = (1, 2, 3), "3"; c["q"][4] = c["q"][3] + rng.normal(0, .1)
        _, rec, hold = run(C, T_cyc=TC, ncyc=NC2, push=PUSH * (.6 if g < 2 else 1.0 if g < 5 else 1.4), pseed=g); S = score3(C, rec); o = np.argsort([cost3(s) for s in S]); new = []
        for j, i in enumerate(o[:40]):
            if not S[i]["held"]: break
            n = settled(C[i], rec["o9"][i], hold[i]); co = cost3(S[i])
            if j < 14: rh, r2 = reach(n); co += 4 * max(0, 3 - len(rh)) + (0 if r2 else 25); S[i].update(heads=rh, plate2=r2)
            else: co += 10
            new.append((co, n, S[i], C[i]))
        best = sorted([(b[0] * 1.35 + 1, *b[1:]) for b in best] + new, key=lambda x: x[0])[:60]; par = [b[1] for b in best[:16]] + [b[3] for b in best[:12]]; pickle.dump(best, open(f"out/evq_{seed}.pkl", "wb"))
        b = best[0]; print(f"世代{g} 残った {sum(s['held'] for s in S)}/{N}  最良 {b[0]:.1f}", {k: (round(float(v), 2) if not isinstance(v, (list, bool)) else v) for k, v in b[2].items()}, b[1]["st"], "k", b[1]["k"], f"{time.time()-t0:.0f}s", flush=True)
