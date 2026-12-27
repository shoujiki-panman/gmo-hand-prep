"""残った持ち方を少しずつ変えて、開け閉めしてもずれにくい・腕が届く持ち方へ育てる。"""
from grasp import *
from ik import ik, START, START35, LO, HI
def settled(c, q, hold):
    """落ち着いた状態を、次の候補の出発点にする"""
    tip, O, gap, Rh, cdir = tool_in_hand(q); u = tip - O; Rt = frame(u, cdir if gap > 1 else c["Rt"][:, 1]); n = dict(c); n["rear"] = O; n["Rt"] = Rt; n["q"] = np.array(q[QM], float).clip(0, 1.5); return n
def mutate(c, rng, s=1.0):
    n = dict(c); n["q"] = (c["q"] + rng.normal(0, .05 * s, 6)).clip(0, [1.5, 1.04, 1.45, 1.45, 1.45, 1.45])
    ax = rng.normal(0, 1, 3); ax /= np.linalg.norm(ax); n["Rt"] = cp.rot(ax, np.radians(rng.normal(0, 5 * s))) @ c["Rt"]; n["rear"] = c["rear"] + rng.normal(0, .003 * s, 3)
    if rng.random() < .15: n["k"] = float(rng.choice([.3, .6, 1.2]))
    for a, sd, lo, hi in (("dt", .03, 0, .3), ("df", .03, 0, .3), ("sqf", .06, .02, .6), ("sqt", .05, -.1, .4)): n[a] = float(np.clip(c[a] + rng.normal(0, sd * s), lo, hi))
    if rng.random() < .1:
        i = rng.choice([j for j in range(1, 5) if j not in c["S"]] or [4]); n["q"][i + 1] = rng.choice([0., 1.3])
    return n
rng_ik = np.random.default_rng(0)
def reach(c, heads=(-60, -30, 0, 30, 60)):
    """皿1で使える向き（度）と、皿2に届くか"""
    good = []; ok2 = False
    for pl in (0, 1):
        for h in heads:
            if pl == 1 and ok2: break
            R = world_R(c["Rt"], c["sg"], np.radians(h)); tip = c["rear"] + TW["L"] * c["Rt"][:, 0]; allok = True
            for off, z in (((0, 0), .004), ((.04, 0), .004), ((-.04, 0), .04)):
                p = np.array([PLATES[pl][0] + off[0], PLATES[pl][1] + off[1], TOP + z]) - R @ tip; b = 9e9
                for k in range(5):
                    q0 = (START, START35)[k] if k < 2 else np.clip(START + rng_ik.normal(0, .7, 7), LO, HI); _, e, a = ik(p, R, q0, 60); b = min(b, e + a)
                    if b < 1: break
                if b >= 1: allok = False; break
            if allok:
                if pl == 0: good.append(h)
                else: ok2 = True
    return good, ok2
def cost(s):
    if not s["held"]: return 1e3
    return s["drift_o"] + s["drift_c"] + 1.5 * s["shake"] + .5 * max(s["side"] - 2, 0) + 2 * max(s["gap_c"] - 1, 0) + 1.5 * max(12 - s["gap_o"], 0) + .3 * max(s["gap_o"] - 20, 0)
def score2(C, rec, n):
    out = score(C, rec, n, True)
    for w, s in enumerate(out):
        if s["held"]:
            r = {k: tool_in_hand(v[w]) for k, v in rec.items()}; s["drift_o"] = np.linalg.norm(r[f"o{n-1}"][0] - r["o1"][0]) * 1000; s["drift_c"] = np.linalg.norm(r[f"c{n-1}"][0] - r["c1"][0]) * 1000
    return out
if __name__ == "__main__":
    seed, src, G = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(seed + 100); N = 256; NC = 5
    P = []
    for f in src.split(","): P += [(cost(s), c, None) for c, s, h in pickle.load(open(f, "rb"))]
    P.sort(key=lambda x: x[0]); par = [p[1] for p in P[:24]]; best = []; t0 = time.time()
    for g in range(G):
        C = [par[i % len(par)] if i < len(par) and g else mutate(par[int(len(par) * rng.random() ** 1.7)], rng, 1.0 if g < G // 2 else .6) for i in range(N)]
        _, rec, hold = run(C, T_cyc=.35, ncyc=NC); S = score2(C, rec, NC); o = np.argsort([cost(s) for s in S]); new = []
        for i in o[:40]:
            if not S[i]["held"]: break
            n = settled(C[i], rec[f"o{NC-1}"][i], hold[i]); co = cost(S[i]); fam = tuple(np.round(n["Rt"][:, 0], 0)) + (n["st"],)
            if len(new) < 14 or g == G - 1: rh, r2 = reach(n); co += 6 * max(0, 3 - len(rh)) + (0 if r2 else 25); S[i].update(heads=rh, plate2=r2)
            new.append((co, n, S[i]))
        best = sorted(best + new, key=lambda x: x[0])[:60]; par = [b[1] for b in best[:24]]; pickle.dump(best, open(f"out/evo_{seed}.pkl", "wb"))
        b = best[0]; print(f"世代{g} 残った {sum(s['held'] for s in S)}/{N}  最良 {b[0]:.1f}", {k: (round(float(v), 2) if not isinstance(v, (list, bool)) else v) for k, v in b[2].items()}, b[1]["st"], "k", b[1]["k"], f"{time.time()-t0:.0f}s", flush=True)
