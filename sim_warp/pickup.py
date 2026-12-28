"""机のピンセット置き（高さ2cm）に寝かせたピンセットを、手が自分でつかむ持ち方を探して育てる。仮止めは一切なし。
流れ：真上から下ろす → 閉じる → 持ち上げる → 先を下へ向ける → 開け閉め（先端を突きながら）→ 揺する。"""
from plan import *
from evolve import *
import grasp as gr, ik as ikm
NCY = int(os.environ.get("NCY", 6)); PUSHN = float(os.environ.get("PUSHN", .2))
MARG = np.radians(float(os.environ.get("MARG_DEG", 6))); ikm.LO, ikm.HI = LO + MARG, HI - MARG                     # 関節は限界の6度手前までしか使わない
REST_H, GAPT, W2 = float(os.environ.get("REST_H", .020)), GAP_OPEN, TW["w"]
RAIL = ((.007, .003), (.106, .003))                                           # 置き台2本：後ろの端からの位置・半分の厚み

RAIL_UP = (0., float(os.environ.get("RAIL_UP", 0.)))                       # 前の受けは、先が細いぶん高くして、水平に載るようにする
def pick_model(dt=.002, mu=PAD_MU):
    spec = mujoco.MjSpec(); o = spec.option; o.timestep, o.impratio, o.cone, o.integrator = dt, 50, mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtIntegrator.mjINT_EULER
    add_hand(spec, TW, mu); w = spec.worldbody; kw = dict(contype=2, conaffinity=12, friction=[.3, .003, .0003], solref=HARD_REF, solimp=HARD_IMP)
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .01], **kw)
    for k, (x, t) in enumerate(RAIL): w.add_geom(name=f"rail{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[t, .02, (REST_H + RAIL_UP[k]) / 2], pos=[x, 0, (REST_H + RAIL_UP[k]) / 2], **kw)
    return spec.compile()
PM = pick_model(); ES = PM.neq - 1
def pad_pt(i, frac):
    f = FING[i]; g = HM.geom(f"c_right_{f}_distal_link").id; b = DIST[i]; k = HM.geom_dataid[g]; v = HM.mesh_vert[HM.mesh_vertadr[k]:HM.mesh_vertadr[k] + HM.mesh_vertnum[k]]
    d0 = mujoco.MjData(HM); d0.qpos[3] = 1; mujoco.mj_forward(HM, d0); v = v @ d0.geom_xmat[g].reshape(3, 3).T + d0.geom_xpos[g]
    dv = np.array([0, 1, .1]) if f == "thumb" else np.array([.44, 0, .9]); n = np.array([.24, -.1, .96]) if f == "thumb" else np.array([.9, 0, -.44]); dv = dv / np.linalg.norm(dv); n /= np.linalg.norm(n)
    t = v @ dv; c = v.mean(0) + dv * (t.min() + frac * np.ptp(t) - v.mean(0) @ dv); near = v[abs(v @ dv - c @ dv) < .008]; c = c + n * (.9 * (near @ n).max() - c @ n); R = d0.xmat[b].reshape(3, 3); return R.T @ (c - d0.xpos[b]), R.T @ n
FR = np.linspace(.42, .90, 6); PADS = [[pad_pt(i, f) for f in FR] for i in range(5)]
def lows(c, q, sgW):
    fk(q); P = np.vstack([gr._d.geom_xpos[g] + v @ gr._d.geom_xmat[g].reshape(3, 3).T for _, v, g in HULL]); return ((P - c["rear"]) @ (c["Rt"][:, 2] * sgW)).min(), P
def opened(c):
    q = np.array(c["q"], float).copy(); q[1] = max(0, q[1] - .3)
    for i in c["S"]: q[i + 1] = max(0, q[i + 1] - .3)
    return q
def geom_ok(c, pick=.003, use=.014):
    for q in (c["q"], opened(c)):
        l, P = lows(c, q, c["sg"])
        if l + W2 < -REST_H + pick: return False                                # 置き台のある机に当たる
    R = world_R(c["Rt"], c["sg"], 0, c["tilt"]); tipz = (c["rear"] + TW["L"] * c["Rt"][:, 0]) @ R[2]; return (P @ R[2]).min() - tipz > use
def sample2(rng):
    while True:
        st = rng.choice(["2", "2", "3", "m"]); S = SETS[st]; f = rng.uniform(.1, 1.45); q = np.array([rng.uniform(.3, 1.52), rng.uniform(0, 1.0), *(f + rng.normal(0, .08, 4))]).clip(0, [1.5, 1.04, 1.45, 1.45, 1.45, 1.45]); fk(q); j, k = rng.integers(6), rng.integers(6)
        g_ = lambda i, j: (gr._d.xpos[DIST[i]] + gr._d.xmat[DIST[i]].reshape(3, 3) @ PADS[i][j][0], gr._d.xmat[DIST[i]].reshape(3, 3) @ PADS[i][j][1])
        T, nt = g_(0, j); X = [g_(i, k) for i in S]; Pf = np.mean([x[0] for x in X], 0); nf = np.mean([x[1] for x in X], 0); v = T - Pf; L = np.linalg.norm(v); c = v / L
        if not (.004 < L < .034) or nt @ -c < .5 or nf @ c < .5: continue
        a = np.cross(c, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(c, a); ph = rng.uniform(0, 2 * np.pi); u = np.cos(ph) * a + np.sin(ph) * b; s = rng.uniform(.03, .085); Rt = frame(u, c); wo = rng.uniform(-.003, .003); rear = (T + Pf) / 2 - s * Rt[:, 0] - wo * Rt[:, 2]
        for i in range(1, 5):
            if i not in S: q[i + 1] = rng.choice([0., .6, 1.3])
        C = dict(st=st, S=S, q=q, rear=rear, Rt=Rt, sg=int(rng.choice([1, -1])), s=s, k=1.2, dt=rng.uniform(0, .10), df=rng.uniform(.01, .12), sqf=rng.uniform(.06, .35), sqt=rng.uniform(0, .2), tilt=float(rng.uniform(55, 85)))
        if geom_ok(C): return C
def mutate2(c, rng, s):
    for _ in range(30):
        n = mutate(c, rng, s); n["k"] = 1.2 if rng.random() < .9 else float(rng.choice([.8, 1.2, 1.8])); n["tilt"] = float(np.clip(c["tilt"] + rng.normal(0, 5 * s), 50, 88))
        if geom_ok(n, .001, .012): return n
    return dict(c)
sm = lambda x: np.clip(x, 0, 1) ** 3 * (np.clip(x, 0, 1) * (np.clip(x, 0, 1) * 6 - 15) + 10)
def slerp(a, b, s): b = -b if a @ b < 0 else b; v = a * (1 - s) + b * s; return v / np.linalg.norm(v)

def run_pick(C, ncyc=6, T_cyc=.30, push=.2, pseed=0, noise=1.0, log=None, m=PM, dt=.002):
    nw = len(C); d = mujoco.MjData(m); M = mjw.put_model(m); D = mjw.put_data(m, d, nworld=nw, nconmax=60, njmax=300); js = expand(M, "jnt_stiffness", nw); rng = np.random.default_rng(1000 + pseed)
    q0 = np.zeros((nw, m.nq), np.float32); P0 = np.zeros((nw, 3)); P1 = np.zeros((nw, 3)); Q0 = np.zeros((nw, 4)); Q1 = np.zeros((nw, 4)); start = np.array([opened(c) for c in C]); O = np.array([0, 0, REST_H + W2 + 2e-4])
    for w, c in enumerate(C):
        R0 = world_R(c["Rt"], c["sg"], 0, 0); R1 = world_R(c["Rt"], c["sg"], 0, c["tilt"]); P0[w] = O - R0 @ c["rear"]; Q0[w] = quat_of_(R0); mid = c["rear"] + .06 * c["Rt"][:, 0]; P1[w] = np.array([.06, 0, .25]) - R1 @ mid; Q1[w] = quat_of_(R1)
        yaw = np.radians(rng.normal(0, 1.5)) * noise; T = np.column_stack([[1, 0, 0], [0, c["sg"], 0], [0, 0, c["sg"]]]).astype(float); T = cp.rot(np.array([0, 0, 1.]), yaw) @ T
        set_q(d, start[w]); d.qpos[:3] = P0[w] + [0, 0, .06]; d.qpos[3:7] = Q0[w]; d.qpos[QT:QT + 3] = O + np.r_[rng.normal(0, .001, 2) * noise, 0]; d.qpos[QT + 3:QT + 7] = quat_of_(T); d.qpos[QH] = 0; q0[w] = d.qpos; js[w, HK] = c["k"]
    M.jnt_stiffness = wp.array(js, dtype=float); D.qpos.assign(q0); D.qvel.zero_(); act = np.ones((nw, m.neq), bool); act[:, ES] = False; D.eq_active.assign(act)       # 仮止めは最初から無し
    use = np.array([[0, 1] + [i in c["S"] for i in (1, 2, 3, 4)] for c in C], bool); dp = np.array([[0, c["dt"]] + [c["df"]] * 4 for c in C]) * use; ds = np.array([[0, c["sqt"]] + [c["sqf"]] * 4 for c in C]) * use
    t0, t1, t2, t3, t4 = .55, .95, 1.35, 1.80, 2.55; Tend = t4 + 2 * T_cyc * ncyc + .8; n = int(Tend / dt); hold = None; go = np.zeros(nw); rec = {}; mp, mq = np.zeros((nw, 1, 3), np.float32), np.zeros((nw, 1, 4), np.float32); CT = np.zeros((nw, 6), np.float32)
    marks = {"rel": t4 - dt, "sh": Tend - 2 * dt}
    for k in range(ncyc): marks[f"c{k}"] = t4 + (2 * k + .95) * T_cyc; marks[f"o{k}"] = t4 + (2 * k + 1.95) * T_cyc
    mk = {int(v / dt): k for k, v in marks.items()}; XF = np.zeros((nw, m.nbody, 6), np.float32); bA = m.body("tw_A").id; PU = rng.normal(0, 1, (200, 3)); PU /= np.linalg.norm(PU, axis=1)[:, None]; PU[::3] = [0, 0, 1]
    for i in range(n):
        t = i * dt; q = D.qpos.numpy()
        for w in range(nw):
            if t < t3: mp[w, 0] = P0[w] + [0, 0, .06 * (1 - sm(t / t0 * 1.02)) + .10 * sm((t - t2) / (t3 - t2))]; mq[w, 0] = Q0[w]
            elif t < t4 + .01: s = sm((t - t3) / (t4 - t3 - .15)); mp[w, 0] = (P0[w] + [0, 0, .10]) * (1 - s) + P1[w] * s; mq[w, 0] = slerp(Q0[w], Q1[w], s)
            else: break
        if t > Tend - .8: x = (t - (Tend - .8)) / .8; e = .02 * np.sin(np.pi * x) ** 2; mp[:, 0] = P1; mp[:, 0, 0] += e * np.sin(5 * np.pi * x); mp[:, 0, 1] += e * np.cos(5 * np.pi * x)
        D.mocap_pos.assign(mp); D.mocap_quat.assign(mq); g_ = 0.
        if t < t0: tgt = start
        elif t < t1: r = start + (min((t - t0) / ((t1 - t0) * .8), 1) * .75) * use; tau = np.array([.5, .08, .08, .08, .08, .08]) / KP; tgt = np.where(use, np.minimum(r, q[:, QM] + tau), start)
        else:
            if hold is None: hold = np.where(use, q[:, QM], start)
            if t4 < t < Tend - .8: g_ = 1. if int((t - t4) / T_cyc) % 2 == 0 else 0.
            gap = 2 * TW["L"] * np.sin(np.clip(2 * ANG - q[:, QH], -.1, .4) / 2) * 1000; go = np.minimum(go + dt / .22, 1) if g_ else np.clip(go + dt * np.clip(.6 * (gap - GAPT), -3, 3), -.6, 1); tgt = hold + dp * min((t - t1) / .08, 1) + ds * go[:, None]
        CT[:] = tgt; D.ctrl.assign(CT)
        if push > 0 and i % 5 == 0:
            ph = (t - t4) / (T_cyc / 2)
            if 0 < ph and ph % 1 < .45: F = push * PU[int(ph) % 200]; w_, x_, y_, z_ = q[:, QT + 3:QT + 7].T; ux = np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_), 2 * (x_ * z_ - w_ * y_)], 1); XF[:, bA, :3] = F; XF[:, bA, 3:] = np.cross(q[:, QT:QT + 3] + ux * TW["L"] - D.xipos.numpy()[:, bA], F)
            else: XF[:, bA] = 0
            D.xfrc_applied.assign(XF)
        mjw.step(M, D)
        if i in mk: rec[mk[i]] = D.qpos.numpy().copy()
        if log is not None and i % 10 == 0: log.append(D.qpos.numpy().copy())
    return rec, hold
def score_p(C, rec, n):
    out = []; a, b = f"o{n-1}", f"c{n-1}"
    for w, c in enumerate(C):
        try:
            r = {k: tool_in_hand(v[w]) for k, v in rec.items()}; f = lambda i, j: float(np.linalg.norm(r[i][0] - r[j][0]) * 1000); off = float(np.linalg.norm(r["rel"][0] - c["rear"] - TW["L"] * c["Rt"][:, 0]) * 1000)
            tw_ = float(np.degrees(np.arccos(np.clip(r[a][4] @ r["o1"][4], -1, 1)))); s = dict(e0=off, d_o=f(a, "o1"), d_c=f(b, "c1"), first=f("o1", "rel"), turn=tw_, shake=f("sh", a), gap_o=float(min(r["o1"][2], r[a][2])), gap_c=float(max(r["c1"][2], r[b][2])), side=f(b, a)); up = float((rec["sh"][w][QT + 2]))
            s["held"] = bool(np.isfinite(list(s.values())).all() and off < 45 and s["d_o"] < 20 and s["d_c"] < 20 and s["shake"] < 15 and up > .12)
            s["lift"] = bool(rec["rel"][w][QT + 2] > .12)
        except Exception: s = dict(held=False, lift=False)
        out.append(s)
    return out
def cost_p(s):
    if not s["held"]: return 1e3
    return 3 * (s["d_o"] + s["d_c"]) + .3 * s["turn"] + 1.5 * s["shake"] + .3 * s["first"] + .15 * s["e0"] + .3 * max(s["side"] - 4, 0) + 2 * max(s["gap_c"] - 3, 0) + 2 * abs(s["gap_o"] - GAPT)
def best_ik(p, R, n=6, it=70, tol=.6):
    b = (9e9, None)
    for k in range(n):
        q0 = (START, START35)[k] if k < 2 else np.clip(START + rng_ik.normal(0, .8, 7), ikm.LO, ikm.HI); q, e, a = ikm.ik(p, R, q0, it)
        if e + a < b[0]: b = (e + a, q)
        if b[0] < tol: break
    return b
SPOTS = [(.36, -.27), (.33, -.24), (.42, -.25)]                                # 置き台を置く場所の候補
def reach2(c, step=30):
    r = {0: [], 1: []}; tip = c["rear"] + TW["L"] * c["Rt"][:, 0]
    for h in range(0, 360, step):
        R = world_R(c["Rt"], c["sg"], np.radians(h), c["tilt"])
        for pl in (0, 1):
            if all(best_ik(np.array([PLATES[pl][0] + x, PLATES[pl][1] + y, TOP + z]) - R @ tip, R, 4)[0] < 1 for x, y, z in ((0, 0, .003), (.04, 0, .003), (-.04, 0, .003), (0, 0, .045))): r[pl].append(h)
    pk = []
    for h in range(0, 360, 30):
        R = world_R(c["Rt"], c["sg"], np.radians(h), 0)
        for sx, sy in SPOTS:
            o = np.array([sx, sy, 0]) - R @ (c["Rt"][:, 0] * .06) * [1, 1, 0]; p = np.array([o[0], o[1], g1.TABLE_TOP + REST_H + W2]) - R @ c["rear"]
            if best_ik(p, R, 4)[0] < 1 and best_ik(p + [0, 0, .1], R, 4)[0] < 1: pk.append((h, sx, sy)); break
    return r, pk
if __name__ == "__main__":
    seed, NR, G = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed + 77); N = 256; t00 = time.time(); best = []; par = []
    if len(sys.argv) > 4: best = [b for f in sys.argv[4].split(",") for b in pickle.load(open(f, "rb"))]; par = [b[1] for b in best][:40]
    for g in range(NR + G):
        rnd = g < NR; t = time.time(); C = [sample2(rng) if (rnd and rng.random() < .75) or not par else mutate2(par[int(len(par) * rng.random() ** 1.5)], rng, (1., .8, .6, .5)[min(3, (g - NR) // 2)]) for _ in range(N)]; ts = time.time() - t
        rec, hold = run_pick(C, ncyc=NCY, push=PUSHN * (.6 if rnd else 1), pseed=seed * 50 + g); S = score_p(C, rec, NCY); o = np.argsort([cost_p(s) for s in S]); new = []
        for j, i in enumerate(o[:36]):
            if not S[i]["held"]: break
            nn = settled(C[i], rec[f"o{NCY-1}"][i], hold[i]); nn["S"], nn["st"], nn["tilt"] = C[i]["S"], C[i]["st"], C[i]["tilt"]; co = cost_p(S[i])
            if not geom_ok(nn, -.002, .009): co += 15
            if j < 12: r, pk = reach2(C[i]); S[i].update(h1=r[0], h2=r[1], pk=pk); co += 5 * max(0, 3 - len(r[0])) + (0 if r[1] else 20) + (0 if pk else 25)
            else: co += 12
            new.append((co, C[i], S[i], nn))
        best = sorted([(b[0] * 1.15 + .5, *b[1:]) for b in best] + new, key=lambda x: x[0])[:60]; par = [b[1] for b in best[:20]] + [b[3] for b in best[:12]]; pickle.dump(best, open(f"out/pku_{seed}.pkl", "wb")); lf = sum(s["lift"] for s in S)
        if best: b = best[0]; print(f"{'乱数' if rnd else '世代'}{g} 持ち上がった {lf} 最後まで {sum(s['held'] for s in S)}/{N} 最良 {b[0]:.1f}", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in b[2].items()}, b[1]["st"], "傾き%.0f" % b[1]["tilt"], f"{time.time()-t00:.0f}s(生成{ts:.0f})", flush=True)
        else: print(g, "持ち上がった", lf, "最後まで 0", f"{time.time()-t00:.0f}s(生成{ts:.0f})", flush=True)
