"""指だけの持ち方を Warp で大量に試す。候補＝指の角度・ピンセットの当て方・ばねの強さ・押す量。
流れ：仮止めして指を閉じ、触れたら止める → 少し押す → 仮止めを外す → 開け閉め → 揺する。ずれずに残ったものだけ選ぶ。"""
import sys, os, time, json, pickle
from handrig import *

GAP_OPEN = 14.0     # 開いたときの先端の開き（mm）。ばねの自然な開き24mmより狭く保ち、ばねが必ず指を押し返すようにする
KI = .5             # 開きを合わせる速さ
HM, ANG = hand_model(); QJ = {HM.joint(i).name: int(HM.jnt_qposadr[i]) for i in range(HM.njnt) if HM.joint(i).name}
QM = np.array([QJ[n] for n in MAIN]); QT = 18; QH = QJ["tw_hinge"]; HK = HM.joint("tw_hinge").id; EQ_SET = HM.neq - 1
_d = mujoco.MjData(HM); DIST = [HM.body(f"right_{f}_distal_link").id for f in FING]; HB = HM.body("hand").id
def set_q(d, q6):
    for n, v in zip(MAIN, q6):
        d.qpos[QJ[n]] = v
        if n in g1.MIMIC: c, k = g1.MIMIC[n]; d.qpos[QJ[c]] = k * v
_d.qpos[3] = 1; mujoco.mj_forward(HM, _d)
# 指の腹：先の部品の凸包で、腹の向きにいちばん出ている点（先端から4割ほど手前）を部品座標で持つ
PAD = []
for i, f in enumerate(FING):
    g = HM.geom(f"c_right_{f}_distal_link").id; k = HM.geom_dataid[g]; v = HM.mesh_vert[HM.mesh_vertadr[k]:HM.mesh_vertadr[k] + HM.mesh_vertnum[k]]
    v = v @ _d.geom_xmat[g].reshape(3, 3).T + _d.geom_xpos[g]; ax = v.max(0) - v.min(0)
    dirv = np.array([0, 1, 0.1]) if f == "thumb" else np.array([.44, 0, .9]); n = np.array([.24, -.1, .96]) if f == "thumb" else np.array([.9, 0, -.44]); dirv = dirv / np.linalg.norm(dirv); n /= np.linalg.norm(n)
    t = v @ dirv; c = v.mean(0) + dirv * (np.quantile(t, 0) + .62 * np.ptp(t) - v.mean(0) @ dirv); c = c + n * (0.85 * (v @ n).max() - c @ n)
    R = _d.xmat[DIST[i]].reshape(3, 3); PAD.append((R.T @ (c - _d.xpos[DIST[i]]), R.T @ n))
HULL = [(HM.geom_bodyid[g], HM.mesh_vert[HM.mesh_vertadr[HM.geom_dataid[g]]:HM.mesh_vertadr[HM.geom_dataid[g]] + HM.mesh_vertnum[HM.geom_dataid[g]]] , g) for g in range(HM.ngeom) if HM.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]

def fk(q6):
    _d.qpos[:3] = 0; _d.qpos[3:7] = [1, 0, 0, 0]; set_q(_d, q6); mujoco.mj_kinematics(HM, _d)
    P = [(_d.xpos[b] + _d.xmat[b].reshape(3, 3) @ p, _d.xmat[b].reshape(3, 3) @ n) for b, (p, n) in zip(DIST, PAD)]
    return P
def hand_low(R):      # 今の _d の形で、手のいちばん低い点（R をかけた世界の z）
    return min(((_d.geom_xpos[g] + v @ _d.geom_xmat[g].reshape(3, 3).T) @ R[2]).min() for _, v, g in HULL)

SETS = {"2": (1, 2), "3": (1, 2, 3), "4": (1, 2, 3, 4), "m": (2, 3)}
TILT = 60
def frame(u, c): u = u / np.linalg.norm(u); c = c - c @ u * u; c /= np.linalg.norm(c); return np.column_stack([u, c, np.cross(u, c)])
def world_R(Rt, sg, heading=0.0, tilt=TILT):
    """ピンセットの先が tilt 度下を向き、開く向きが水平になる、手の向き（世界）。"""
    c_, s_ = np.cos(np.radians(tilt)), np.sin(np.radians(tilt)); U = np.array([c_ * np.cos(heading), c_ * np.sin(heading), -s_]); C = sg * np.array([-np.sin(heading), np.cos(heading), 0])
    return np.column_stack([U, C, np.cross(U, C)]) @ Rt.T

def sample(rng):
    while True:
        st = rng.choice(list(SETS)); S = SETS[st]; f = rng.uniform(.25, 1.35)
        q = np.array([rng.uniform(.5, 1.52), rng.uniform(0, 1.0), *(f + rng.normal(0, .08, 4))]).clip(0, [1.5, 1.04, 1.45, 1.45, 1.45, 1.45])
        P = fk(q); Pf = np.mean([P[i][0] for i in S], 0); nf = np.mean([P[i][1] for i in S], 0); v = P[0][0] - Pf; L = np.linalg.norm(v); c = v / L     # c: 指側→親指側
        if not (.004 < L < .034) or P[0][1] @ -c < .55 or nf @ c < .55: continue
        a = np.cross(c, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(c, a); ph = rng.uniform(0, 2 * np.pi); u = np.cos(ph) * a + np.sin(ph) * b
        s = rng.uniform(.035, .085); Rt = frame(u, c); w_off = rng.uniform(-.003, .003); rear = (P[0][0] + Pf) / 2 - s * Rt[:, 0] - w_off * Rt[:, 2]
        sg = rng.choice([1, -1]); Rw = world_R(Rt, sg)
        for i in range(1, 5):
            if i not in S: q[i + 1] = rng.choice([0.0, 1.3])
        fk(q); tipz = ((rear + TW["L"] * Rt[:, 0]) @ Rw[2])
        if hand_low(Rw) - tipz < .016: continue             # 手が皿や豆に当たる持ち方は捨てる
        return dict(st=st, S=S, q=q, rear=rear, Rt=Rt, sg=int(sg), s=s, k=float(rng.choice([.3, .6, 1.2])), dt=rng.uniform(0, .10), df=rng.uniform(.01, .12), sqf=rng.uniform(.04, .35), sqt=rng.uniform(0, .2))

def expand(M, name, nw):
    a = getattr(M, name).numpy(); a = np.repeat(a[:1], nw, 0).copy(); return a

def run(C, T_cyc=0.5, ncyc=3, shake=True, dt=0.002, log=None, mu=PAD_MU, push=0.0, pseed=0, gctl=True):
    go = np.zeros(len(C))
    nw = len(C); m = HM; m.opt.timestep = dt; d = mujoco.MjData(m)
    M = mjw.put_model(m); D = mjw.put_data(m, d, nworld=nw, nconmax=48, njmax=260)
    ed = expand(M, "eq_data", nw); js = expand(M, "jnt_stiffness", nw); q0 = np.zeros((nw, m.nq), np.float32); mp = np.zeros((nw, 1, 3), np.float32); mq = np.zeros((nw, 1, 4), np.float32); qc = np.array([c["q"] for c in C]); start = qc.copy()
    for w, c in enumerate(C):
        R = world_R(c["Rt"], c["sg"], c.get("head", 0.0)); qh = quat_of_(R); mq[w, 0] = qh; mp[w, 0] = [0, 0, .5]
        for i in range(5):
            if i == 0: start[w, 1] = max(0, qc[w, 1] - .3)
            elif i in c["S"]: start[w, i + 1] = max(0, qc[w, i + 1] - .3)
        set_q(d, start[w]); d.qpos[:3] = mp[w, 0]; d.qpos[3:7] = qh; d.qpos[QT:QT + 3] = mp[w, 0] + R @ c["rear"]; d.qpos[QT + 3:QT + 7] = quat_of_(R @ c["Rt"]); d.qpos[QH] = 0; q0[w] = d.qpos
        ed[w, EQ_SET, :11] = [0, 0, 0, *c["rear"], *quat_of_(c["Rt"]), 1]; js[w, HK] = c["k"]
    from types import SimpleNamespace
    M.eq_data = wp.array(ed, dtype=M.eq_data.dtype) if ed.ndim > 2 else wp.array(ed, dtype=float); M.jnt_stiffness = wp.array(js, dtype=float)
    D.qpos.assign(q0); D.qvel.zero_(); D.mocap_pos.assign(mp); D.mocap_quat.assign(mq); act = np.ones((nw, m.neq), bool); D.eq_active.assign(act)
    use = np.array([[1, 1] + [i in c["S"] for i in (1, 2, 3, 4)] for c in C], bool); use[:, 0] = False
    dpress = np.array([[0, c["dt"]] + [c["df"]] * 4 for c in C]) * use; dsq = np.array([[0, c["sqt"]] + [c["sqf"]] * 4 for c in C]) * use
    t1, t2, t3 = .40, .50, .80; Tend = t3 + 2 * T_cyc * ncyc + (.8 if shake else 0); n = int(Tend / dt); tgt = start.copy(); hold = None; rec = {}
    XF = np.zeros((nw, m.nbody, 6), np.float32); bA = m.body('tw_A').id; prng = np.random.default_rng(pseed); PU = prng.normal(0, 1, (400, 3)); PU /= np.linalg.norm(PU, axis=1)[:, None]; PU[::3] = [0, 0, 1]   # 先端を突く力の向き（3回に1回は皿を突いたときの上向き）
    CT = np.zeros((nw, 6), np.float32); marks = {"rel": t3 - dt}
    for k in range(ncyc): marks[f"c{k}"] = t3 + (2 * k + .95) * T_cyc; marks[f"o{k}"] = t3 + (2 * k + 1.95) * T_cyc
    if shake: marks["sh"] = Tend - 2 * dt
    mk = {int(v / dt): k for k, v in marks.items()}
    for i in range(n):
        t = i * dt
        if t < t1:
            q = D.qpos.numpy()[:, QM]; ramp = start + (np.minimum(t / (t1 * .8), 1) * .75) * use; tau = np.array([.5, .06, .06, .06, .06, .06]) / KP; tgt = np.where(use, np.minimum(ramp, q + tau), start)
        else:
            if hold is None: hold = D.qpos.numpy()[:, QM].copy(); hold = np.where(use, hold, start)
            if abs(t - t2) < dt / 2: act[:, EQ_SET] = False; D.eq_active.assign(act)      # ここで仮止めを外す
            g_ = 0.0
            if t > t3 and t < t3 + 2 * T_cyc * ncyc: x = (t - t3) / T_cyc; k_ = int(x); f_ = min((x - k_) / .7, 1); f_ = f_ * f_ * (3 - 2 * f_); g_ = f_ if k_ % 2 == 0 else 1 - f_
            if gctl and t > t2 and g_ < 1e-6:
                h = D.qpos.numpy()[:, QH]; go = np.clip(go + KI * dt * (2 * TW["L"] * np.sin(np.clip(2 * ANG - h, -.1, .4) / 2) * 1000 - GAP_OPEN), -.6, .8)
            g2 = go + (1 - go) * g_
            tgt = hold + dpress * min((t - t1) / .08, 1) + dsq * g2[:, None]
        CT[:] = tgt; D.ctrl.assign(CT)
        if shake and t > Tend - .8:
            x = (t - (Tend - .8)) / .8; p = mp.copy(); env = np.sin(np.pi * x) ** 2; p[:, 0, 0] += .02 * env * np.sin(2 * np.pi * 2.5 * x); p[:, 0, 1] += .02 * env * np.cos(2 * np.pi * 2.5 * x); D.mocap_pos.assign(p)
        if push > 0 and i % 5 == 0:
            ph = (t - t3) / (T_cyc / 2)
            if 0 < ph and (ph % 1) < .45:
                F = push * PU[int(ph) % 400]; qn = D.qpos.numpy(); xi = D.xipos.numpy()[:, bA]; qw = qn[:, QT + 3:QT + 7]; w_, x_, y_, z_ = qw.T
                ux = np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_), 2 * (x_ * z_ - w_ * y_)], 1); tipw = qn[:, QT:QT + 3] + ux * TW["L"]; XF[:, bA, :3] = F; XF[:, bA, 3:] = np.cross(tipw - xi, F)
            else: XF[:, bA] = 0
            D.xfrc_applied.assign(XF)
        mjw.step(M, D)
        if i in mk: rec[mk[i]] = D.qpos.numpy().copy()
        if log is not None and i % 10 == 0: log.append(D.qpos.numpy().copy())
    return score(C, rec, ncyc, shake), rec, hold

def quat_of_(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R).ravel()); return q
def tool_in_hand(q):
    Rh, Rt = np.zeros(9), np.zeros(9); a = q[3:7].astype(float); b = q[QT + 3:QT + 7].astype(float); mujoco.mju_quat2Mat(Rh, a / np.linalg.norm(a)); mujoco.mju_quat2Mat(Rt, b / np.linalg.norm(b)); Rh, Rt = Rh.reshape(3, 3), Rt.reshape(3, 3)
    h = q[QH]; mid = Rt @ [np.cos(h / 2 - 0) , 0, 0]         # 真ん中の向きは下で補正
    # 2本の腕の先
    A = Rt @ (np.array([np.cos(ANG), np.sin(ANG), 0]) * TW["L"]); Bq = -ANG + h; B = Rt @ (np.array([np.cos(Bq), np.sin(Bq), 0]) * TW["L"]); O = q[QT:QT + 3]
    tip = O + (A + B) / 2; return Rh.T @ (tip - q[:3]), Rh.T @ (O - q[:3]), np.linalg.norm(A - B) * 1000, Rh, Rh.T @ ((A - B) / (np.linalg.norm(A - B) + 1e-9))
def score(C, rec, ncyc, shake):
    out = []
    for w, c in enumerate(C):
        try:
            r = {k: tool_in_hand(v[w]) for k, v in rec.items()}
            if not all(np.isfinite(x[0]).all() for x in r.values()): raise ValueError
            nom = c["rear"] + TW["L"] * c["Rt"][:, 0]; o0 = r["rel"]; e0 = np.linalg.norm(o0[0] - nom) * 1000
            ol, cl_ = r[f"o{ncyc - 1}"], r[f"c{ncyc - 1}"]; dr_o = np.linalg.norm(ol[0] - o0[0]) * 1000; dr_c = np.linalg.norm(cl_[0] - r["c0"][0]) * 1000; sh = np.linalg.norm(r["sh"][0] - ol[0]) * 1000 if shake else 0
            side = np.linalg.norm(cl_[0] - ol[0]) * 1000; out.append(dict(e0=e0, drift_o=dr_o, drift_c=dr_c, shake=sh, gap_o=ol[2], gap_c=cl_[2], side=side, held=bool(e0 < 25 and dr_o < 15 and sh < 15)))
        except Exception: out.append(dict(e0=999, drift_o=999, drift_c=999, shake=999, gap_o=0, gap_c=0, side=999, held=False))
    return out

if __name__ == "__main__":
    seed, N, B = int(sys.argv[1]), int(sys.argv[2]), 256; rng = np.random.default_rng(seed); os.makedirs("out", exist_ok=True); keep = []; t0 = time.time(); tot = 0; held = 0
    while tot < N:
        t = time.time(); C = [sample(rng) for _ in range(B)]; ts = time.time() - t; S, rec, hold = run(C); tot += B
        for c, s, h in zip(C, S, hold):
            if s["held"] or (s["e0"] < 60 and s["drift_o"] < 20 and s["shake"] < 15 and s["gap_c"] < 12): held += 1; keep.append((c, s, h))
        good = [s for _, s, _ in keep if s["drift_o"] < 2 and s["shake"] < 2 and s["gap_o"] - s["gap_c"] > 7 and s["gap_c"] < 9]
        pickle.dump(keep, open(f"out/grasp_{seed}.pkl", "wb")); print(f"{tot} 候補  残った {held}  開閉もできてずれない {len(good)}  ({time.time()-t0:.0f}s, 生成{ts:.0f}s)", flush=True)
