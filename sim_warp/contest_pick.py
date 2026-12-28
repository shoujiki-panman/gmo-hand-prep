"""机の置き台に寝かせたピンセットを自分でつかむところから、5分間を通しで走らせる（NVIDIA Warp / MuJoCo Warp）。

仮止めは一度も使わない。つかむ時間も5分に含める。支えるのは、最初から最後まで指との接触と摩擦だけ。
1粒ごとに、手の中での先端の位置をカメラで見直して合わせる（指の中で少しずつ動くため）。
  python contest_pick.py <出力名> <秒> <豆の数> <持ち方ファイル> <番号,番号,...> <1粒の秒,...> <乱数の種>
"""
from pickup import *
import contest as ct
from rig import *

def build_free(sizes, masses, mus, poses, dt=0.002, sleep=True, tw=TW, mu=PAD_MU):
    spec = mujoco.MjSpec(); o = spec.option
    o.timestep, o.impratio, o.cone, o.integrator = dt, 50, mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtIntegrator.mjINT_EULER
    if sleep: o.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP; o.sleep_tolerance = 2e-3
    w = spec.worldbody; hard = dict(solref=HARD_REF, solimp=HARD_IMP); add_hand(spec, tw, mu)
    for g_ in spec.geoms:
        if g_.name.startswith("c_"): g_.contype = 5                 # 手は皿・豆・ピンセットに当たる
        if g_.name.startswith("tw_"): g_.contype = 9
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .01], pos=[.4, 0, g1.TABLE_TOP], contype=2, conaffinity=1, **hard)
    for k, (x, y) in enumerate(PLATES):
        w.add_geom(name=f"plate{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLATE_R, .004, 0], pos=[x, y, TOP - .004], contype=2, conaffinity=1, **hard)
        for i in range(28):
            a, b = 2 * np.pi * i / 28, 2 * np.pi * (i + 1) / 28
            w.add_geom(name=f"rim{k}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[x + PLATE_R * np.cos(a), y + PLATE_R * np.sin(a), TOP + RIM_H - .002, x + PLATE_R * np.cos(b), y + PLATE_R * np.sin(b), TOP + RIM_H - .002], size=[.002, 0, 0], contype=2, conaffinity=1, **hard)
    st = w.add_body(name="stand", mocap=True)
    for k, (x, th_) in enumerate(RAIL): st.add_geom(name=f"rail{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[th_, .02, (REST_H + RAIL_UP[k]) / 2], pos=[x, 0, (REST_H + RAIL_UP[k]) / 2], contype=2, conaffinity=1, friction=[.3, .003, .0003], **hard)
    for i in range(len(sizes)):
        b = w.add_body(name=f"bean{i}", pos=poses[i][:3].tolist(), quat=poses[i][3:].tolist()); b.add_freejoint()
        b.add_geom(name=f"bean{i}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=sizes[i].tolist(), mass=float(masses[i]), contype=1, conaffinity=3, friction=[float(mus[i]), .003, .0003], condim=6, priority=2, **hard)
    return spec.compile()

def tips(q):
    """手の座標で見た、2本の腕の先と後ろの端"""
    Rh, Rt = np.zeros(9), np.zeros(9); mujoco.mju_quat2Mat(Rh, q[3:7].astype(float) / np.linalg.norm(q[3:7])); mujoco.mju_quat2Mat(Rt, q[QT + 3:QT + 7].astype(float) / np.linalg.norm(q[QT + 3:QT + 7])); Rh, Rt = Rh.reshape(3, 3), Rt.reshape(3, 3)
    f = lambda a, s: Rh.T @ (q[QT:QT + 3] + Rt @ (np.array([np.cos(a), np.sin(a), 0]) * TW["L"]) - q[:3]); return f(ANG, 1), f(-ANG + q[QH], -1), Rh.T @ (q[QT:QT + 3] - q[:3])

class FreePlayer(ct.Player):
    """豆の選び方は contest.py と同じ。手の動かし方だけ、手の中のピンセットの実際の位置から決める。"""
    def __init__(s, c, T, rng, sizes, heads, drop_heads):
        super().__init__(dict(gap=13, tilt=TILT, back=0, z=None, dh=(min(heads), max(heads)), sch=scaled(T)), rng, sizes); s.g, s.dead, s.heads, s.dheads = c, None, heads, drop_heads; s.dv = np.zeros(3)
    def pose(s, tip_w, h):                                              # 先端の狙い（世界）→ 手の位置と向き
        R = world_R(s.Rt, s.g["sg"], h, s.g["tilt"]); return tip_w - R @ s.tcp, quat_of_(R)
    def sense(s, q):
        A, B, O = tips(q); gap = np.linalg.norm(A - B); mid = (A + B) / 2; s.Rt = frame(mid - O, A - B if gap > .003 else s.Rt[:, 1]); f = np.clip(1 - .0085 / max(gap, .009), 0, 1); s.tcp = mid + s.dv * f; s.gap_now = gap * 1000
    def plan(s, t, xyz, quat, cur):
        b = s.choose(xyz, quat, t); S = s.c["sch"]
        if b is None: s.target = None; return t + np.arange(ct.NWP) * .5, [cur[0]] * ct.NWP, [cur[1]] * ct.NWP, [0] * ct.NWP
        _, i, h, m = b; s.target = i; s.t0 = t; e = s.rng.normal(0, ct.ERR_XY / 1.2533, 2) / 1000; ez = s.rng.normal(0, ct.ERR_Z) / 1000
        P = xyz[i, :2] + e; D = PLATES[1] + s.drops[s.n % 80]; hd0 = np.degrees(h - HEADING0); hd = HEADING0 + np.radians(min(s.dheads, key=lambda v: abs(v - hd0))); s.drop = D; U = .045; zt = .0021 + ez
        W = [("ret", None, None, 0), ("down", (*P, U), h, 0), ("close", (*P, zt), h, 1), ("lift", (*P, zt), h, 1), ("hold", (*P, U), h, 1), ("carry", (*P, U), h, 1), ("low", (*D, U), hd, 1), ("rel", (*D, .010), hd, 0), ("up", (*D, .010), hd, 0), (None, (*D, U), hd, 0)]
        ts, ps, qs, cs = [], [], [], []; tt = t
        for name, p, hh, cl in W:
            pp, qq = cur if p is None else s.pose(np.array([p[0], p[1], TOP + p[2]]), hh)
            ts.append(tt); ps.append(pp); qs.append(qq); cs.append(cl); tt += S[name] if name else 0
        s.t_check = ts[4]; s.checked = False; s.t_end = ts[-1]; s.mis = m; s.err = float(np.hypot(*e) * 1000); return ts, ps, qs, cs

def main(out, secs, nb, picks, Ts, seed, dt=0.002, fps=30, mu=PAD_MU):
    rng = np.random.default_rng(seed); nw = len(picks); sizes, masses, mus = sample_beans(rng, nb); pose0 = ct.scatter(rng, sizes); ct.PLATES
    mm = build_free(sizes, masses, mus, pose0, dt=dt, mu=mu); d = mujoco.MjData(mm); qb = np.array([mm.jnt_qposadr[mm.body(f"bean{i}").jntadr[0]] for i in range(nb)]); IDX = qb[:, None] + np.arange(7)
    es = mm.equality("setup").id; hk = mm.joint("tw_hinge").id; pl = [FreePlayer(c, T, np.random.default_rng([seed, 7, k]), sizes, hh, dh) for k, ((c, hh, dh, pk), T) in enumerate(zip(picks, Ts))]
    M = mjw.put_model(mm); js = expand(M, "jnt_stiffness", nw); q0 = np.zeros((nw, mm.nq), np.float32); mp = np.zeros((nw, 2, 3), np.float32); mq = np.zeros((nw, 2, 4), np.float32); PA, PB, QA, QB = np.zeros((nw, 3)), np.zeros((nw, 3)), np.zeros((nw, 4)), np.zeros((nw, 4)); qc = np.array([c["q"] for c, *_ in picks]); start = qc.copy()
    use = np.array([[0, 1] + [i in c["S"] for i in (1, 2, 3, 4)] for c, *_ in picks], bool); dpress = np.array([[0, c["dt"]] + [c["df"]] * 4 for c, *_ in picks]) * use; dsq = np.array([[0, c["sqt"]] + [c["sqf"]] * 4 for c, *_ in picks]) * use
    for w, (c, _, _, pk) in enumerate(picks):
        p = pl[w]; p.Rt = c["Rt"]; p.tcp = c["rear"] + TW["L"] * c["Rt"][:, 0]; hp, sx, sy = np.radians(pk[0]), pk[1], pk[2]; R0 = world_R(c["Rt"], c["sg"], hp, 0); Z0 = g1.TABLE_TOP + REST_H + W2 + 2e-4
        U0 = np.array([np.cos(hp), np.sin(hp), 0]); o = np.array([sx, sy, 0]) - .06 * U0; PA[w] = np.array([o[0], o[1], Z0]) - R0 @ c["rear"]; QA[w] = quat_of_(R0); mp[w, 1] = [o[0], o[1], g1.TABLE_TOP]; mq[w, 1] = quat_yaw(hp); start[w] = opened(c)
        PB[w], QB[w] = p.pose(np.array([*PLATES[0], TOP + .06]), HEADING0 + np.radians(min(p.heads, key=lambda h: abs((h + np.degrees(HEADING0) - pk[0] + 180) % 360 - 180)))); T = cp.rot(np.array([0, 0, 1.]), hp + np.radians(rng.normal(0, 1.5))) @ np.diag([1., c["sg"], c["sg"]])
        d.qpos[:3], d.qpos[3:7] = PA[w] + [0, 0, .06], QA[w]; set_q(d, start[w]); d.qpos[QT:QT + 3] = np.array([o[0], o[1], Z0]) + np.r_[rng.normal(0, .001, 2), 0]; d.qpos[QT + 3:QT + 7] = quat_of_(T); d.qpos[QH] = 0; q0[w] = d.qpos; js[w, hk] = c["k"]
    D = mjw.put_data(mm, d, nworld=nw, nconmax=nb * 4 + 80, njmax=nb * 24 + 320); M.jnt_stiffness = wp.array(js, dtype=float)
    D.qpos.assign(q0); D.qvel.zero_(); D.mocap_pos.assign(mp); D.mocap_quat.assign(mq); act = np.ones((nw, mm.neq), bool); act[:, es] = False; D.eq_active.assign(act); CT = np.zeros((nw, 6), np.float32); tgt = start.copy(); hold = None; PRE = 0.0; TA, TB, TC_, TD, TE = .55, .95, 1.35, 1.80, 2.80; READY = 3.5
    WT = np.zeros((nw, ct.NWP)); WP = np.zeros((nw, ct.NWP, 3)); WQ = np.zeros((nw, ct.NWP, 4)); WC = np.zeros((nw, ct.NWP), int); rec = []; n = int(secs / dt); every = int(round(1 / fps / dt)); tr = time.time(); cnt = np.zeros(nw, int); op = {}
    def count(qq): x = qq[:, IDX]; return (np.hypot(x[:, :, 0] - PLATES[1, 0], x[:, :, 1] - PLATES[1, 1]) < PLATE_R) & (x[:, :, 2] > TOP) & (x[:, :, 2] < TOP + .025)
    def new(w, t, qq, cur): p = pl[w]; p.sense(qq[w]); a = p.plan(t, qq[w][IDX][:, :3].astype(float), qq[w][IDX][:, 3:].astype(float), cur); WT[w], WP[w], WQ[w], WC[w] = a
    go = np.zeros(nw); cmd_close = np.zeros(nw, bool)
    def sm(x): x = np.clip(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)
    np.save(out + "_stand.npy", np.array([[mp[w, 1, 0], mp[w, 1, 1], 2 * np.arctan2(mq[w, 1, 3], mq[w, 1, 0])] for w in range(nw)]))
    for i in range(n):
        t = i * dt - PRE; T_ = i * dt; g_ = np.zeros(nw); qq = D.qpos.numpy()
        if t < READY:
            for w in range(nw):
                if t < TD: mp[w, 0] = PA[w] + [0, 0, .06 * (1 - sm(t / TA * 1.02)) + .10 * sm((t - TC_) / (TD - TC_))]; mq[w, 0] = QA[w]
                else: s = sm((t - TD) / (TE - TD)); mp[w, 0] = (PA[w] + [0, 0, .10]) * (1 - s) + PB[w] * s + [0, 0, .05 * np.sin(np.pi * s)]; mq[w, 0] = slerp(QA[w], QB[w], s)
            D.mocap_pos.assign(mp); D.mocap_quat.assign(mq); g_[:] = float(TE - .4 < t < TE - .05); cmd_close[:] = g_ > .5
        if t < TA: tgt = start
        elif t < TB: ramp = start + (min((t - TA) / ((TB - TA) * .8), 1) * .75) * use; tau = np.array([.5, .08, .08, .08, .08, .08]) / KP; tgt = np.where(use, np.minimum(ramp, qq[:, QM] + tau), start)
        else:
            if hold is None: hold = np.where(use, qq[:, QM], start)
            if t < READY:                                                # 空中で1回閉じて開き、先端がどこへ動くかを見ておく
                if abs(t - (TE - .06)) < dt / 2: op["c"] = [tips(v) for v in qq]
                if abs(t - (READY - .02)) < dt / 2:
                    for w, p in enumerate(pl):
                        A, B, O = tips(qq[w]); a, b, o = op["c"][w]; p.dv = (a + b) / 2 - (A + B) / 2; p.ready = np.linalg.norm((A + B) / 2 - p.tcp) < .05; p.tcp = (A + B) / 2; print(f"   世界{w}: 自分でつかめた {p.ready}  (開き {np.linalg.norm(A-B)*1000:.0f}mm)", flush=True)
            else:
                if i % 5 == 0:
                    for w, p in enumerate(pl):
                        if p.dead: continue
                        if WT[w, -1] == 0: new(w, t, qq, (mp[w, 0].astype(float), mq[w, 0].astype(float))); continue
                        A, B, O = tips(qq[w])
                        if np.linalg.norm((A + B) / 2 - p.tcp) > .045 or not np.isfinite(qq[w]).all(): p.dead = round(t, 2); p.log.append(dict(t=t, r="tool")); print(f"   世界{w}: {t:.1f}秒でピンセットを落とした", flush=True); WC[w] = 0; continue
                        if p.target is None:
                            if t > WT[w, -1]: new(w, t, qq, (WP[w, -1], WQ[w, -1]))
                        elif not p.checked and t >= p.t_check:
                            p.checked = True
                            if np.linalg.norm(A - B) < .0045: p.log.append(dict(t0=p.t0, t=t, r="miss", mis=p.mis, err=p.err, gap=p.gap_now)); p.ban[p.target] = p.ban.get(p.target, 0) + 1; new(w, t, qq, (WP[w, 4].copy(), WQ[w, 4].copy()))
                        elif t >= p.t_end:
                            on = count(qq)[w]; ok = bool(on[p.target]); nn = int(on.sum()) - cnt[w]; cnt[w] = on.sum(); p.log.append(dict(t0=p.t0, t=t, r="ok" if ok else "drop", new=int(nn), mis=p.mis, err=p.err, gap=p.gap_now, tcp=p.tcp.tolist())); p.n += ok; new(w, t, qq, (WP[w, -1].copy(), WQ[w, -1].copy()))
                p_dead = [bool(p.dead) for p in pl]
                for w in range(nw):
                    k = max(0, np.searchsorted(WT[w], t, side="right") - 1); k = min(k, ct.NWP - 2); s = sm((t - WT[w, k]) / max(WT[w, k + 1] - WT[w, k], 1e-6)); mp[w, 0] = WP[w, k] + (WP[w, k + 1] - WP[w, k]) * s
                    a, b = WQ[w, k], WQ[w, k + 1]; b = -b if a @ b < 0 else b; v = a * (1 - s) + b * s; mq[w, 0] = v / np.linalg.norm(v); c0, c1 = WC[w, k], WC[w, k - 1] if k else 0
                    cmd_close[w] = bool(c0) and not p_dead[w]; x = (t - WT[w, k]) / max(WT[w, k + 1] - WT[w, k], 1e-6); g_[w] = (sm(x / .8) if not c1 else 1.0) if c0 else (1 - sm(x / .8) if c1 else 0.0)
                D.mocap_pos.assign(mp); D.mocap_quat.assign(mq)
            gapm = 2 * TW["L"] * np.sin(np.clip(2 * ANG - qq[:, QH], -.1, .4) / 2) * 1000
            go = np.where(cmd_close, np.minimum(go + dt / .22, 1.0), np.clip(go + dt * np.clip(.6 * (gapm - GAP_OPEN), -3, 3), -.6, 1.0))
            tgt = hold + dpress * min((t - TB) / .08, 1) + dsq * go[:, None]
        CT[:] = tgt; D.ctrl.assign(CT)
        if t >= 0 and i % every == 0: rec.append(qq.copy())
        mjw.step(M, D)
        if t >= 0 and i % int(10 / dt) == int(PRE / dt) % int(10 / dt): print(f"{t:5.0f}s 運んだ粒 {count(D.qpos.numpy()).sum(1).tolist()}  計算 {time.time()-tr:.0f}s", flush=True); ct.save(out, rec, [f"w{k}" for k in range(nw)], pl, count, sizes, qb, fps, D)
        if all(p.dead for p in pl): break
    ct.save(out, rec, [f"w{k}" for k in range(nw)], pl, count, sizes, qb, fps, D); c = count(D.qpos.numpy()).sum(1)
    for w, p in enumerate(pl): r = [l["r"] for l in p.log]; print(w, "T", Ts[w], "粒", c[w], {k: r.count(k) for k in ("ok", "miss", "drop", "tool")}, "落とした時刻", p.dead)
    pickle.dump(picks, open(out + "_picks.pkl", "wb"))

def plan_reach(c, step=15):
    """皿1・皿2で使える向き（連続する範囲）と、置き台の置き場所。関節は限界の6度手前まで"""
    tip = c["rear"] + TW["L"] * c["Rt"][:, 0]; H = {0: [], 1: []}; off = ((0, 0, .003), (.05, 0, .003), (-.05, 0, .003), (0, .05, .003), (0, -.05, .003), (0, 0, .045), (-.045, 0, .045))
    for pl_ in (0, 1):
        for h in range(0, 360, step):
            R = world_R(c["Rt"], c["sg"], np.radians(h), c["tilt"])
            if all(best_ik(np.array([PLATES[pl_][0] + x, PLATES[pl_][1] + y, TOP + z]) - R @ tip, R, 7, 90, .3)[0] < .5 for x, y, z in off): H[pl_].append(h)
        run_, best_ = [], []                                            # いちばん長く続く範囲（360度でつながる）
        for h in list(range(0, 720, step)):
            if h % 360 in H[pl_]: run_.append(h); best_ = run_[:] if len(run_) > len(best_) and len(run_) <= 360 // step else best_
            else: run_ = []
        H[pl_] = best_
    P = []
    for h in range(0, 360, 15):
        U = np.array([np.cos(np.radians(h)), np.sin(np.radians(h)), 0]); V = np.array([-U[1], U[0], 0]); R = world_R(c["Rt"], c["sg"], np.radians(h), 0)
        for sx in (.33, .37, .41):
            for sy in (-.24, -.27, -.30):
                cs = [np.array([sx, sy, 0]) + a * U + b * V for a in (-.062, .062) for b in (-.022, .022)]
                if min(np.hypot(*(v[:2] - PLATES[0])) for v in cs) < PLATE_R + .008 or min(v[0] for v in cs) < .26: continue
                p = np.array([sx, sy, g1.TABLE_TOP + REST_H + W2]) - .06 * U - R @ c["rear"]; e = max(best_ik(p + [0, 0, z], R, 5, 90, .3)[0] for z in (0, .1))
                if e < .5: P.append((h, sx, sy))
    m0 = np.mean(H[0]) if H[0] else 0; P.sort(key=lambda v: abs((v[0] - m0 + 180) % 360 - 180)); return H[0], H[1], P
if __name__ == "__main__":
    a = sys.argv; B = sorted(pickle.load(open(a[4], "rb")), key=lambda x: x[0]); picks = []; h0 = np.degrees(HEADING0)
    for j in a[5].split(","):
        c = B[int(j)][1]; h1, h2, P = plan_reach(c); print("持ち方", j, c["st"], "傾き%.0f" % c["tilt"], "届く向き 皿1", h1[:1], "〜", h1[-1:], "皿2", h2[:1], "〜", h2[-1:], "置き台", P[:1], len(P), flush=True)
        if not (h1 and h2 and P): print("   届かないので外す"); continue
        off = min((0, 360, -360), key=lambda o: abs(np.mean(h2) + o - np.mean(h1))); picks.append((c, [h - h0 for h in h1], [h + off - h0 for h in h2], P[0]))
    Ts = [float(v) for v in a[6].split(",")]; main(a[1], float(a[2]), int(a[3]), picks, (Ts * len(picks))[:len(picks)], int(a[7]), mu=float(os.environ.get("PAD_MU", PAD_MU)))
