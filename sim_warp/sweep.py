"""条件ごとに多数の世界を Warp で同時に走らせ、1粒を皿1→皿2へ移せた割合を測る。"""
import time, json
from plan import *
from plan import _u0
wp.config.quiet = True

NB = 5
def layout(rng, sizes, n_near=6, r=0.05):
    """皿1に豆を重ならないように置く"""
    P = []
    while len(P) < len(sizes):
        p = rng.uniform(-r, r, 2)
        if np.hypot(*p) < r and all(np.hypot(*(p - q)) > 0.0145 for q in P): P.append(p)
    yaw = rng.uniform(0, 2 * np.pi, len(sizes))
    return np.array([[*(PLATES[0] + p), TOP + sizes[i, 2] + 1e-4, *quat_yaw(yaw[i])] for i, p in enumerate(P)]), yaw

def run(cfgs, tip_r, seed=0, dt=0.002, trace=None, pinch=0.3, ball=None):
    """cfgs: 世界ごとの条件 dict(gap, err, tilt, back, z, sch, align)。戻り値は世界ごとの結果。"""
    nw = len(cfgs); rng = np.random.default_rng(seed)
    s, m, mu = sample_beans(rng, NB)
    if ball:                                                     # 検算用：gmo-hand-prep と同じ球の豆（直径 mm・摩擦0.6）
        s[:] = ball / 2000; m[:] = 0.0004 * (ball / 9) ** 3; mu[:] = 0.6
    lay = [layout(rng, s) for _ in range(nw)]
    mm = build(s, m, mu, lay[0][0], dt=dt, tip_r=tip_r); d = mujoco.MjData(mm)
    qb = [mm.jnt_qposadr[mm.body(f"bean{i}").jntadr[0]] for i in range(NB)]
    qa1, qa2 = (int(mm.joint(f"tw_{n}_hinge").qposadr[0]) for n in ("upper", "lower"))
    M = mjw.put_model(mm); D = mjw.put_data(mm, d, nworld=nw, nconmax=60, njmax=260)
    qpos = np.tile(d.qpos, (nw, 1)); wts, wps, wqs, wcs, ths, tgt = [], [], [], [], [], []
    for w, c in enumerate(cfgs):
        poses, yaw = lay[w]; k = w % NB; tgt.append(k)
        for i in range(NB): qpos[w, qb[i]:qb[i] + 7] = poses[i]
        e = rng.normal(0, c["err"] / 1.2533, 2) / 1000          # 平均のずれ（mm）が err になる正規分布
        ez = rng.normal(0, c.get("errz", 0.3)) / 1000
        head = HEADING0
        if c.get("align"):                                       # 豆の長い向きに手首を合わせる（±45度まで。届かない分は残る）
            dy = (yaw[k] - HEADING0 + np.pi / 2) % np.pi - np.pi / 2
            head = HEADING0 + np.clip(dy + np.radians(rng.normal(0, 5)), -np.pi / 4, np.pi / 4)
        z = (s[k, 2] if c["z"] is None else c["z"]) + ez
        wpts, _ = one_pick(poses[k][:2] + e, z, PLATES[1], c["sch"], c["tilt"], head, c["back"])
        ps = [base_pose(p, c["tilt"], head, c["back"]) for _, p, _, _ in wpts]
        wts.append([x[0] for x in wpts]); wps.append([p[0] for p in ps]); wqs.append(quat_of(ps[0][1])); wcs.append([x[2] for x in wpts])
        ths.append(theta_for_gap(c["gap"], tip_r))
        qpos[w, :3] = ps[0][0]; qpos[w, 3:7] = wqs[-1]; qpos[w, [qa1, qa2]] = ths[-1]
    D.qpos.assign(qpos.astype(np.float32)); D.qvel.zero_()
    q = np.array(wqs, np.float32)[:, [0, 1, 2, 3]]
    A = [wp.array(np.array(wts, np.float32), dtype=float), wp.array(np.array(wps, np.float32), dtype=wp.vec3), wp.array(q, dtype=wp.quat), wp.array(np.array(wcs, np.int32), dtype=int)]
    th = wp.array(np.array(ths, np.float32), dtype=float)
    D.mocap_pos.assign(np.array(wps, np.float32)[:, :1]); D.mocap_quat.assign(q[:, None, :])
    T = max(x[-1] for x in wts) + 0.6; n = int(T / dt)
    ends = np.array(wts); hist = []; mis = []
    for w, c in enumerate(cfgs):
        yb = 2 * np.arctan2(lay[w][0][tgt[w]][6], lay[w][0][tgt[w]][3]); R0 = np.zeros(9); mujoco.mju_quat2Mat(R0, wqs[w]); mv = R0.reshape(3, 3) @ (_u0['upper'] + _u0['lower'])
        mis.append(float(np.degrees(abs((yb - np.arctan2(mv[1], mv[0]) + np.pi / 2) % np.pi - np.pi / 2))))
    for i in range(n):
        wp.launch(drive, dim=nw, inputs=[D.time, *A, ends.shape[1], th, theta_for_gap(0, tip_r), pinch * GRIP_L, 2.0, D.qpos, qa1, qa2], outputs=[D.mocap_pos, D.mocap_quat, D.ctrl])
        mjw.step(M, D)
        if i % 10 == 0:
            qq = D.qpos.numpy(); hist.append((i * dt, np.stack([qq[:, a:a + 3] for a in qb], 1).copy(), qq[:, [qa1, qa2]].copy(), qq[:, :7].copy()))
    H = np.array([h[1] for h in hist]); t = np.array([h[0] for h in hist])
    res = []
    for w in range(nw):
        k = tgt[w]; z = H[:, w, k, 2] - TOP
        lifted = z.max() > 0.02
        fin = H[-1, w]; on2 = (np.hypot(*(fin[:, :2] - PLATES[1]).T) < PLATE_R) & (fin[:, 2] - TOP < 0.02) & (fin[:, 2] - TOP > 0)
        on1 = (np.hypot(*(fin[:, :2] - PLATES[0]).T) < PLATE_R) & (fin[:, 2] - TOP > 0)
        ok = bool(on2[k] and on2.sum() == 1)
        moved = np.hypot(*(H[-1, w, :, :2] - H[0, w, :, :2]).T) > 0.003; moved[k] = False
        res.append(dict(mis=mis[w], ok=ok, lifted=bool(lifted), extra=int(on2.sum() - on2[k]), lost=int((~on1 & ~on2).sum()), touched=int(moved.sum()), nan=bool(~np.isfinite(fin).all())))
    if trace is not None: trace.update(hist=hist, mm=mm, tgt=tgt, sizes=s)
    return res

def table(cfgs, res, key):
    out = {}
    for c, r in zip(cfgs, res): out.setdefault(key(c), []).append(r)
    return {k: dict(n=len(v), ok=np.mean([x["ok"] for x in v]), lifted=np.mean([x["lifted"] for x in v]), lost=np.mean([x["lost"] for x in v]),
                    touched=np.mean([x["touched"] for x in v]), extra=np.mean([x["extra"] for x in v]), nan=sum(x["nan"] for x in v)) for k, v in out.items()}
