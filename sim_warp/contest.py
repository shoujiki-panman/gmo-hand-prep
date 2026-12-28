"""第1回GMOロボットハンドコンテストの5分間を、NVIDIA Warp（MuJoCo Warp）で通しで走らせる。

豆を皿1に並べ、1粒ずつ：豆を見る（誤差つき）→選ぶ→寄る→はさむ→持ち上げて確かめる→皿2へ運ぶ→離す、を300秒くり返す。
条件ちがいの「世界」を1回の計算に並べて同時に走らせる。
  python contest.py <出力名> <秒> <豆の数> <条件名,条件名,...> <乱数の種>
"""
import sys, os, time, json
os.environ.setdefault("NOSLIP", "0"); os.environ.setdefault("IMPRATIO", "100")   # 速い設定。sweep で noslip=2 と成功数が完全に一致することを確認済み
from plan import *
from plan import _u0
from mujoco_warp._src import island as _isl
_isl.MAX_NV = 512            # 豆60粒（自由度368）でも「動いている塊だけ解く」速い計算を使う（既定の上限は256）

CONF = {   # gap=先の開き(mm) tilt=下向きの角度 back=はさむ点(先端からm) z=はさむ高さ(Noneは豆の中心) dh=手首を回せる範囲(度) T=1粒の時間割
    "now":  dict(gap=15, tilt=35, back=.006, z=None,  dh=(0, 0),   sch=NOW),
    "grip": dict(gap=15, tilt=60, back=.002, z=.0042, dh=(0, 0),   sch=NOW),
    "turn": dict(gap=15, tilt=60, back=.002, z=.0042, dh=(-60, 0), sch=NOW),
    "fast5": dict(gap=15, tilt=60, back=.002, z=.0042, dh=(-60, 0), sch=scaled(5.0)),
    "fast4": dict(gap=15, tilt=60, back=.002, z=.0042, dh=(-60, 0), sch=scaled(4.0)),
    "fast3": dict(gap=15, tilt=60, back=.002, z=.0042, dh=(-60, 0), sch=scaled(3.0)),
}
ERR_XY, ERR_Z, ERR_YAW = 1.4, 0.3, 5.0     # 豆の位置の読み違い：平均1.4mm（参加チーム Tripod が公開した実機のカメラの実測値）、高さ・向きは仮
NWP = 10


@wp.kernel
def drive5(now: float, wt: wp.array2d(dtype=float), wpos: wp.array2d(dtype=wp.vec3), wquat: wp.array2d(dtype=wp.quat), wclose: wp.array2d(dtype=int),
           nwp: int, th_open: wp.array(dtype=float), th_shut: float, pinch: float, kp: float, qpos: wp.array2d(dtype=float), qa: int, qb: int,
           mpos: wp.array2d(dtype=wp.vec3), mquat: wp.array2d(dtype=wp.quat), ctrl: wp.array2d(dtype=float)):
    w = wp.tid()
    k = int(0)
    for i in range(nwp - 1):
        if now >= wt[w, i]:
            k = i
    s = wp.clamp((now - wt[w, k]) / wp.max(wt[w, k + 1] - wt[w, k], 1.0e-6), 0.0, 1.0)
    s = s * s * s * (s * (s * 6.0 - 15.0) + 10.0)
    mpos[w, 0] = wpos[w, k] + (wpos[w, k + 1] - wpos[w, k]) * s
    a = wquat[w, k]
    b = wquat[w, k + 1]
    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0:
        b = -b
    mquat[w, 0] = wp.normalize(a * (1.0 - s) + b * s)
    goal = th_open[w]
    if wclose[w, k] == 1:
        goal = th_shut + 0.03
        if k > 0 and wclose[w, k - 1] == 0:
            goal = th_open[w] + (goal - th_open[w]) * s
    for j in range(2):
        q = qpos[w, qa]
        if j == 1:
            q = qpos[w, qb]
        ctrl[w, j] = wp.clamp(kp * (goal - q), -0.06, pinch)


def scatter(rng, sizes, mm_r=0.066):
    n = len(sizes); P = []; tr = 0
    while len(P) < n:
        p = rng.uniform(-mm_r, mm_r, 2); tr += 1
        gap = 0.0145 if tr < 50000 else 0.0125
        if np.hypot(*p) < mm_r and all(np.hypot(*(p - q)) > gap for q in P): P.append(p)
        if tr > 400000: P = []; tr = 0
    return np.array([[*(PLATES[0] + p), TOP + sizes[i, 2] + 2e-4, *quat_yaw(rng.uniform(0, 2 * np.pi))] for i, p in enumerate(P)])


def bean_yaw(q):
    """上から見た、豆の長い向き"""
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return np.arctan2(R[3], R[0])


class Player:
    def __init__(s, conf, rng, sizes):
        s.c, s.rng, s.sizes, s.log, s.n = conf, rng, sizes, [], 0
        k = np.arange(80); r = 0.052 * np.sqrt((k + .5) / 80); a = k * 2.39996
        s.drops = (np.stack([r * np.cos(a), r * np.sin(a)], 1))[np.random.default_rng(3).permutation(80)]
        p, R = base_pose([*PLATES[0], TOP + .07], conf["tilt"], HEADING0, conf["back"]); s.home = (p, quat_of(R))
        s.ban = {}

    def choose(s, xyz, quat, t):
        on = np.hypot(*(xyz[:, :2] - PLATES[0]).T) < PLATE_R - .003
        on &= (xyz[:, 2] > TOP) & (xyz[:, 2] < TOP + .02)
        ids = np.flatnonzero(on)
        if len(ids) == 0: return None
        turn = s.c["dh"][0] != s.c["dh"][1]
        hs = HEADING0 + np.radians(np.arange(s.c["dh"][0], s.c["dh"][1] + 1, 5)); best = None
        for i in ids:
            yaw = bean_yaw(quat[i]) + np.radians(s.rng.normal(0, ERR_YAW))
            for h in hs:
                n = np.array([-np.sin(h), np.cos(h)]); off = (s.c["gap"] / 2000 + R_ARM)
                d = 1.0
                for j in np.flatnonzero(xyz[:, 2] < TOP + .02):
                    if j == i: continue
                    v0 = xyz[j, :2] - xyz[i, :2]
                    if np.hypot(*v0) > .035: continue
                    yj = bean_yaw(quat[j]); u = np.array([np.cos(yj), np.sin(yj)])
                    for sg in (1, -1):
                        v = v0 - sg * n * off; a, b = v @ u, v @ [-u[1], u[0]]; L = np.hypot(a, b) + 1e-9
                        rad = 1 / np.sqrt((a / L / s.sizes[j, 0]) ** 2 + (b / L / s.sizes[j, 1]) ** 2)
                        d = min(d, L - rad - R_ARM)
                m = abs(np.degrees((yaw - h + np.pi / 2) % np.pi - np.pi / 2))
                edge = max(0, np.hypot(*(xyz[i, :2] - PLATES[0])) - .055)
                sc = min(d * 1000, 3.0) - (0.06 * m if turn else 0) - edge * 300 - 2.0 * s.ban.get(i, 0) + s.rng.uniform(0, .2)
                if best is None or sc > best[0]: best = (sc, i, h, m)
        return best

    def plan(s, t, xyz, quat, cur):
        b = s.choose(xyz, quat, t); c, S = s.c, s.c["sch"]
        if b is None:
            s.target = None; ts = t + np.arange(NWP) * .5; return ts, [cur[0]] * NWP, [cur[1]] * NWP, [0] * NWP
        _, i, h, m = b; s.target = i; s.t0 = t
        e = s.rng.normal(0, ERR_XY / 1.2533, 2) / 1000; ez = s.rng.normal(0, ERR_Z) / 1000
        P = xyz[i, :2] + e; zt = (s.sizes[i, 2] if c["z"] is None else c["z"]) + ez
        D = PLATES[1] + s.drops[s.n % 80]; hd = HEADING0 + np.clip(h - HEADING0, 0, np.radians(15)); s.drop = D
        U = .045
        W = [("ret", None, None, 0), ("down", (*P, U), h, 0), ("close", (*P, zt), h, 1), ("lift", (*P, zt), h, 1), ("hold", (*P, U), h, 1), ("carry", (*P, U), h, 1),
             ("low", (*D, U), hd, 1), ("rel", (*D, .013), hd, 0), ("up", (*D, .013), hd, 0), (None, (*D, U), hd, 0)]
        ts, ps, qs, cs = [], [], [], []; tt = t
        for name, p, hh, cl in W:
            if p is None: pp, qq = cur
            else:
                pp, R = base_pose([p[0], p[1], TOP + p[2]], c["tilt"], hh, c["back"]); qq = quat_of(R)
            ts.append(tt); ps.append(pp); qs.append(qq); cs.append(cl); tt += S[name] if name else 0
        s.t_check = ts[4]; s.checked = False; s.t_end = ts[-1]; s.mis = m; s.err = float(np.hypot(*e) * 1000)
        return ts, ps, qs, cs


def main(out, secs, nb, names, seed, dt=0.002, pinch=0.3, fps=30):
    rng = np.random.default_rng(seed); nw = len(names)
    sizes, masses, mus = sample_beans(rng, nb); pose0 = scatter(rng, sizes)
    mm = build(sizes, masses, mus, pose0, dt=dt, sleep=True); d = mujoco.MjData(mm)
    qa1, qa2 = (int(mm.joint(f"tw_{n}_hinge").qposadr[0]) for n in ("upper", "lower"))
    qb = np.array([mm.jnt_qposadr[mm.body(f"bean{i}").jntadr[0]] for i in range(nb)]); IDX = qb[:, None] + np.arange(7)
    pl = [Player(CONF[n], np.random.default_rng([seed, 7, k]), sizes) for k, n in enumerate(names)]
    d.qpos[:3] = d.mocap_pos[0] = pl[0].home[0] + [0, 0, .05]; d.qpos[3:7] = d.mocap_quat[0] = pl[0].home[1]
    for _ in range(int(1 / dt)): mujoco.mj_step(mm, d)              # 豆が落ち着くまで
    d.time = 0; d.qvel[:] = 0
    M = mjw.put_model(mm); D = mjw.put_data(mm, d, nworld=nw, nconmax=nb * 4 + 40, njmax=nb * 24 + 120)
    th = [theta_for_gap(p.c["gap"]) for p in pl]; q = np.tile(d.qpos, (nw, 1))
    for w, p in enumerate(pl): q[w, :3], q[w, 3:7], q[w, [qa1, qa2]] = p.home[0], p.home[1], th[w]
    D.qpos.assign(q.astype(np.float32)); D.mocap_pos.assign(q[:, None, :3].astype(np.float32)); D.mocap_quat.assign(q[:, None, 3:7].astype(np.float32))
    WT, WP = np.zeros((nw, NWP), np.float32), np.zeros((nw, NWP, 3), np.float32); WQ = np.zeros((nw, NWP, 4), np.float32); WC = np.zeros((nw, NWP), np.int32)
    aT, aP, aQ, aC = (wp.array(WT, dtype=float), wp.array(WP, dtype=wp.vec3), wp.array(WQ, dtype=wp.quat), wp.array(WC, dtype=int))
    thw = wp.array(np.array(th, np.float32), dtype=float); shut = theta_for_gap(0)
    def newplan(w, t, qq, cur):
        ts, ps, qs, cs = pl[w].plan(t, qq[w][IDX][:, :3].astype(float), qq[w][IDX][:, 3:].astype(float), cur)
        WT[w], WP[w], WQ[w], WC[w] = ts, ps, qs, cs
        aT.assign(WT); aP.assign(WP); aQ.assign(WQ); aC.assign(WC)
    qq = D.qpos.numpy()
    for w in range(nw): newplan(w, 0.0, qq, pl[w].home)
    n = int(secs / dt); every = int(round(1 / fps / dt)); rec = []; tr = time.time(); cnt = np.zeros(nw, int)
    def count(qq):
        x = qq[:, IDX]; return ((np.hypot(x[:, :, 0] - PLATES[1, 0], x[:, :, 1] - PLATES[1, 1]) < PLATE_R) & (x[:, :, 2] > TOP) & (x[:, :, 2] < TOP + .025))
    for i in range(n):
        t = i * dt
        if i % 10 == 0:
            qq = D.qpos.numpy()
            for w, p in enumerate(pl):
                if p.target is None:
                    if t > WT[w, -1]: newplan(w, t, qq, (WP[w, -1].astype(float), WQ[w, -1].astype(float)))
                    continue
                if not p.checked and t >= p.t_check:                # 持ち上げたあと、腕の開き具合で「はさめたか」を確かめる
                    p.checked = True
                    if qq[w, qa1] > shut - 0.004:
                        x = qq[w][IDX][p.target]
                        p.log.append(dict(t0=p.t0, t=t, r="miss", mis=p.mis, err=p.err)); p.ban[p.target] = p.ban.get(p.target, 0) + 1
                        newplan(w, t, qq, (WP[w, 4].astype(float), WQ[w, 4].astype(float)))
                elif t >= p.t_end:
                    on2 = count(qq)[w]; ok = bool(on2[p.target]); new = int(on2.sum()) - cnt[w]; cnt[w] = on2.sum()
                    p.log.append(dict(t0=p.t0, t=t, r="ok" if ok else "drop", new=int(new), mis=p.mis, err=p.err)); p.n += ok
                    newplan(w, t, qq, (WP[w, -1].astype(float), WQ[w, -1].astype(float)))
        if i % every == 0: rec.append(D.qpos.numpy().copy())
        wp.launch(drive5, dim=nw, inputs=[t, aT, aP, aQ, aC, NWP, thw, shut, pinch * GRIP_L, 2.0, D.qpos, qa1, qa2], outputs=[D.mocap_pos, D.mocap_quat, D.ctrl])
        mjw.step(M, D)
        if i % int(10 / dt) == 0:
            print(f"{t:5.0f}s 運んだ粒 {count(D.qpos.numpy()).sum(1).tolist()}  計算 {time.time()-tr:.0f}s", flush=True)
            save(out, rec, names, pl, count, sizes, qb, fps, D)
    save(out, rec, names, pl, count, sizes, qb, fps, D)
    c = count(D.qpos.numpy()).sum(1)
    for w, p in enumerate(pl):
        r = [l["r"] for l in p.log]; print(names[w], "粒", c[w], {k: r.count(k) for k in ("ok", "miss", "drop")}, "2粒以上", sum(l.get("new", 0) > 1 for l in p.log))


def save(out, rec, names, pl, count, sizes, qb, fps, D):
    np.savez(out + ".npz", rec=np.array(rec, np.float32), names=names, sizes=sizes, qb=qb, fps=fps)
    json.dump(dict(names=names, count=count(D.qpos.numpy()).sum(1).tolist(), log=[p.log for p in pl]), open(out + ".json", "w"), default=float)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), int(a[3]), a[4].split(","), int(a[5]), dt=float(a[6]) if len(a) > 6 else 0.002)
