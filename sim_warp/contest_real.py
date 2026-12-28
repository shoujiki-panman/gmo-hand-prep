"""現実のばらつき（腕と指の遅れ・揺れ・摩擦・ばね・カメラの遅れと誤差・外からの力）を世界ごとに変えて、5分間を通しで走らせる。

  IMP=touch,lead,ff,reach python contest_real.py <出力名> <秒> <豆の数> <持ち方ファイル> <番号> <世界の数> <1粒の秒> <種>
使う工夫（IMP）。none なら前の版と同じ動き
touch    … 時間ではなく「指が触って、ピンセットの開きが縮み始めた」のを見て、つかみ終わりを決める
lead     … 腕の遅れを前もって測り、その分だけ早く指令を出す（測りまちがい20%込み）
ff       … 開きは指の角度で素早く合わせ、カメラはゆっくりした補正だけに使う
reach    … 腕が体に当たらず滑らかに届く向きの中から、豆の向きに合い、手首をなるべく回さないものを選ぶ。道すじ全体を腕7関節でたどれるかも確かめる
recenter … 【試したが不採用】握ったまま置き台に押し当てて、横滑りを戻す
regrasp  … 【試したが不採用】置き台に戻して持ち直す
環境変数：ENGINE=c（普通のMuJoCo・速い）/ warp（MuJoCo Warp・確認用）、REAL=0 でばらつきなし、TW_W=.007 で指の当たる板の幅を14mmに
"""
from contest_pick import *
IMP = os.environ.get("IMP", "touch,lead,ff,reach"); IMP = {"lead", "ff", "regrasp", "reach"} if IMP == "all" else set(IMP.split(","))
REAL = os.environ.get("REAL", "1") == "1"
RECEN, OVER = float(os.environ.get("RECEN", 2)), float(os.environ.get("OVER", .5))   # 横滑りがこれ（mm）を超えたら押し当てて戻す／押し込みすぎる量
DRIFT_MAX = float(os.environ.get("DRIFT_MAX", 9))                    # これ以上（mm）手の中でずれたら持ち直す

ENGINE = os.environ.get("ENGINE", "c")                               # c = 普通のMuJoCo（速い・探す用） / warp = MuJoCo Warp（確認用）
IMP = {"touch", "lead", "ff", "regrasp", "reach"} if os.environ.get("IMP") == "all" else IMP

class Arr:
    def __init__(s, a): s.a = a
    def numpy(s): return s.a
    def assign(s, b): s.a[:] = b
class Native:
    """世界を1つずつ普通のMuJoCoで進める。休んでいる豆は計算しない。"""
    def __init__(s, mm, q0, act, js, fr, gp, bp):
        import copy
        s.ms, s.ds = [], []; nw = len(q0); wake = {int(mm.body_treeid[mm.body(b).id]) for b in ("tw_A",)} | {int(mm.body_treeid[mm.jnt_bodyid[0]])}
        for w in range(nw):
            m = copy.copy(mm); m.jnt_stiffness[:] = js[w]; m.geom_friction[:] = fr[w]; m.actuator_gainprm[:] = gp[w]; m.actuator_biasprm[:] = bp[w]
            for t in wake: m.tree_sleep_policy[t] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
            d = mujoco.MjData(m); d.qpos[:] = q0[w]; d.eq_active[:] = act[w]; s.ms.append(m); s.ds.append(d)
        s.qpos = Arr(np.array(q0, float)); s.mocap_pos = Arr(np.zeros((nw, mm.nmocap, 3))); s.mocap_quat = Arr(np.zeros((nw, mm.nmocap, 4))); s.ctrl = Arr(np.zeros((nw, mm.nu))); s.xfrc_applied = Arr(np.zeros((nw, mm.nbody, 6))); s.xipos = Arr(np.zeros((nw, mm.nbody, 3)))
        s.on = np.ones(nw, bool)
    def step(s):
        for w, (m, d) in enumerate(zip(s.ms, s.ds)):
            if not s.on[w]: continue
            d.mocap_pos[:] = s.mocap_pos.a[w]; d.mocap_quat[:] = s.mocap_quat.a[w]; d.ctrl[:] = s.ctrl.a[w]; d.xfrc_applied[:] = s.xfrc_applied.a[w]; mujoco.mj_step(m, d); s.qpos.a[w] = d.qpos; s.xipos.a[w] = d.xipos

def reality(rng):
    if not REAL: return dict(mu=PAD_MU, kp=1., k=1., da=0., ta=1e-6, jit=0., df=0., tf=1e-6, dv=0., gn=0., tn=0., push=0., lead=1.)
    u = rng.uniform
    return dict(mu=u(.4, 1.0), kp=u(.8, 1.2), k=u(.8, 1.2), da=u(.02, .06), ta=u(.03, .08), jit=u(.2, .5), df=u(.01, .04), tf=u(.02, .05), dv=u(.06, .15), gn=.5, tn=.5, push=u(0, .15), lead=1 + rng.normal(0, .2))

DBG = os.environ.get("DBG"); ABL = os.environ.get("ABL")                                          # 調査用：世界ごとに要素を1つだけ入れる
def ablate(w):
    z = dict(mu=PAD_MU, kp=1., k=1., da=0., ta=1e-6, jit=0., df=0., tf=1e-6, dv=0., gn=0., tn=0., push=0., lead=1.)
    F = [dict(), dict(mu=.5), dict(kp=.8), dict(k=1.2), dict(da=.04, ta=.055), dict(jit=.35), dict(df=.025, tf=.035), dict(dv=.1), dict(gn=.5, tn=.5), dict(push=.1)]
    z.update(F[w % len(F)]); return z, F[w % len(F)]

import rmap
TILT0 = float(os.environ.get("TILT0", 75)); WBAND = .1; HALF = 25.       # ふだんの傾き（度）／ふだんの向きの幅（±25度）を超えた分の減点
def TILTS(c): return [c["tilt"]] + [float(t) for t in os.environ.get("TILTS", "85,65").split(",") if t and abs(float(t) - c["tilt"]) > 3]
WANG, WEDGE, WROT, OMAX = float(os.environ.get("WANG", .12)), 300., float(os.environ.get("WROT", .04)), float(os.environ.get("OMAX", 2.))   # 向きのずれ・ふち・回す量の減点、回す速さの上限（rad/s）
def head_of(q, s):
    """いまの手の向きのとき、ピンセットの先が向いている方角（度）"""
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(q, float)); u = s.g["sg"] * (R.reshape(3, 3) @ s.Rt[:, 1]); return float(np.degrees(np.arctan2(-u[0], u[1])))     # 真下に近い先の向きではなく、水平な「開く向き」から読む
class RealPlayer(FreePlayer):
    """豆の位置ごとに、腕が滑らかに届く向きの中から、豆の向きにいちばん合うものを選ぶ"""
    fail = __import__("collections").Counter(); qik = None; MAP = None; MAPS = None; hcur = None; tl0 = TILT0; HB = 0.
    def near(s, p, xy): return int(np.argmin(np.hypot(*(rmap.GR + PLATES[p] - xy).T)))
    def heads_at(s, p, xy, tl=None):
        o = (s.MAPS[tl] if tl else s.MAP)[0][p, :, s.near(p, xy)]; return [float(h) for h in rmap.HS[o]] + [float(h) + 5 for i, h in enumerate(rmap.HS) if o[i] and o[(i + 1) % 36]]
    def ok_ik(s, p, xy, z, h):
        R = world_R(s.Rt, s.g["sg"], h, s.g["tilt"]); hi = int(round(np.degrees(h) / 10)) % 36; g = s.near(p, xy); hi = hi if s.MAP[0][p, hi, g] else (hi + 1) % 36
        q, e, a = ikm.ik(np.array([*xy, TOP + z]) - R @ s.tcp, R, s.MAP[1][p, hi, g, 1], 60); return e + a < .5
    def choose(s, xyz, quat, t):
        if "reach" not in IMP: return super().choose(xyz, quat, t)
        on = (np.hypot(*(xyz[:, :2] - PLATES[0]).T) < PLATE_R - .003) & (xyz[:, 2] > TOP) & (xyz[:, 2] < TOP + .02); ids = np.flatnonzero(on)
        if len(ids) == 0: return None
        L = []; low = np.flatnonzero(xyz[:, 2] < TOP + .02); off = s.c["gap"] / 2000 + R_ARM
        for i in ids:
            yaw = np.degrees(ct.bean_yaw(quat[i])) + s.rng.normal(0, ct.ERR_YAW); HT = [(h, tl) for tl in s.MAPS for h in s.heads_at(0, xyz[i, :2], tl)]; H = np.array([h for h, _ in HT]); TL = np.array([tl for _, tl in HT])
            if len(H) == 0: continue
            m = np.abs((yaw - H + 90) % 180 - 90); pen = WANG * m + .02 * np.abs(TL - s.tl0) + (WROT * np.abs((H - s.hcur + 180) % 360 - 180) if s.hcur is not None else 0) + WBAND * np.maximum(0, np.abs((H - s.HB + 180) % 360 - 180) - HALF); nb = [j for j in low if j != i and np.hypot(*(xyz[j, :2] - xyz[i, :2])) < .035]; edge = max(0, np.hypot(*(xyz[i, :2] - PLATES[0])) - .055)
            for k in np.argsort(pen)[:8]:
                h = np.radians(H[k]); n = np.array([-np.sin(h), np.cos(h)]); d = 3.
                for j in nb:
                    yj = ct.bean_yaw(quat[j]); u = np.array([np.cos(yj), np.sin(yj)]); v0 = xyz[j, :2] - xyz[i, :2]
                    for sg in (1, -1): v = v0 - sg * n * off; a, b = v @ u, v @ [-u[1], u[0]]; l = np.hypot(a, b) + 1e-9; d = min(d, (l - 1 / np.sqrt((a / l / s.sizes[j, 0]) ** 2 + (b / l / s.sizes[j, 1]) ** 2) - R_ARM) * 1000)
                L.append((d - pen[k] - edge * WEDGE - 2. * s.ban.get(i, 0) + s.rng.uniform(0, .2), i, h, m[k], TL[k]))
        L.sort(key=lambda x: -x[0])
        for b in L[:12]:
            s.MAP = s.MAPS[b[4]]; s.g = dict(s.g, tilt=b[4])
            if all(s.ok_ik(0, xyz[b[1], :2], z, b[2]) for z in (.0021, .045)): s.fix_drop(); return b[:4]
        if not L: return None
        s.MAP = s.MAPS[L[0][4]]; s.g = dict(s.g, tilt=L[0][4]); s.fix_drop(); return L[0][:4]
    def fix_drop(s):                                                    # 置く場所も、選んだ傾きのまま届く所にする
        for _ in range(20):
            H = s.heads_at(1, PLATES[1] + s.drops[s.n % 80])
            if len(H) >= 4: s.dheads = [h - np.degrees(HEADING0) for h in H]; break
            s.drops = np.vstack([np.delete(s.drops, s.n % 80, 0), s.drops[s.n % 80]])
    path = None
    def start_q(s, t, cur):
        """いまの手の位置での腕の形。直前の道すじから。見失っていたら、地図の近い所から解き直す"""
        p, Rm = np.asarray(cur[0], float), np.zeros(9); mujoco.mju_quat2Mat(Rm, np.asarray(cur[1], float)); Rm = Rm.reshape(3, 3); tip = p + Rm @ s.tcp; C = [s.path[1][int(np.argmin(abs(s.path[0] - t)))]] if s.path else []
        k = int(np.argmin([np.hypot(*(tip[:2] - P)) for P in PLATES])); g = s.near(k, tip[:2]); h = int(round(s.hcur / 10)) % 36
        for M in [s.MAP] + list(s.MAPS.values()): C += [M[1][k, (h + d) % 36, g, 0] for d in (0, 1, -1, 2, -2) if M[0][k, (h + d) % 36, g]]
        for q0 in C:
            q, e, a = ikm.ik(p, Rm, q0, 60)
            if e + a < .5 and rmap.selfc.clear(q, rmap.CLR) >= rmap.CLR - .003: return q
        return None
    def path_ok(s, r, q, n=26):
        """動きの道すじ全体を、腕の形を飛ばさず、体に当てずにたどれるか"""
        ts, ps, qs, _ = r; T_, Q_ = [], []
        for x in np.linspace(ts[0], ts[-1], n):
            k = min(max(0, int(np.searchsorted(ts, x, side="right")) - 1), ct.NWP - 2); f = np.clip((x - ts[k]) / max(ts[k + 1] - ts[k], 1e-6), 0, 1); f = f * f * f * (f * (f * 6 - 15) + 10)
            p = np.asarray(ps[k]) + (np.asarray(ps[k + 1]) - np.asarray(ps[k])) * f; R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(slerp(np.asarray(qs[k]), np.asarray(qs[k + 1]), f), float)); q1, e, a_ = ikm.ik(p, R.reshape(3, 3), q, 50)
            why = "届かない" if e + a_ > .5 else "急すぎる" if np.abs(q1 - q).max() > .6 else "体に近い" if rmap.selfc.clear(q1, rmap.CLR) < rmap.CLR - .003 else None
            if why: s.seg = k; s.fail[(why, "戻る 下げる はさむ 上げる 止める 運ぶ 下ろす 離す 上がる".split()[k])] += 1; return None
            q = q1; T_.append(x); Q_.append(q)
        return np.array(T_), Q_
    def plan(s, t, xyz, quat, cur):
        if "reach" not in IMP: return s.plan1(t, xyz, quat, cur)
        ban0 = dict(s.ban); s.hcur = head_of(cur[1], s); q0 = s.start_q(t, cur); s.lost = getattr(s, "lost", 0) + (q0 is None)
        if DBG: print(f'   計画 {t:.1f} 向き{s.hcur:.0f} 出発', q0 is not None, 'つづき', bool(s.path), flush=True)
        nc = {}
        for k in range(26 if q0 is not None else 0):
            r = s.plan1(t, xyz, quat, cur)
            if s.target is None: s.ban = ban0; return r
            path = s.path_ok(r, q0)
            if path: s.path = path; s.checked = False; s.ban = ban0; return r
            s.drops = np.roll(s.drops, 1, 0)                                                      # 運ぶ途中で行き詰まるなら置く場所を変え、取りに行けないなら豆を変える
            nc[s.target] = nc.get(s.target, 0) + (1 if s.seg >= 5 else 9)
            if nc[s.target] >= 4: s.ban[s.target] = s.ban.get(s.target, 0) + 1.5
        s.nopath = getattr(s, "nopath", 0) + 1
        if DBG and s.nopath % 20 == 1: print(f"   {t:.0f}秒 道なし {s.nopath}", dict(s.fail), "いまの向き", round(s.hcur), "出発の関節", np.degrees(q0).round() if q0 is not None else None, flush=True); s.fail.clear()
        s.target = None; s.checked = False; s.ban = {i: ban0.get(i, 0) + .5 * (v - ban0.get(i, 0)) for i, v in s.ban.items()}                # 安全な道がなければ動かず、少し待って別の豆を選び直す
        return t + np.arange(ct.NWP) * .04, [cur[0]] * ct.NWP, [cur[1]] * ct.NWP, [0] * ct.NWP
    def plan1(s, t, xyz, quat, cur):
        s.hcur = head_of(cur[1], s)
        ts, ps, qs, cs = super().plan(t, xyz, quat, cur)
        if s.target is not None and "reach" in IMP:                    # 大きく回すときだけ時間をのばす
            ts = np.array(ts, float)
            for k in range(ct.NWP - 1):
                a = 2 * np.arccos(np.clip(abs(np.dot(qs[k], qs[k + 1])), 0, 1)); add = 1.875 * a / OMAX - (ts[k + 1] - ts[k])
                if add > 0 and k in (0, 5): ts[k + 1:] += add; s.t_check += add * (k < 4); s.t_end += add
        return ts, ps, qs, cs

def crowd(rng, sizes, masses, mus):
    """60粒より多いとき：押し合わせて並べ、物理の計算で1.5秒落ち着かせる"""
    n = len(sizes); P = rng.uniform(-.045, .045, (n, 2))
    for k in range(4000):
        V = P[:, None] - P[None]; D = np.hypot(V[..., 0], V[..., 1]) + np.eye(n); o = np.clip(.0112 - D, 0, None) * (1 - np.eye(n)); P += (V / D[..., None] * o[..., None]).sum(1) * .3; r = np.hypot(*P.T); P *= np.minimum(1, .066 / np.maximum(r, 1e-9))[:, None]
    pose = np.array([[*(PLATES[0] + p), TOP + sizes[i, 2] + .0005, *quat_yaw(rng.uniform(0, 2 * np.pi))] for i, p in enumerate(P)]); m = build_free(sizes, masses, mus, pose, sleep=False); d = mujoco.MjData(m); d.eq_active[m.equality("setup").id] = 0; d.qpos[:3] = [.3, -.6, 1.2]; d.mocap_pos[0] = d.qpos[:3]; d.qpos[QT:QT + 3] = [.3, -.45, 1.3]
    for _ in range(750): d.qvel[QT - 1:QT + 6] = 0; mujoco.mj_step(m, d)
    q = np.array([d.qpos[m.jnt_qposadr[m.body(f"bean{i}").jntadr[0]]:][:7] for i in range(n)]); print("皿の中", int((np.hypot(*(q[:, :2] - PLATES[0]).T) < PLATE_R).sum()), "/", n, "重なって高い豆", int((q[:, 2] > TOP + .007).sum()), flush=True); return q
def main(out, secs, nb, pick, nw, T, seed, dt=0.002, fps=30):
    CK = pick[0].get("ctl") or dict(gap_open=GAP_OPEN, press=1., squeeze=1., creep=.8, adapt=.012, settle=0.); GO_ = CK["gap_open"]
    rng = np.random.default_rng(seed); sizes, masses, mus = sample_beans(rng, nb); pose0 = ct.scatter(rng, sizes) if nb <= 60 else crowd(rng, sizes, masses, mus); c, hh, dh, pk = pick; RL = [reality(np.random.default_rng([seed, 99, w])) for w in range(nw)]
    if ABL: RL = [ablate(w)[0] for w in range(nw)]; print([ablate(w)[1] for w in range(nw)])
    mm = build_free(sizes, masses, mus, pose0, dt=dt); d = mujoco.MjData(mm); qb = np.array([mm.jnt_qposadr[mm.body(f"bean{i}").jntadr[0]] for i in range(nb)]); IDX = qb[:, None] + np.arange(7)
    if "reach" in IMP: RealPlayer.MAPS = {tl: rmap.reach_map(dict(c, tilt=tl)) for tl in TILTS(c)}; RealPlayer.MAP = RealPlayer.MAPS[c["tilt"]]
    es = mm.equality("setup").id; hk = mm.joint("tw_hinge").id; bA = mm.body("tw_A").id; pl = [RealPlayer(c, T, np.random.default_rng([seed, 7, k]), sizes, hh, dh) for k in range(nw)]
    rep = lambda a: np.repeat(np.array(a, np.float32)[None], nw, 0); js, fr, gp, bp = rep(mm.jnt_stiffness), rep(mm.geom_friction), rep(mm.actuator_gainprm), rep(mm.actuator_biasprm); hg = [g for g in range(mm.ngeom) if mm.geom(g).name.startswith("c_")]
    for w, r in enumerate(RL): js[w, hk] = c["k"] * r["k"]; fr[w, hg, 0] = r["mu"]; gp[w, :, 0] *= r["kp"]; bp[w, :, 1] *= r["kp"]
    q0 = np.zeros((nw, mm.nq), np.float32); use = np.array([0, 1] + [i in c["S"] for i in (1, 2, 3, 4)], bool); dpress = np.array([0, c["dt"]] + [c["df"]] * 4) * use * CK["press"]; dsq = np.array([0, c["sqt"]] + [c["sqf"]] * 4) * use * CK["squeeze"]; start = opened(c)
    hp, sx, sy = np.radians(pk[0]), pk[1], pk[2]; R0 = world_R(c["Rt"], c["sg"], hp, 0); Z0 = g1.TABLE_TOP + REST_H + W2 + 2e-4; U0 = np.array([np.cos(hp), np.sin(hp), 0]); o = np.array([sx, sy, 0]) - .06 * U0; O0 = np.array([o[0], o[1], Z0]); PA = O0 - R0 @ c["rear"]; QA = quat_of_(R0); UP = np.array([0, 0, 1.])
    mp = np.zeros((nw, 2, 3), np.float32); mq = np.zeros((nw, 2, 4), np.float32); mp[:, 1] = [o[0], o[1], g1.TABLE_TOP]; mq[:, 1] = quat_yaw(hp); PB, QB = [0] * nw, [0] * nw; tipnom = c["rear"] + TW["L"] * c["Rt"][:, 0]
    for w, p in enumerate(pl):
        p.Rt = c["Rt"]; p.tcp = tipnom.copy(); hB = HEADING0 + np.radians(min(p.heads, key=lambda h: abs((h + np.degrees(HEADING0) - pk[0] + 180) % 360 - 180))); PB[w], QB[w] = p.pose(np.array([*PLATES[0], TOP + .06]), hB); Tm = cp.rot(UP, hp + np.radians(rng.normal(0, 1.5))) @ np.diag([1., c["sg"], c["sg"]])
        d.qpos[:3], d.qpos[3:7] = PA + [0, 0, .06], QA; set_q(d, start); d.qpos[QT:QT + 3] = O0 + np.r_[rng.normal(0, .001, 2), 0]; d.qpos[QT + 3:QT + 7] = quat_of_(Tm); d.qpos[QH] = 0; q0[w] = d.qpos
    act = np.ones((nw, mm.neq), bool); act[:, es] = False
    if ENGINE == "warp":
        M = mjw.put_model(mm); D = mjw.put_data(mm, d, nworld=nw, nconmax=nb * 4 + 80, njmax=nb * 24 + 320); M.jnt_stiffness = wp.array(js, dtype=float); M.geom_friction = wp.array(fr, dtype=wp.vec3); M.actuator_gainprm = wp.array(gp, dtype=M.actuator_gainprm.dtype); M.actuator_biasprm = wp.array(bp, dtype=M.actuator_biasprm.dtype)
        D.qpos.assign(q0); D.qvel.zero_(); D.eq_active.assign(act); step = lambda: mjw.step(M, D)
    else: D = Native(mm, q0, act, js, fr, gp, bp); step = D.step
    TA, TB, TC_, TD, TE, READY = .55, 1.0, 1.4, 1.85, 2.85, 4.0
    NB_ = 128; BP = np.zeros((NB_, nw, 3)); BQ = np.zeros((NB_, nw, 4)); BC = np.zeros((NB_, nw, 6)); BO = np.zeros((NB_, nw, 26))          # 遅れを作るための記録
    aP = np.tile(PA + [0, 0, .06], (nw, 1)).astype(float); aQ = np.tile(QA, (nw, 1)).astype(float); aC = np.tile(start, (nw, 1)).astype(float); BP[:] = aP; BQ[:] = aQ; BC[:] = aC; BO[:] = q0[:, :26]
    ar = np.arange(nw); da = np.array([int(r["da"] / dt) for r in RL]); df = np.array([int(r["df"] / dt) for r in RL]); dv = np.array([int(r["dv"] / dt) for r in RL]); ka = np.array([dt / max(r["ta"], dt) for r in RL]); kf = np.array([dt / max(r["tf"], dt) for r in RL]); jit = np.array([r["jit"] for r in RL]) / 1000; gn = np.array([r["gn"] for r in RL]); tn = np.array([r["tn"] for r in RL]) / 1000; push = np.array([r["push"] for r in RL])
    LEAD = np.array([(r["da"] + r["ta"]) * r["lead"] for r in RL]) if "lead" in IMP else np.zeros(nw); JP = rng.uniform(0, 6.28, (nw, 3, 3)); JF = rng.uniform(4, 11, (nw, 3, 3)); nrng = np.random.default_rng([seed, 5]); XF = np.zeros((nw, mm.nbody, 6), np.float32); PF = np.zeros((nw, 3))
    tr_ = []; mode = ["pick"] * nw; t0 = np.zeros(nw); hold = np.tile(start, (nw, 1)); held = np.zeros(nw, bool); go = np.zeros(nw); go14 = np.full(nw, np.nan); slope = np.full(nw, -20.); shut = np.zeros(nw, bool); clo = [None] * nw; base = [None] * nw; putfrom = [None] * nw; tg = np.tile(start, (nw, 1)).astype(float); nreg = np.zeros(nw, int); bad = np.zeros(nw, int); gm = np.full(nw, 24.); lastopen = np.zeros(nw); soft = np.zeros(nw, bool); cl = np.zeros(nw); twait = np.zeros(nw); ntouch = np.zeros(nw, int); qold = np.zeros((nw, 6)); LIM = np.array([.5, .08, .08, .08, .08, .08]) / KP
    WT = np.zeros((nw, ct.NWP)); WP = np.zeros((nw, ct.NWP, 3)); WQ = np.zeros((nw, ct.NWP, 4)); WC = np.zeros((nw, ct.NWP), int); rec = []; n = int(secs / dt); every = int(round(1 / fps / dt)); tr = time.time(); cnt = np.zeros(nw, int)
    def count(qq): x = qq[:, IDX]; return (np.hypot(x[:, :, 0] - PLATES[1, 0], x[:, :, 1] - PLATES[1, 1]) < PLATE_R) & (x[:, :, 2] > TOP) & (x[:, :, 2] < TOP + .025)
    def sm(x): x = np.clip(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10)
    def new(w, t, qq, ob, cur): p = pl[w]; p.sense(ob[w]); p.tcp = p.tcp + nrng.normal(0, tn[w], 3); a = p.plan(t, qq[w][IDX][:, :3].astype(float), qq[w][IDX][:, 3:].astype(float), cur); WT[w], WP[w], WQ[w], WC[w] = a
    np.save(out + "_stand.npy", np.array([[o[0], o[1], hp]] * nw)); json.dump(RL, open(out + "_real.json", "w"))
    dP, dQ = aP.copy(), aQ.copy()                                       # 指令（理想）の手の位置と向き
    for i in range(n):
        t = i * dt; qq = D.qpos.numpy(); BO[i % NB_] = qq[:, :26]; ob = BO[(i - np.minimum(dv, i)) % NB_, ar]                         # カメラで見える状態（遅れあり）
        if DBG and i % 50 == 0 and t < 5: tr_.append((t, t - t0, gm.copy(), go.copy(), ob[:, QT+2].copy(), qq[:, QM].copy(), tg.copy()))
        if i % 15 == 0: gm = 2 * TW["L"] * np.sin(np.clip(2 * ANG - ob[:, QH], -.1, .4) / 2) * 1000 + nrng.normal(0, 1, nw) * gn        # カメラ30Hzぶんの開きの測定
        for w, p in enumerate(pl):
            tau = t - t0[w]; te = t + LEAD[w]; close = False; free = False
            if p.dead:
                if ENGINE != "warp": D.on[w] = False
                tg[w] = hold[w] + dpress; continue
            if mode[w] == "put":                                       # 置き台へ戻す
                P0, Q0_, Pu, Qu = putfrom[w]; x = te - t0[w]
                if x < 1.3: s = sm(x / 1.3); dP[w] = P0 * (1 - s) + (Pu + [0, 0, .06]) * s + [0, 0, .03 * np.sin(np.pi * s)]; dQ[w] = slerp(Q0_, Qu, s)
                elif x < 1.95: dP[w] = Pu + [0, 0, .06 * (1 - sm((x - 1.3) / .55))]; dQ[w] = Qu
                elif x < 2.5: dP[w] = Pu
                else: s = sm((x - 2.5) / .5); dP[w] = Pu * (1 - s) + (PA + [0, 0, .06]) * s; dQ[w] = slerp(Qu, QA, s)
                if tau > 2.1: s = sm((tau - 2.1) / .35); tg[w] = (hold[w] + dpress + dsq * go[w]) * (1 - s) + start * s; free = True
                if tau > 3.15: mode[w] = "pick"; t0[w] = t; held[w] = False; go[w] = 0; go14[w] = np.nan
            elif mode[w] == "press":                                    # 握ったまま置き台に押し当て、手の中で滑らせて元の位置へ戻す
                P0, Q0_, Pu, Qu = putfrom[w]; x = te - t0[w]; up = Pu + [0, 0, .05]
                if x < 1.2: s = sm(x / 1.2); dP[w] = P0 * (1 - s) + up * s + [0, 0, .03 * np.sin(np.pi * s)]; dQ[w] = slerp(Q0_, Qu, s)
                elif x < 2.0: dP[w] = Pu + [0, 0, .05 * (1 - sm((x - 1.2) / .8))]; dQ[w] = Qu
                elif x < 2.25: dP[w] = Pu
                elif x < 2.65: dP[w] = Pu + [0, 0, .05 * sm((x - 2.25) / .4)]
                else: s = sm((x - 2.65) / 1.0); dP[w] = up * (1 - s) + PB[w] * s + [0, 0, .04 * np.sin(np.pi * s)]; dQ[w] = slerp(Qu, QB[w], s)
                if tau > 3.65 + RL[w]["da"] + RL[w]["ta"]: mode[w] = "work"; p.path = None; p.sense(ob[w]); new(w, t, qq, ob, (PB[w].copy(), QB[w].copy()))
            elif mode[w] == "pick":
                x = te - t0[w]
                if x < TD: dP[w] = PA + [0, 0, .06 * (1 - sm(x / TA * 1.02)) + .10 * sm((x - TC_) / (TD - TC_))]; dQ[w] = QA
                else: s = sm((x - TD) / (TE - TD)); dP[w] = (PA + [0, 0, .10]) * (1 - s) + PB[w] * s + [0, 0, .05 * np.sin(np.pi * s)]; dQ[w] = slerp(QA, QB[w], s)
                if tau < TA: tg[w] = start; free = True
                elif tau < TB and "touch" in IMP:                         # 触って止まるまで待つ（時間では決めない）。力の上限は手の側で効くので遅れない
                    cl[w] = min(cl[w] + (1.7 if cl[w] < .35 else CK["creep"]) * dt, 1.0); r = start + cl[w] * use; tg[w] = r; soft[w] = True; free = True   # 開きが縮み始めた＝両側の指が触った
                    if gm[w] < 22 and cl[w] > .1: t0[w] = t - TB
                    elif cl[w] >= 1.0 and twait[w] > 1.5: t0[w] = t - TB
                    elif tau > TB - .03: t0[w] += dt; twait[w] += dt
                elif tau < TB: r = start + (min((tau - TA) / ((TB - TA) * .8), 1) * .75) * use; lim = np.array([.5, .08, .08, .08, .08, .08]) / KP; tg[w] = np.where(use, np.minimum(r, qq[w, QM] + lim), start); free = True
                elif not held[w]: soft[w] = False; cl[w] = 0; twait[w] = 0; ntouch[w] = 0; held[w] = True; hold[w] = np.where(use, qq[w, QM] - (.0105 * max(0, 24 - gm[w]) if 'touch' in IMP else 0), start)
                close = TE - .4 < tau < TE - .02
                if abs(tau - (TE - .04)) < dt / 2: clo[w] = tips(ob[w]), go[w], gm[w]
                if tau > READY:
                    A, B, O = tips(ob[w]); a, b, _ = clo[w][0]; p.dv = (a + b) / 2 - (A + B) / 2; ok = np.linalg.norm((A + B) / 2 - tipnom) < .06 and ob[w][QT + 2] > TOP
                    if not ok: p.dead = round(t, 2); p.log.append(dict(t=t, r="tool")); print(f"   世界{w}: {t:.1f}秒 つかみそこねた 開き{gm[w]:.0f} 高さ{(ob[w][QT+2]-TOP)*1000:.0f} ずれ{np.linalg.norm((A+B)/2-tipnom)*1000:.0f}mm", flush=True); continue
                    go14[w] = go[w]; p.sense(ob[w]); base[w] = p.tcp.copy(), p.Rt.copy(), O.copy(); mode[w] = "work"; bad[w] = 0
                    if nreg[w] == 0: print(f"   世界{w}: 自分でつかめた（開き {gm[w]:.0f}mm、摩擦 {RL[w]['mu']:.2f}）", flush=True)
                    new(w, t, qq, ob, (dP[w].copy(), dQ[w].copy()))
            else:
                if i % 5 == 0:
                    A, B, O = tips(qq[w]); again = False
                    if np.linalg.norm((A + B) / 2 - p.tcp) > .045 or not np.isfinite(qq[w]).all(): p.dead = round(t, 2); p.log.append(dict(t=t, r="tool")); print(f"   世界{w}: {t:.1f}秒でピンセットを落とした", flush=True); continue
                    if p.target is None:
                        if t > WT[w, -1]: new(w, t, qq, ob, (WP[w, -1], WQ[w, -1]))
                    elif not p.checked and t >= p.t_check + RL[w]["dv"]:
                        p.checked = True
                        if gm[w] < 4.5: p.log.append(dict(t0=p.t0, t=t, r="miss", mis=p.mis, err=p.err, gap=p.gap_now)); p.ban[p.target] = p.ban.get(p.target, 0) + 1; bad[w] += 1; again = True; cur = (dP[w].copy(), dQ[w].copy())
                    elif t >= p.t_end:
                        on = count(qq)[w]; ok = bool(on[p.target]); nn = int(on.sum()) - cnt[w]; cnt[w] = on.sum(); p.log.append(dict(t0=p.t0, t=t, r="ok" if ok else "drop", new=int(nn), mis=p.mis, err=p.err, gap=p.gap_now, tcp=p.tcp.tolist())); p.n += ok; bad[w] = 0 if ok else bad[w] + 1; again = True; cur = (WP[w, -1].copy(), WQ[w, -1].copy())
                    if again and "recenter" in IMP and t < secs - 9:
                        _, _, O = tips(ob[w]); dn = -c["sg"] * float((O - base[w][2]) @ c["Rt"][:, 2]) * 1000 + nrng.normal(0, .4)
                        if dn > RECEN: Rp = world_R(c["Rt"], c["sg"], hp, 0); a_, b_ = Rp @ O, Rp @ base[w][2]; putfrom[w] = cur[0], cur[1], O0 - np.array([a_[0], a_[1], b_[2] + OVER / 1000]), quat_of_(Rp); mode[w] = "press"; t0[w] = t; nreg[w] += 1; p.log.append(dict(t=t, r="regrasp", dn=dn)); again = False; p.target = None
                    if again:
                        new(w, t, qq, ob, cur); drift = np.linalg.norm(p.tcp - base[w][0]) * 1000; turn = np.degrees(np.arccos(np.clip(p.Rt[:, 1] @ base[w][1][:, 1], -1, 1)))
                        if "regrasp" in IMP and (drift > DRIFT_MAX or turn > 14 or bad[w] >= 3) and t < secs - 14:
                            _, _, O = tips(ob[w]); Rp = world_R(p.Rt, c["sg"], hp, 0); putfrom[w] = cur[0], cur[1], O0 + [0, 0, .0006] - Rp @ O, quat_of_(Rp); mode[w] = "put"; t0[w] = t; nreg[w] += 1; p.log.append(dict(t=t, r="regrasp", drift=float(drift), turn=float(turn), bad=int(bad[w]))); close = False
                if mode[w] == "work":
                    k = min(max(0, np.searchsorted(WT[w], te, side="right") - 1), ct.NWP - 2); s = sm((te - WT[w, k]) / max(WT[w, k + 1] - WT[w, k], 1e-6)); dP[w] = WP[w, k] + (WP[w, k + 1] - WP[w, k]) * s; dQ[w] = slerp(WQ[w, k], WQ[w, k + 1], s)
                    k = min(max(0, np.searchsorted(WT[w], t, side="right") - 1), ct.NWP - 2); close = bool(WC[w, k])
            if not free and held[w]:
                if close: go[w] = min(go[w] + dt / .22, 1.0); shut[w] = True; lastopen[w] = t
                elif "ff" in IMP and np.isfinite(go14[w]):               # 指の角度の目標（前に14mmだった所）へ、行き過ぎずに戻す。カメラは止まってからゆっくり
                    go[w] += np.clip(go14[w] - go[w], -3 * dt, 3 * dt)
                    if t - lastopen[w] > .45 + RL[w]["dv"] and i % 15 == 0: go14[w] = np.clip(go14[w] + CK["adapt"] * (gm[w] - GO_), -1.2, .9)
                else: g_ = .15 if "ff" in IMP else .6; go[w] = np.clip(go[w] + dt * np.clip(g_ * (gm[w] - GO_), -3, 3), -1.2 if "touch" in IMP else -.6, 1.0)
                tg[w] = hold[w] + dpress + dsq * go[w]
        # 遅れと揺れ
        BP[i % NB_], BQ[i % NB_], BC[i % NB_] = dP, dQ, tg; xP = BP[(i - np.minimum(da, i)) % NB_, ar]; xQ = BQ[(i - np.minimum(da, i)) % NB_, ar]; xC = BC[(i - np.minimum(df, i)) % NB_, ar]
        aP += (xP - aP) * ka[:, None]; sg = np.sign((xQ * aQ).sum(1)); aQ += (xQ * sg[:, None] - aQ) * ka[:, None]; aQ /= np.linalg.norm(aQ, axis=1)[:, None]; aC += (xC - aC) * kf[:, None]
        mp[:, 0] = aP + (np.sin(JF * 6.283 * t + JP).sum(2) / 1.22) * jit[:, None]; mq[:, 0] = aQ; D.mocap_pos.assign(mp); D.mocap_quat.assign(mq); D.ctrl.assign(np.where(soft[:, None], np.minimum(aC, qq[:, QM] + LIM), aC).astype(np.float32))
        if i % 100 == 0 and push.any(): PF = nrng.normal(0, 1, (nw, 3)); PF *= (push * (nrng.random(nw) < .35) * held * np.array([m_ != 'pick' or t - t0[w_] > 2.0 for w_, m_ in enumerate(mode)]))[:, None] / np.linalg.norm(PF, axis=1)[:, None]
        if push.any() and i % 5 == 0:
            PF = PF * held[:, None]; w_, x_, y_, z_ = qq[:, QT + 3:QT + 7].T; ux = np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_), 2 * (x_ * z_ - w_ * y_)], 1); XF[:, bA, :3] = PF; XF[:, bA, 3:] = np.cross(qq[:, QT:QT + 3] + ux * TW["L"] - D.xipos.numpy()[:, bA], PF); D.xfrc_applied.assign(XF)
        if i % every == 0: rec.append(qq.copy())
        step()
        if i % int(20 / dt) == 0: print(f"{t:5.0f}s 運んだ粒 {count(D.qpos.numpy()).sum(1).tolist()} 持ち直し {nreg.tolist()}  計算 {time.time()-tr:.0f}s", flush=True); ct.save(out, rec, [f"w{k}" for k in range(nw)], pl, count, sizes, qb, fps, D)
        if all(p.dead for p in pl): break
    ct.save(out, rec, [f"w{k}" for k in range(nw)], pl, count, sizes, qb, fps, D); e = count(D.qpos.numpy()).sum(1)
    for w, p in enumerate(pl): r = [l["r"] for l in p.log]; print(w, "結果 粒", e[w], {k: r.count(k) for k in ("ok", "miss", "drop", "regrasp", "tool")}, "落とした", p.dead, "待ち", getattr(p, "nopath", 0), "見失い", getattr(p, "lost", 0), "| 摩擦 %.2f 腕の遅れ %.0fms 外力 %.2fN" % (RL[w]["mu"], (RL[w]["da"] + RL[w]["ta"]) * 1000, RL[w]["push"]))
    if DBG: pickle.dump(tr_, open(out + "_tr.pkl", "wb"))
    print("平均", e.mean(), "最小", e.min(), "落とした世界", sum(p.dead is not None for p in pl), "/", nw)
if __name__ == "__main__":
    a = sys.argv; B = sorted(pickle.load(open(a[4], "rb")), key=lambda x: x[0]); c = dict(B[int(a[5])][1]); c["ctl"] = B[int(a[5])][2] if isinstance(B[int(a[5])][2], dict) and "gap_open" in B[int(a[5])][2] else None; 
    c["tilt"] = TILT0; M = rmap.reach_map(c); hb, _ = rmap.band(M[0]); P = rmap.stand_search(c, M, hb); RealPlayer.HB = hb; print("使う工夫", IMP or "なし", "ばらつき", REAL, "皿", PLATES.round(2).tolist(), "作業の向き %d±%d度" % (hb, HALF), "置き台", [np.round(x, 2).tolist() for x in P[:3]])
    h0 = np.degrees(HEADING0); H = [hb - h0]; main(a[1], float(a[2]), int(a[3]), (c, H, H, P[0][1:]), int(a[6]), float(a[7]), int(a[8]))
