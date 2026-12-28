"""コンテストの机の上（皿2枚・炒り豆・ピンセット）を作り、NVIDIA Warp（MuJoCo Warp）で並列に動かす。

ピンセットの寸法・はさむ力・溶接の作りは gmo-hand-prep/sim/tweezers_pick.py と同じ値を使う。
変えた点：豆を球から「炒り大豆の実寸の楕円体」に（Tripod の実測 長さ12〜14・幅約9・厚み7〜8mm）、皿に縁をつけた。
"""
import numpy as np, mujoco, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
from hand_geom import tp, tl, cp, g1

HARD_REF, HARD_IMP = [0.004, 1], [0.95, 0.99, 0.001, 0.5, 2]
import os as _os
PLATES = np.array(tp.PLATES, float) + [float(_os.environ.get("PLATE_DX", 0)), float(_os.environ.get("PLATE_DY", -.08))]   # 皿1・皿2 の中心（m）。ずらすのは、ロボットの立ち位置を変えるのと同じ
tp.PLATES = [tuple(p) for p in PLATES]
PLATE_R, RIM_H = 0.075, 0.006                # 皿の半径・縁の高さ（仮。大会の皿は未公表）
TOP = tp.PLATE_TOP                           # 皿の面の高さ
R_ARM = tl.ARM_R
import os
NOSLIP = int(os.environ.get("NOSLIP", "0"))      # gmo-hand-prep は 2。0＋IMPRATIO 100 で成功数が一致し、ずっと速い
IMPRATIO = float(os.environ.get("IMPRATIO", "100"))
HAND_M, HAND_C = 0.4, np.array([0.0, 0.0, 0.05])   # 手の重さ（kg、仮）と重心
TIP_MU = 0.3                                  # ピンセットの先と皿の摩擦（金属と陶器、仮）。豆との摩擦は豆の側の値を使う
ARMATURE = 5e-4                              # 腕を押す指の慣性ぶん（仮）。これが無いと腕が軽すぎて、閉じきったときに2本がすり抜けた
tw = tp.Tw()
GRIP_L = tw.grip_arm                         # 支点→はさむ点
_c0 = tw.tip_gap * GRIP_L / tl.LENGTH        # 角度0のときの、はさむ点での中心間のすき間


def theta_for_gap(gap_mm, tip_r=R_ARM):
    """はさむ点での内側のすき間（mm）→ 腕1本の角度（−で開く）"""
    return -((gap_mm / 1000 + 2 * tip_r) - _c0) / (2 * GRIP_L)


def sample_beans(rng, n):
    """炒り大豆の半径（長さ・幅・厚み）と重さと摩擦。Tripod の5粒の実測の幅で乱数。"""
    s = np.stack([rng.uniform(12, 14, n), rng.uniform(8.5, 9.5, n), rng.uniform(7, 8, n)], 1) / 2000
    m = 4 / 3 * np.pi * s.prod(1) * rng.uniform(850, 1050, n)      # 0.35〜0.5 g ほど
    mu = rng.uniform(0.35, 0.6, n)                                  # 金属と豆の摩擦（仮）
    return s, m, mu


def build(sizes, masses, mus, poses, dt=0.002, sleep=False, tip_r=R_ARM):
    spec = mujoco.MjSpec()
    o = spec.option
    o.timestep, o.impratio, o.cone = dt, IMPRATIO, mujoco.mjtCone.mjCONE_ELLIPTIC
    o.integrator = mujoco.mjtIntegrator.mjINT_EULER
    o.noslip_iterations = NOSLIP
    if sleep:
        o.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        o.sleep_tolerance = 2e-3
    w = spec.worldbody
    hard = dict(solref=HARD_REF, solimp=HARD_IMP)
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .01], pos=[0.4, 0, g1.TABLE_TOP], contype=2, conaffinity=1, **hard)
    for k, (x, y) in enumerate(PLATES):
        w.add_geom(name=f"plate{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLATE_R, 0.004, 0], pos=[x, y, TOP - 0.004], contype=2, conaffinity=1, **hard)
        N = 28
        for i in range(N):
            a, b = 2 * np.pi * i / N, 2 * np.pi * (i + 1) / N
            p = [[x + PLATE_R * np.cos(t), y + PLATE_R * np.sin(t), TOP + RIM_H - 0.002] for t in (a, b)]
            w.add_geom(name=f"rim{k}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*p[0], *p[1]], size=[0.002, 0, 0], contype=2, conaffinity=1, **hard)
    # ピンセット（gmo-hand-prep と同じ：本体0.2kgを手のひらの位置へ溶接、2本の腕は後ろの端で回る）
    base = w.add_body(name="tw_base", gravcomp=1)
    base.add_freejoint()
    # 元は半径4mmの球（回しにくさがほぼ0）で、先端が皿に触れると手首ごと大きくずれた。手の大きさの箱にして、回りにくさを現実に寄せる
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=HAND_C.tolist(), size=[0.05, 0.04, 0.04], mass=HAND_M, contype=0, conaffinity=0)
    w.add_body(name="tw_target", mocap=True)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="tw_base", name2="tw_target",
                      solref=[0.005, 1], data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0])
    for name in ("upper", "lower"):
        rear, tip = tw.lines[name]
        d = (tip - rear) / np.linalg.norm(tip - rear)
        mid = tip - tp.TIP_LEN * d
        arm = base.add_body(name=f"tw_{name}", gravcomp=1)
        arm.add_joint(name=f"tw_{name}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, pos=rear.tolist(), axis=(tw.signs[name] * tw.axis).tolist(),
                      damping=tp.HINGE_DAMPING, armature=ARMATURE, range=np.degrees([-0.14, theta_for_gap(0, tip_r)]).tolist(), solref_limit=HARD_REF, solimp_limit=HARD_IMP)
        kw = dict(friction=[TIP_MU, 0.003, 0.0003], condim=4, contype=1, conaffinity=0)
        arm.add_geom(name=f"tw_{name}_thick", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*rear, *mid], size=[R_ARM, 0, 0], mass=0.005, **kw)
        arm.add_geom(name=f"tw_{name}_tip", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*mid, *tip], size=[tip_r, 0, 0], mass=0.005 * 0.002, priority=1, **hard, **kw)
        m = spec.add_actuator(name=f"tw_{name}_m", target=f"tw_{name}_hinge", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        m.set_to_motor(); m.ctrlrange = [-1, 1]
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="tw_upper_hinge", name2="tw_lower_hinge", data=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    spec.add_exclude(bodyname1="tw_upper", bodyname2="tw_lower")
    for i in range(len(sizes)):
        b = w.add_body(name=f"bean{i}", pos=poses[i][:3].tolist(), quat=poses[i][3:].tolist())
        b.add_freejoint()
        b.add_geom(name=f"bean{i}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=sizes[i].tolist(), mass=float(masses[i]), contype=1, conaffinity=3,
                   friction=[float(mus[i]), 0.003, 0.0003], condim=6, priority=2, **hard)
    m = spec.compile()
    return m


def quat_yaw(a):
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


@wp.kernel
def drive(t: wp.array(dtype=float), wt: wp.array2d(dtype=float), wpos: wp.array2d(dtype=wp.vec3), wquat: wp.array(dtype=wp.quat),
          wclose: wp.array2d(dtype=int), nwp: int, th_open: wp.array(dtype=float), th_shut: float, pinch: float, kp: float,
          qpos: wp.array2d(dtype=float), qa: int, qb: int,
          mpos: wp.array2d(dtype=wp.vec3), mquat: wp.array2d(dtype=wp.quat), ctrl: wp.array2d(dtype=float)):
    """世界1つぶんの動き：通過点をなめらかにつないで手の位置を決め、腕に「開く」か「一定の力ではさむ」トルクを出す。"""
    w = wp.tid()
    k = int(0)
    for i in range(nwp - 1):
        if t[w] >= wt[w, i]:
            k = i
    s = wp.clamp((t[w] - wt[w, k]) / wp.max(wt[w, k + 1] - wt[w, k], 1.0e-6), 0.0, 1.0)
    s = s * s * s * (s * (s * 6.0 - 15.0) + 10.0)
    mpos[w, 0] = wpos[w, k] + (wpos[w, k + 1] - wpos[w, k]) * s
    mquat[w, 0] = wquat[w]
    # 開き具合の狙い：はさむ段で開→閉へ動かし、力は pinch で頭打ち（豆に当たったら一定の力ではさみ続ける）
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
