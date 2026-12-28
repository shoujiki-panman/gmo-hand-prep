"""固定なし：BrainCo Revo 2 の右手（Unitree公式モデル）が、指の接触と摩擦だけで板ばねのピンセットを持つ場面。

- ピンセットはどこにも固定しない（自由な剛体＋ばねのちょうつがい）。支えるのは指・手のひらとの接触だけ
- 指は6つのモーターぶんだけ動かす（先の関節は連動）。力の上限はモデルの値
- 形は本物に寄せて「平たい板」（前の試験は丸棒で、回って抜けていた）
"""
import os, numpy as np, mujoco, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
from scipy.spatial import ConvexHull
from rig import *            # 皿・豆・定数
from mujoco_warp._src import island as _isl
_isl.MAX_NV = 512

FING = ("thumb", "index", "middle", "ring", "pinky")
MAIN = ["right_thumb_metacarpal_joint", "right_thumb_proximal_joint", "right_index_proximal_joint", "right_middle_proximal_joint", "right_ring_proximal_joint", "right_pinky_proximal_joint"]
FMAX = [0.5, 1.1, 2.0, 2.0, 2.0, 2.0]                     # N·m（Unitree モデルの上限）
KP = 5.0
# ピンセット（m）。長さ12cm、幅9mm→先4mm、板厚1.5mm、先の開き（内側）、ばね
TW = dict(L=0.12, w=float(os.environ.get("TW_W", 0.0045)), wt=0.002, th=0.00075, Lt=0.035, gap=0.024, k=0.60, mass=0.006)
PAD_MU, PAD_TOR = 0.8, 0.004                               # 指先のゴムと金属の摩擦（仮）


def _hull_mesh(v, n=48):
    """当たり判定用に、部品の凸包を少ない点で近似する"""
    h = v[ConvexHull(v).vertices]
    pts = [h[np.argmax(np.linalg.norm(h - h.mean(0), axis=1))]]; d = np.linalg.norm(h - pts[0], axis=1)
    while len(pts) < min(n, len(h)):
        i = d.argmax(); pts.append(h[i]); d = np.minimum(d, np.linalg.norm(h - h[i], axis=1))
    return np.array(pts)


def _links():
    """手の各部品：親・位置・向き・関節軸・重さ・慣性・凸包（手のひら座標）"""
    m = g1.build_spec(props=False).compile(); out = []
    for b in range(m.nbody):
        n = m.body(b).name
        if n == "right_base_link" or (n.startswith("right_") and any(f in n for f in FING) and not n.endswith("_tip")):
            g = [i for i in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]) if m.geom_contype[i]][0]; k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = v @ R.reshape(3, 3).T + m.geom_pos[g]; j = m.body_jntadr[b]
            out.append(dict(name=n, parent=m.body(m.body_parentid[b]).name, pos=m.body_pos[b].copy(), quat=m.body_quat[b].copy(), mass=float(m.body_mass[b]), ipos=m.body_ipos[b].copy(),
                            inertia=m.body_inertia[b].copy(), iquat=m.body_iquat[b].copy(), hull=_hull_mesh(v, 90 if n == "right_base_link" else 48),
                            axis=m.jnt_axis[j].copy() if n != "right_base_link" else None, range=m.jnt_range[j].copy() if n != "right_base_link" else None))
    return out
LINKS = _links()


def add_hand(spec, tw=TW, pad_mu=PAD_MU):
    w = spec.worldbody
    w.add_body(name="wrist", mocap=True)
    bodies = {}
    for L in LINKS:
        if L["name"] == "right_base_link":
            b = w.add_body(name="hand", gravcomp=1); b.add_freejoint()
            b.mass, b.ipos, b.inertia, b.iquat = 0.4, L["ipos"], L["inertia"] * 1.6 + 2e-4, L["iquat"]; b.explicitinertial = True
        else:
            b = bodies[L["parent"]].add_body(name=L["name"], pos=L["pos"], quat=L["quat"], gravcomp=1)
            b.mass, b.ipos, b.inertia, b.iquat = L["mass"], L["ipos"], L["inertia"], L["iquat"]; b.explicitinertial = True
            jn = L["name"].replace("_link", "_joint")
            b.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=L["axis"], range=np.degrees(L["range"]).tolist(), damping=[0.05, 0, 0], armature=0.001, solref_limit=[.006, 1])
        bodies[L["name"]] = b
        me = spec.add_mesh(name="c_" + L["name"]); me.uservert = L["hull"].ravel().tolist()
        b.add_geom(name="c_" + L["name"], type=mujoco.mjtGeom.mjGEOM_MESH, meshname="c_" + L["name"], contype=4, conaffinity=0, condim=4, mass=0,
                   friction=[pad_mu, PAD_TOR, 0.0002], solref=[0.006, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2], priority=3)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="hand", name2="wrist", solref=[0.006, 1], data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0])
    for prox, (dist, mult) in g1.MIMIC.items():
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=dist, name2=prox, solref=[0.006, 1], data=[0, mult] + [0] * 10)
    for n, f in zip(MAIN, FMAX):
        a = spec.add_actuator(name="a_" + n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT); a.set_to_position(kp=KP); a.forcelimited = 1; a.forcerange = [-f, f]; a.ctrlrange = [-0.5, 2.2]
    # ピンセット：本体＝腕A（+c 側）、腕B（−c 側）は後ろの端のちょうつがい。座標は u=x（先の向き）, c=y（開く向き）, 幅=z
    t = tw; ang = np.arctan((t["gap"] / 2) / t["L"]) ; kw = dict(contype=8, conaffinity=4, condim=4, friction=[0.3, .003, .0002], solref=HARD_REF, solimp=HARD_IMP)
    A = w.add_body(name="tw_A"); A.add_freejoint()
    B = A.add_body(name="tw_B"); B.add_joint(name="tw_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], stiffness=[t["k"], 0, 0], damping=[0.004, 0, 0], armature=2e-6, range=np.degrees([-0.03, 2 * ang]).tolist(),
                                             solref_limit=HARD_REF, solimp_limit=HARD_IMP)
    L1 = t["L"] - t["Lt"]
    for b, sg in ((A, 1), (B, -1)):
        d = np.array([np.cos(sg * ang), np.sin(sg * ang), 0]); q = quat_yaw(sg * ang); off = np.array([0, sg * t["th"], 0])
        b.add_geom(name=f"tw_{'A' if sg > 0 else 'B'}_grip", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L1 / 2, t["th"], t["w"]], pos=(d * L1 / 2 + off).tolist(), quat=q.tolist(), mass=t["mass"] * .8, rgba=[.75, .77, .8, 1], **kw)
        b.add_geom(name=f"tw_{'A' if sg > 0 else 'B'}_tip", type=mujoco.mjtGeom.mjGEOM_BOX, size=[t["Lt"] / 2, t["th"], t["wt"]], pos=(d * (L1 + t["Lt"] / 2) + off).tolist(), quat=q.tolist(), mass=t["mass"] * .2, rgba=[.75, .77, .8, 1], priority=1, **kw)
    spec.add_exclude(bodyname1="tw_A", bodyname2="tw_B")
    # 持たせる瞬間だけ使う仮止め（すぐ外す。外したあとは接触だけ）
    e = spec.add_equality(name="setup", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="hand", name2="tw_A", solref=[0.006, 1], data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], active=True)
    return ang


def hand_model(dt=0.002, tw=TW, pad_mu=PAD_MU):
    spec = mujoco.MjSpec(); o = spec.option
    o.timestep, o.impratio, o.cone, o.integrator = dt, 50, mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtIntegrator.mjINT_EULER
    ang = add_hand(spec, tw, pad_mu); m = spec.compile(); return m, ang
