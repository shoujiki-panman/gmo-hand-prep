"""固定なし版の記録を、G1＋BrainCo の姿で映す。指の角度もピンセットの位置も、計算した記録そのまま。"""
from render import *
from handrig import TW, MAIN
import handrig
ANG = np.arctan((TW["gap"] / 2) / TW["L"]); QT = 18; QH = 25
JH = ["right_thumb_metacarpal_joint", "right_thumb_proximal_joint", "right_thumb_distal_joint"] + [f"right_{f}_{p}_joint" for f in ("index", "middle", "ring", "pinky") for p in ("proximal", "distal")]
class FreeScene(Scene):
    def __init__(s, sizes, w, h, stand=None, **k):
        s.free = True; s.stand = stand; super().__init__(sizes, w, h, **k)
        s.jh = np.array([s.m.joint(j).qposadr[0] for j in JH])
    def tool(s, W):
        if s.stand is not None:                          # ピンセット置き（位置 x,y・向き・高さ・台2本）
            (x, y, a), hh, rails = s.stand; b = W.add_body(name="stand", pos=[x, y, 0.72], quat=quat_yaw(a).tolist())
            for r0, th in rails: b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[th, .02, hh / 2], pos=[r0, 0, hh / 2], rgba=[.20, .45, .62, 1])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(rails[1][0] - rails[0][0]) / 2, .02, .0012], pos=[(rails[0][0] + rails[1][0]) / 2, 0, .0012], rgba=[.20, .45, .62, 1])
        L1 = TW["L"] - TW["Lt"]
        for n, sg in (("upper", 1), ("lower", -1)):
            b = W.add_body(name="v_" + n, mocap=True); d = np.array([1., 0, 0]); off = np.array([0, sg * TW["th"], 0])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L1 / 2, TW["th"], TW["w"]], pos=(d * L1 / 2 + off).tolist(), rgba=[.62, .67, .74, 1])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[TW["Lt"] / 2, TW["th"], TW["wt"]], pos=(d * (L1 + TW["Lt"] / 2) + off).tolist(), rgba=[.62, .67, .74, 1])
            if sg > 0: b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.006, .0016, TW["w"]], pos=[.004, 0, 0], rgba=[.50, .55, .62, 1])
    def pose(s, qpos, qb, *_):
        p = qpos[:3].astype(float); R = np.zeros(9); mujoco.mju_quat2Mat(R, qpos[3:7].astype(float) / np.linalg.norm(qpos[3:7])); R = R.reshape(3, 3)
        e, a = s.arm(p, R); s.d.qpos[s.jh] = qpos[7:18]
        Rt = np.zeros(9); mujoco.mju_quat2Mat(Rt, qpos[QT + 3:QT + 7].astype(float) / np.linalg.norm(qpos[QT + 3:QT + 7])); Rt = Rt.reshape(3, 3)
        for n, an in (("upper", ANG), ("lower", -ANG + float(qpos[QH]))):
            c, z = np.cos(an), np.sin(an); M = Rt @ np.array([[c, -z, 0], [z, c, 0], [0, 0, 1]]); k = s.mc[n]; s.d.mocap_pos[k] = qpos[QT:QT + 3]; s.d.mocap_quat[k] = quat_of(M)
        x = qpos[qb[:, None] + np.arange(7)]; s.d.mocap_pos[s.mb] = x[:, :3]; s.d.mocap_quat[s.mb] = x[:, 3:]
        mujoco.mj_kinematics(s.m, s.d); mujoco.mj_comPos(s.m, s.d); mujoco.mj_camlight(s.m, s.d); return e, a
