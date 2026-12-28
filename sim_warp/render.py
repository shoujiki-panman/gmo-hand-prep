"""Warp で計算した記録（npz）を、G1＋BrainCo の姿で動画にする。腕の角度は記録したピンセットの位置から逆運動学で求める。"""
import os, sys
if sys.platform.startswith("linux"): os.environ.setdefault("MUJOCO_GL", "egl")
from ik import *

FACE = {"upper": 1, "lower": -1}
class Scene:
    def __init__(s, sizes, w, h, seed=0, shadow=2048, arm_only=False, start=None):
        sp = g1.build_spec(props=False, plates=tp.PLATES)
        for g_ in list(sp.worldbody.geoms):
            if g_.type == mujoco.mjtGeom.mjGEOM_CYLINDER: sp.delete(g_)
            elif g_.type == mujoco.mjtGeom.mjGEOM_BOX: g_.rgba = [0.47, 0.36, 0.27, 1]
            elif g_.type == mujoco.mjtGeom.mjGEOM_PLANE: g_.rgba = [0.80, 0.82, 0.85, 1]
        sp.visual.global_.offwidth, sp.visual.global_.offheight = w, h
        sp.visual.quality.shadowsize = shadow; sp.visual.quality.offsamples = 4
        sp.visual.map.znear = 0.005
        sp.visual.headlight.ambient = [.32, .32, .33]; sp.visual.headlight.diffuse = [.35, .35, .35]; sp.visual.headlight.specular = [.1, .1, .1]
        W = sp.worldbody; rng = np.random.default_rng(seed)
        for k, (x, y) in enumerate(PLATES):
            W.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLATE_R, .004, 0], pos=[x, y, TOP - .004], rgba=[.96, .96, .95, 1])
            for i in range(56):
                a, b = 2 * np.pi * i / 56, 2 * np.pi * (i + 1.02) / 56
                W.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[x + PLATE_R * np.cos(a), y + PLATE_R * np.sin(a), TOP + RIM_H - .002, x + PLATE_R * np.cos(b), y + PLATE_R * np.sin(b), TOP + RIM_H - .002], size=[.002, 0, 0], rgba=[.93, .93, .92, 1])
        s.tool(W)
        for i, z in enumerate(sizes):
            b = W.add_body(name=f"v_bean{i}", mocap=True); c = np.array([.80, .58, .30]) * rng.uniform(.82, 1.1) + rng.normal(0, .015, 3)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=z.tolist(), rgba=[*np.clip(c, 0, 1), 1])
        s.m = sp.compile()
        if arm_only:                                     # 手元の映像では映らない脚・胴・左腕を描かない（速くするため）
            for i in range(s.m.ngeom):
                b = s.m.body(s.m.geom_bodyid[i]).name
                if s.m.geom_bodyid[i] and not b.startswith(("v_", "right_shoulder", "right_elbow", "right_wrist", "right_base", "right_thumb", "right_index", "right_middle", "right_ring", "right_pinky")): s.m.geom_rgba[i, 3] = 0
        s.d = mujoco.MjData(s.m); s.r = mujoco.Renderer(s.m, h, w); s.cam = mujoco.MjvCamera()
        s.jq = np.array([s.m.joint(j).qposadr[0] for j in J]); s.mc = {n: s.m.body("v_" + n).mocapid[0] for n in ("upper", "lower")}
        s.root = s.m.body('pelvis').id; s.root0 = (s.m.body_pos[s.root].copy(), s.m.body_quat[s.root].copy())
        s.mb = np.array([s.m.body(f"v_bean{i}").mocapid[0] for i in range(len(sizes))]); s.ref = START if start is None else start; s.q = s.ref.copy()
        for n, v in {'left_shoulder_pitch_joint': 0.25, 'left_shoulder_roll_joint': 0.22, 'left_elbow_joint': 0.9}.items(): g1.setj(s.m, s.d, n, v)   # 左腕は下ろしておく
    def tool(s, W):
        for n in ("upper", "lower"):
            r, t = tw.lines[n]; b = W.add_body(name="v_" + n, mocap=True)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*r, *t], size=[R_ARM, 0, 0], rgba=[.78, .80, .84, 1])
    def pose(s, qpos, qb, th_open):
        """qpos: Warp の1世界の状態 [本体7, 腕2, 豆...]"""
        p = qpos[:3].astype(float); q = qpos[3:7].astype(float); R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        e, a = s.arm(p, R)
        th = float(qpos[7]); g_ = np.clip(-1 + 2 * (th - th_open) / (theta_for_gap(0) - th_open), -1, 1)
        for n, v in tl.SHOW_POSE.items(): g1.setj(s.m, s.d, n, v + tp.FINGER_DELTA.get(n, 0) * g_)
        for n, sg in (("upper", 1), ("lower", -1)):
            rr = cp.rot(sg * tw.axis, float(qpos[7 if n == "upper" else 8])); rear = tw.lines[n][0]
            M = R @ rr; k = s.mc[n]; s.d.mocap_pos[k] = p + R @ (rear - rr @ rear); s.d.mocap_quat[k] = quat_of(M)
        x = qpos[qb[:, None] + np.arange(7)]; s.d.mocap_pos[s.mb] = x[:, :3]; s.d.mocap_quat[s.mb] = x[:, 3:]
        mujoco.mj_kinematics(s.m, s.d); mujoco.mj_comPos(s.m, s.d); mujoco.mj_camlight(s.m, s.d)
        return e, a
    def arm(s, p, R):
        s.q, e, a = ik(p, R, s.q, 40, ref=s.ref)
        if e > 1:                                        # 届かない・行き詰まったときは別の姿勢からも解いて、いちばん近いものを使う
            c = [(s.q, e, a)] + [ik(p, R, q0, 80, ref=q0) for q0 in (START35, START)]; s.q, e, a = min(c, key=lambda v: v[1])
        s.d.qpos[s.jq] = s.q; s.m.body_pos[s.root], s.m.body_quat[s.root] = s.root0
        if e > .3 or a > .3:                             # それでも届かない分は、体ごとずらして手元だけ正しい位置に映す（35度の設定だけで起きる）
            mujoco.mj_kinematics(s.m, s.d); b = s.m.body("right_base_link").id; Rb = s.d.xmat[b].reshape(3, 3); D = R @ Rb.T
            s.m.body_pos[s.root] = p + D @ (s.root0[0] - s.d.xpos[b]); q2 = np.zeros(4); mujoco.mju_mulQuat(q2, quat_of(D), s.root0[1]); s.m.body_quat[s.root] = q2
        return e, a
    def shot(s, look, dist, az, el):
        s.cam.lookat[:], s.cam.distance, s.cam.azimuth, s.cam.elevation = look, dist, az, el
        s.r.update_scene(s.d, s.cam); return s.r.render()
