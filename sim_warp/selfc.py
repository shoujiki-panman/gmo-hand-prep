"""右腕・右手が、胴体・脚・左腕・机に当たらないかを見る（いちばん狭いすき間、m）。"""
from pickup import *
_m, _d = ikm.KM, ikm.KD
_J = [_m.joint(j).id for j in ikm.J]; _b0 = _m.jnt_bodyid[_J[0]]                 # 右肩から先
def _chain(b, r):
    while b > 0:
        if b == r: return True
        b = _m.body_parentid[b]
    return False
_yaw, _el = _m.jnt_bodyid[_J[2]], _m.jnt_bodyid[_J[3]]
_A = [g for g in range(_m.ngeom) if _m.geom_contype[g] and _chain(_m.geom_bodyid[g], _yaw)]                       # 上腕から先
_B = [g for g in range(_m.ngeom) if _m.geom_contype[g] and not _chain(_m.geom_bodyid[g], _b0) and _m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and _m.geom_bodyid[g] > 0]
LEFT = [j for j in range(_m.njnt) if _m.joint(j).name.startswith("left_") and any(k in _m.joint(j).name for k in ("shoulder", "elbow", "wrist"))]
def left_pose(d, m, v=(.45, .25, 0., .55, 0., 0., 0.)):
    """左腕は体の左わきへ下ろしておく（右手の作業の邪魔をしない）"""
    for k, x in zip(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"), v): d.qpos[m.joint(f"left_{k}_joint").qposadr[0]] = x
left_pose(_d, _m)
def clear(q, lim=.05, who=False):
    _d.qpos[ikm.JQ] = q; mujoco.mj_kinematics(_m, _d); best, nm = lim, ""
    for a in _A:
        for b in _B:
            if np.linalg.norm(_d.geom_xpos[a] - _d.geom_xpos[b]) - _m.geom_rbound[a] - _m.geom_rbound[b] > best: continue
            x = mujoco.mj_geomDistance(_m, _d, a, b, best, None)
            if x < best: best, nm = x, _m.body(_m.geom_bodyid[a]).name + " / " + _m.body(_m.geom_bodyid[b]).name
    return (best, nm) if who else best
if __name__ == "__main__":
    print(len(_A), len(_B), sorted({_m.body(_m.geom_bodyid[b]).name for b in _B}))
    for n, q in (("下ろす", np.zeros(7)), ("START", ikm.START)): t = time.time(); print(n, clear(q, who=True), f"{(time.time()-t)*1000:.1f}ms")
    for r in (-20, -10, 0, 5, 10, 15, 20):                              # 肩の横の角度ごとに、当たらない割合
        rng = np.random.default_rng(0); x = [clear(np.array([rng.uniform(-1, .3), np.radians(r), rng.uniform(-.5, 1.6), rng.uniform(-.2, 1.), 0, 0, 0])) for _ in range(60)]; print("肩の横角度", r, "すき間8mm以上の割合 %.2f 最悪 %.0fmm" % (np.mean(np.array(x) > .008), min(x) * 1000))
