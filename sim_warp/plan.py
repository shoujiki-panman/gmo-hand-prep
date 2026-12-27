"""手の姿勢（逆運動学から）と、1粒ぶんの動きの時間割。"""
from rig import *
import functools

# 1粒の時間割（秒）：戻る・下げる・はさむ・持ち上げる・止める・運ぶ・下げる・離す・上げる
NOW = dict(ret=1.0, down=1.0, close=0.6, lift=1.2, hold=1.0, carry=1.6, low=0.6, rel=0.5, up=0.5)   # gmo-hand-prep の今の時間割（計8.0秒）
def cyc(s): return sum(s.values())
def scaled(total):
    """止める時間をなくし、残りを縮めた時間割。はさむ・離すは縮めすぎない。"""
    s = dict(ret=1.0, down=0.7, close=0.35, lift=0.7, hold=0.0, carry=1.3, low=0.5, rel=0.25, up=0.4)
    f = 0.6; mv = [k for k in s if k not in ("close", "rel", "hold")]
    fix = s["close"] + s["rel"]
    k = (total - fix) / sum(s[m] for m in mv)
    for m in mv: s[m] *= k
    return s

HEADING0 = np.arctan2(0.33851668, 0.94096039)    # 元のピンセットの向き（真上から見て約20度）
_u0 = {k: (t - r) / np.linalg.norm(t - r) for k, (r, t) in tw.lines.items()}

def base_rot(tilt_deg, heading):
    """ピンセットが水平から tilt 下向き・heading の方位で、閉じる動きが水平になる手のひらの回転行列。"""
    m = _u0["upper"] + _u0["lower"]; m /= np.linalg.norm(m)            # 2本の真ん中の向き（手の座標）
    ax = tw.axis / np.linalg.norm(tw.axis); ax = ax - ax.dot(m) * m; ax /= np.linalg.norm(ax)
    c, s = np.cos(np.radians(tilt_deg)), np.sin(np.radians(tilt_deg))
    M = np.array([c * np.cos(heading), c * np.sin(heading), -s])
    up = np.array([0, 0, 1.0]) - M[2] * M; up /= np.linalg.norm(up)
    best = None
    A = np.column_stack([m, ax, np.cross(m, ax)])
    R = {sg: np.column_stack([M, sg * up, np.cross(M, sg * up)]) @ A.T for sg in (1, -1)}
    return R
def pick_sign():
    """腕の逆運動学が実際に取る姿勢（親指が上か下か）に合わせる。"""
    model = g1.build_spec(props=False, plates=tp.PLATES).compile(); data = mujoco.MjData(model)
    import chopsticks_look as cl
    q = np.array([cl.ARM_HOLD[j] for j in tp.ARM_JOINTS]); cp.set_arm(model, data, q); mujoco.mj_kinematics(model, data)
    b = model.body("right_base_link").id
    return np.sign((data.xmat[b].reshape(3, 3) @ tw.axis)[2])
SIGN = pick_sign()

def base_pose(point, tilt, heading, grip_back):
    """ピンセットのはさむ点（先端から grip_back 手前）の真ん中を point に置く、手の位置と向き。"""
    R = base_rot(tilt, heading)[int(SIGN)]
    mid = sum(t - grip_back * _u0[k] for k, (r, t) in tw.lines.items()) / 2
    return np.asarray(point) - R @ mid, R

def quat_of(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); return q

def one_pick(bean_xy, bean_h, drop_xy, sch, tilt, heading, back, start_xy=None, up_h=0.045, t0=0.0, drop_h=0.012):
    """1粒ぶんの通過点（時刻・はさむ点の位置・はさむか）。"""
    zt = TOP + bean_h; zu = TOP + up_h
    a = np.array([*(start_xy if start_xy is not None else bean_xy), zu])
    B, D = np.array([*bean_xy, 0]), np.array([*drop_xy, 0])
    z = lambda P, h: P + [0, 0, h]
    seq = [("ret", a, 0), ("down", z(B, zu), 0), ("close", z(B, zt), 1), ("lift", z(B, zt), 1), ("hold", z(B, zu), 1), ("carry", z(B, zu), 1),
           ("low", z(D, zu), 1), ("rel", z(D, TOP + drop_h), 0), ("up", z(D, TOP + drop_h), 0)]
    t, out = t0, []
    for name, p, c in seq:
        out.append((t, p, c, name)); t += sch[name]
    out.append((t, z(D, zu), 0, "end"))
    return out, t
