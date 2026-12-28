"""右腕7関節の逆運動学（手のひらの位置と向きを合わせる）。gmo-hand-prep と同じ G1＋BrainCo モデル。"""
from plan import *
import chopsticks_look as cl
KM = g1.build_spec(props=False, plates=tp.PLATES).compile(); KD = mujoco.MjData(KM)
J = tp.ARM_JOINTS; JQ = np.array([KM.joint(j).qposadr[0] for j in J]); JV = np.array([KM.joint(j).dofadr[0] for j in J])
LO = np.array([KM.joint(j).range[0] for j in J]); HI = np.array([KM.joint(j).range[1] for j in J]); BID = KM.body("right_base_link").id
START = np.array([-0.62, -0.30, 1.50, 0.30, 0.0, 0.70, -0.80])   # ひじを外に張り、前腕が体に当たらない姿勢（posture.py で探した）
cp.set_arm(KM, KD, np.array([cl.ARM_HOLD[j] for j in J])); START35 = KD.qpos[JQ].copy()   # 今の設定（35度）で使っている元の姿勢
MIDQ = (LO + HI) / 2
def ik(p, R, q0, iters=60, w=0.12, ref=None):
    ref = START if ref is None else ref
    q = q0.copy(); jp, jr = np.zeros((3, KM.nv)), np.zeros((3, KM.nv))
    for _ in range(iters):
        KD.qpos[JQ] = q; mujoco.mj_kinematics(KM, KD); mujoco.mj_comPos(KM, KD)
        ep = p - KD.xpos[BID]; E = R @ KD.xmat[BID].reshape(3, 3).T
        er = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        if np.linalg.norm(ep) < 2e-5 and np.linalg.norm(er) < 2e-4: break
        mujoco.mj_jacBody(KM, KD, jp, jr, BID); A = np.vstack([jp[:, JV], w * jr[:, JV]]); e = np.concatenate([ep, w * er])
        free = np.ones(7, bool); pull = 0.05 * (ref - q)
        for _k in range(3):                                            # 限界に来て、さらに外へ動こうとする関節は止め、残りの関節で解き直す（ひじの逃げを使う）
            F = A[:, free]; Ai = F.T @ np.linalg.inv(F @ F.T + 1e-7 * np.eye(6)); dq = np.zeros(7); dq[free] = Ai @ e + (np.eye(free.sum()) - Ai @ F) @ pull[free]
            stop = free & (((q >= HI - 1e-9) & (dq > 0)) | ((q <= LO + 1e-9) & (dq < 0)))
            if not stop.any() or free.sum() - stop.sum() < 5: break
            free &= ~stop
        q = np.clip(q + np.clip(dq, -.15, .15), LO, HI)
    KD.qpos[JQ] = q; mujoco.mj_kinematics(KM, KD); mujoco.mj_comPos(KM, KD)
    ep = p - KD.xpos[BID]; E = R @ KD.xmat[BID].reshape(3, 3).T
    return q, np.linalg.norm(ep) * 1000, np.degrees(np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1)))
