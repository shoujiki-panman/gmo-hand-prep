"""腕が届く向きの地図。1つの姿勢から隣へ少しずつ広げるので、腕の形が急に飛ばず、滑らかにつながる範囲だけが残る。"""
from contest_pick import *
from collections import deque
import selfc
ikm.HI[1] = min(ikm.HI[1], np.radians(3.)); CLR = float(os.environ.get("CLR", .010))          # 肩は体の側へ入れない。腕と体のすき間は 10mm 以上
HS = np.arange(0, 360, 10); GR = np.array([[0, 0]] + [[.034 * np.cos(a), .034 * np.sin(a)] for a in np.arange(6) * np.pi / 3] + [[.062 * np.cos(a), .062 * np.sin(a)] for a in np.arange(8) * np.pi / 4])
def ikp(c, xy, z, h, q0, it=60):
    R = world_R(c["Rt"], c["sg"], np.radians(h), c["tilt"]); tip = c["rear"] + TW["L"] * c["Rt"][:, 0]; q, e, a = ikm.ik(np.array([xy[0], xy[1], TOP + z]) - R @ tip, R, q0, it); return q, e + a
def reach_map(c, tol=.3, jump=.7):
    """戻り値：使える[皿, 向き, 位置], 関節角[皿, 向き, 位置, 高さ]"""
    ok = np.zeros((2, len(HS), len(GR)), bool); Q = np.zeros((2, len(HS), len(GR), 2, 7)); best = None
    for s0 in range(0, 36, 3):                                         # 出発点：皿1の真ん中で届く向きのうち、いちばん広くつながる所
        b, q = best_ik(np.array([*PLATES[0], TOP + .02]) - world_R(c["Rt"], c["sg"], np.radians(HS[s0]), c["tilt"]) @ (c["rear"] + TW["L"] * c["Rt"][:, 0]), world_R(c["Rt"], c["sg"], np.radians(HS[s0]), c["tilt"]), 8, 90, .3)
        if b > .3 or selfc.clear(q) < CLR or (best is not None and best[0][0, s0, 0]): continue
        ok = np.zeros((2, len(HS), len(GR)), bool); Q = np.zeros((2, len(HS), len(GR), 2, 7)); seen = np.zeros(ok.shape, int); dq = deque([(0, s0, 0, q)]); seen[0, s0, 0] = 1
        while dq:
            p, h, g, q0, *fr = dq.popleft(); xy = PLATES[p] + GR[g]
            if fr:                                                      # 皿から皿へは、途中を8つに刻んで動かす
                for f in np.linspace(0, 1, 9)[1:]: q0, e1 = ikp(c, PLATES[fr[0]] * (1 - f) + PLATES[p] * f, .045, HS[h], q0)
                if e1 > tol: continue
            q1, e1 = ikp(c, xy, .045, HS[h], q0)
            if e1 > tol or np.abs(q1 - q0).max() > jump: continue
            q2, e2 = ikp(c, xy, .0021, HS[h], q1)
            if e2 > tol or np.abs(q2 - q1).max() > jump: continue
            if selfc.clear(q1) < CLR or selfc.clear(q2) < CLR: continue
            ok[p, h, g] = True; Q[p, h, g] = q1, q2; N = [(p, (h + 1) % 36, g), (p, (h - 1) % 36, g)] + [(p, h, k) for k in range(len(GR)) if k != g and np.linalg.norm(GR[k] - GR[g]) < .046] + ([(1 - p, h, 0)] if g == 0 else [])
            for n in N:
                if not ok[n] and seen[n] < 3: seen[n] += 1; dq.append((*n, q1) if n[0] == p else (*n, q1, p))
        if best is None or ok.sum() > best[0].sum(): best = (ok, Q)
    return best
def band(ok, w=5):
    """幅50度の中で、両方の皿がいちばん広く使える向きの真ん中（度）"""
    b = (-1, 0)
    for h0 in range(36): k = [(h0 + i) % 36 for i in range(w + 1)]; b = max(b, (min(ok[0][k].mean(), ok[1][k].mean()), h0 * 10 + 5 * w))
    return b[1] % 360, b[0]
def stand_search(c, M, hb):
    """置き台の場所：体に当たらず、皿の作業の向きへ滑らかにつながり、手首の回りがいちばん少ない所"""
    ok, Q = M; g = int(round(hb / 10)) % 36; qw = Q[0, g, 0, 0]; tip = c["rear"] + TW["L"] * c["Rt"][:, 0]; Rw = world_R(c["Rt"], c["sg"], np.radians(g * 10), c["tilt"]); pw = np.array([*PLATES[0], TOP + .06]) - Rw @ tip; qa, qb_ = quat_of(world_R(c["Rt"], c["sg"], 0, 0)), None; L = []
    for dh in (0, -15, 15, -30, 30, -45, 45, -60, 60, -75, 75):
        h = hb + dh; R = world_R(c["Rt"], c["sg"], np.radians(h), 0); U = np.array([np.cos(np.radians(h)), np.sin(np.radians(h)), 0]); V = np.array([-U[1], U[0], 0])
        for sx in np.arange(.30, .53, .04):
            for sy in np.arange(PLATES[0, 1] - .24, PLATES[1, 1] + .01, .04):
                cs = [np.array([sx, sy, 0]) + a * U + b * V for a in (-.066, 0, .066) for b in (-.022, .022)]
                if min(np.hypot(*(v[:2] - P)) for v in cs for P in PLATES) < PLATE_R + .012 or min(v[0] for v in cs) < .25: continue
                p1 = np.array([sx, sy, g1.TABLE_TOP + REST_H + W2]) - .06 * U - R @ c["rear"]; q = qw; good = True; far = 0
                for f in np.linspace(0, 1, 11)[1:]:                       # 皿の上の姿勢 → 置き台の上10cm
                    p = pw * (1 - f) + (p1 + [0, 0, .1]) * f + [0, 0, .05 * np.sin(np.pi * f)]; M_ = np.zeros(9); mujoco.mju_quat2Mat(M_, slerp(quat_of(Rw), quat_of(R), f)); q1, e, a = ikm.ik(p, M_.reshape(3, 3), q, 60)
                    if e + a > .5 or np.abs(q1 - q).max() > .8 or selfc.clear(q1, CLR + .001) < CLR: good = False; break
                    q = q1
                if not good: continue
                for z in (.05, 0): 
                    q1, e, a = ikm.ik(p1 + [0, 0, z], R, q, 60)
                    if e + a > .5 or selfc.clear(q1, CLR + .001) < CLR: good = False; break
                    q = q1
                if good: L.append((np.abs(q - qw).max(), h, sx, sy))
        if len(L) >= 4: break
    L.sort(); return L
if __name__ == "__main__":
    B = pickle.load(open(sys.argv[1], "rb"))
    for i in [int(x) for x in sys.argv[2].split(",")]:
        t = time.time(); ok, Q = reach_map(B[i][1]); print(i, "皿1", ok[0].sum(), "皿2", ok[1].sum(), f"{time.time()-t:.0f}s"); print("  皿1 全部の位置で可", HS[ok[0].all(1)], " どこかで可", HS[ok[0].any(1)]); print("  皿2 全部", HS[ok[1].all(1)], " どこか", HS[ok[1].any(1)])
