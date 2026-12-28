"""手の動きの自然さを測る：1粒ごとの手首の回り・行ったり来たり・腕と体の当たり。 python natural.py out/名前 世界"""
from contest_pick import *
from scipy.ndimage import gaussian_filter1d
np.set_printoptions(precision=1,suppress=True,linewidth=200)
def heads(rec):
    o=[]
    for q in rec: M=np.zeros(9); mujoco.mju_quat2Mat(M,q[3:7].astype(float)); M=M.reshape(3,3); o.append(np.arctan2(M[1,0]*0+M[1,1],M[0,1]))   # 手の横向き（親指側）の方角
    return np.degrees(np.unwrap(o))
def self_hit(Q,step=1):
    m=ikm.KM; d=ikm.KD; J=[m.joint(j).id for j in ikm.J]; arm=set(); 
    b0=m.jnt_bodyid[J[1]]
    for b in range(m.nbody):
        k=b
        while k>0:
            if k==b0: arm.add(b); break
            k=m.body_parentid[k]
    ga=[g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and m.geom_contype[g]]; gb=[g for g in range(m.ngeom) if m.geom_bodyid[g] not in arm and m.geom_contype[g]]
    out=[]; up=m.jnt_bodyid[J[0]]
    near=set([up,m.body_parentid[up],b0])
    for q in Q[::step]:
        d.qpos[ikm.JQ]=q; mujoco.mj_kinematics(m,d); best=(9.,"")
        for a in ga:
            for b in gb:
                if m.geom_bodyid[b] in near and m.geom_bodyid[a] in (b0,): continue
                if np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b])-m.geom_rbound[a]-(m.geom_rbound[b] if m.geom_rbound[b]>0 else 0)>best[0]: continue
                x=mujoco.mj_geomDistance(m,d,a,b,.3,None)
                if x<best[0]: best=(x,m.body(m.geom_bodyid[a]).name+" / "+(m.body(m.geom_bodyid[b]).name or m.geom(b).name))
        out.append(best)
    return out
if __name__=="__main__":
    Z=np.load(sys.argv[1]+".npz"); w=int(sys.argv[2]); rec=Z["rec"][:,w]; h=heads(rec); J=json.load(open(sys.argv[1]+".json"))["log"][w]; T0=[x["t0"] for x in J if "t0" in x]; dt=.034
    P=[h[int(a/dt):int(b/dt)] for a,b in zip(T0,T0[1:]) if int(b/dt)<=len(h)]; sw=np.array([np.ptp(p) for p in P]); tot=np.array([np.abs(np.diff(p)).sum() for p in P])
    print("1粒の間に手首が回る幅（度） 平均 %.0f 中央 %.0f 最大 %.0f ／ 回った合計 平均 %.0f ／ 60度以上回る粒 %.0f%%"%(sw.mean(),np.median(sw),sw.max(),tot.mean(),(sw>60).mean()*100)); print("5分間の向きの範囲",h[120:].min().round(),"〜",h[120:].max().round())
    f=sys.argv[1]+f"_arm{w}.npy"
    if os.path.exists(f):
        Q=np.load(f); o=self_hit(Q,6); x=np.array([a for a,_ in o])*1000; from collections import Counter
        print("腕・手と体のすき間(mm) 最小 %.0f  5mm未満 %.1f%%  当たり %.1f%%"%(x.min(),(x<5).mean()*100,(x<0).mean()*100)); print(Counter(b for a,b in o if a<.005).most_common(8))
