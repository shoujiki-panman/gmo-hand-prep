from contest_pick import *
import contest as ct, collections
src,w,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); z=np.load(src+".npz"); rec,sz,qb=z["rec"][:,w],z["sizes"],z["qb"]; L=json.load(open(src+".json"))["log"][w]; x=rec[-1][qb[:,None]+np.arange(3)]
r1=np.hypot(*(x[:,:2]-PLATES[0]).T)<PLATE_R; r2=np.hypot(*(x[:,:2]-PLATES[1]).T)<PLATE_R; print("最後 %.0fs 皿2 %d 皿1に残り %d 皿の外 %d"%(len(rec)*.034,(r2&(x[:,2]>TOP)&(x[:,2]<TOP+.025)).sum(),r1.sum(),(~r1&~r2).sum()))
c=[int((np.hypot(*(rec[k][qb[:,None]+np.arange(2)]-PLATES[1]).T)<PLATE_R).sum()) for k in range(0,len(rec),int(30/.034))]; print("30秒ごと",c,"最初の1粒",[round(l["t"],1) for l in L if l["r"]=="ok"][0],"秒","最後の成功",[round(l["t"],1) for l in L if l["r"]=="ok"][-1])
tc=np.array([l["tcp"] for l in L if "tcp" in l])*1000; print("手の中での先端の動き 最後 %.0fmm 最大 %.0fmm"%(np.linalg.norm(tc[-1]-tc[0]),np.linalg.norm(tc-tc[0],axis=1).max()))
# 腕：全コマで届くか・関節の使い方・体との距離、手のひらの向き
from ik import ik, J
q=START.copy(); e=[]; Q=[]; pz=[]
for k in range(0,len(rec),10):
    v=rec[k]; R=np.zeros(9); mujoco.mju_quat2Mat(R,v[3:7].astype(float)/np.linalg.norm(v[3:7])); R=R.reshape(3,3); q2,a,b=ik(v[:3].astype(float),R,q,40)
    if a>.5:
        for q0 in (START,START35): 
            q3,a3,b3=ik(v[:3].astype(float),R,q0,120)
            if a3<a: q2,a,b=q3,a3,b3
    q=q2; e.append((a,b)); Q.append(q.copy()); pz.append(R[2,0])
e=np.array(e); Q=np.degrees(Q); print("腕のずれ 最大 %.2fmm %.2f度, 0.5mm超 %.1f%%"%(e[:,0].max(),e[:,1].max(),100*np.mean(e[:,0]>.5))); lim=np.degrees(np.array([LO,HI]))
for j,n in enumerate(J): print("  ",n.replace("right_","").replace("_joint",""),"%.0f〜%.0f（可動域 %.0f〜%.0f、余裕 %.0f度）"%(Q[:,j].min(),Q[:,j].max(),lim[0,j],lim[1,j],min(Q[:,j].min()-lim[0,j],lim[1,j]-Q[:,j].max())))
sp=np.abs(np.diff(Q,axis=0))/.34; print("関節の速さ 最大 %.0f度/秒"%np.percentile(sp,99.9)); pz=np.array(pz); print("手のひらの上下（-1が真下）つかむとき %.2f 運ぶとき %.2f"%(pz[4],np.median(pz[20:])))
m=HM; d=mujoco.MjData(m); ft=np.zeros(6); D={}
for k in range(150,len(rec),173):
    d.qpos[:]=rec[k][:26]; mujoco.mj_forward(m,d)
    for g in range(m.ngeom):
        n=m.geom(g).name
        if n.startswith("c_"): D.setdefault(n[2:].replace("right_","").replace("_link",""),[]).append(min(mujoco.mj_geomDistance(m,d,g,m.geom(t).id,.05,ft) for t in ("tw_A_grip","tw_B_grip","tw_A_tip","tw_B_tip"))*1000)
print("触れている部分",{k:"%.0f%%"%(100*np.mean(np.array(v)<.05)) for k,v in D.items() if np.mean(np.array(v)<.05)>.03},"めり込み最大 %.2fmm"%-min(min(v) for v in D.values()))
