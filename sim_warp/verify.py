"""渡す前の検算：数え直し・こぼれ・2粒同時・めり込み・はさむ力・腕の届き"""
from contest_free import *
import contest as ct
src,w=sys.argv[1],int(sys.argv[2]); z=np.load(src+".npz"); rec,sz,qb=z["rec"][:,w],z["sizes"],z["qb"]; L=json.load(open(src+".json"))["log"][w]
x=rec[-1][qb[:,None]+np.arange(3)]; r1=np.hypot(*(x[:,:2]-PLATES[0]).T)<PLATE_R; r2=np.hypot(*(x[:,:2]-PLATES[1]).T)<PLATE_R; print("最後のコマ %.1fs"%(len(rec)/30),"皿2",int((r2&(x[:,2]>TOP)&(x[:,2]<TOP+.025)).sum()),"皿1に残り",int((r1&(x[:,2]>TOP)).sum()),"皿の外",int((~r1&~r2).sum()))
r=[l["r"] for l in L]; print("試した回数",len(r),{k:r.count(k) for k in set(r)},"一度に2粒以上",sum(l.get("new",0)>1 for l in L),"1粒の実時間 %.2f"%np.mean([l["t"]-l["t0"] for l in L if l["r"]=="ok"]))
c=[int(((np.hypot(*(rec[k][qb[:,None]+np.arange(2)]-PLATES[1]).T)<PLATE_R)).sum()) for k in range(0,len(rec),30)]; print("30秒ごと",c[::30])
tc=np.array([l["tcp"] for l in L if "tcp" in l])*1000; print("手の中での先端の動き mm: 最初から最後 %.1f, 最大 %.1f"%(np.linalg.norm(tc[-1]-tc[0]),np.linalg.norm(tc-tc[0],axis=1).max()))
rng=np.random.default_rng(int(sys.argv[3])); s_,ma,mu=sample_beans(rng,len(sz)); assert np.allclose(s_,sz); p0=ct.scatter(rng,s_); m=build_free(s_,ma,mu,p0,sleep=False); d=mujoco.MjData(m); pen=[]; fo=[]
m.eq_active0[:]=m.eq_active0; e0=m.equality("setup").id
picks=pickle.load(open(sys.argv[4],"rb")) ; 
for k in range(60,len(rec),97):
    d.qpos[:]=rec[k]; d.qvel[:]=0; d.mocap_pos[0]=rec[k][:3]; d.mocap_quat[0]=rec[k][3:7]; d.eq_active[e0]=0; mujoco.mj_forward(m,d)
    q=[(m.geom(c.geom1).name,m.geom(c.geom2).name,c.dist*1000) for c in d.contact]; h=[v for v in q if v[0].startswith("c_")!=v[1].startswith("c_") and ("tw_" in v[0] or "tw_" in v[1])]
    pen+= [v[2] for v in h]; fo.append(tuple(sorted({(v[0] if v[0].startswith("c_") else v[1]).split("_")[2] for v in h})))
import collections; print("指とピンセットのめり込み mm 最大 %.2f 平均 %.2f"%(-min(pen),-np.mean(pen)),"触れている指",collections.Counter(fo).most_common(4))
