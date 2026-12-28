"""通しで動いた手の道すじを、G1の右腕7関節でたどれるか確かめる。 python armreal.py out/名前 世界 [飛ばすコマ]"""
from contest_pick import *
from scipy.ndimage import gaussian_filter1d
import rmap
Z=np.load(sys.argv[1]+".npz"); w=int(sys.argv[2]); st=int(sys.argv[3]) if len(sys.argv)>3 else 3; rec=Z["rec"][:,w]; dt=1/30*1.02; J=json.load(open(sys.argv[1]+".json")); dead=[x["t"] for x in J["log"][w] if x["r"]=="tool"]; N=int((dead[0] if dead else 1e9)/dt) if dead else len(rec); rec=rec[:min(N,len(rec)):st]
P=gaussian_filter1d(rec[:,:3].astype(float),1.0,axis=0); q=None; Q=[]; E=[]; b0=(9e9,None)
R=np.zeros(9); mujoco.mju_quat2Mat(R,rec[0,3:7].astype(float)); b,q=best_ik(P[0],R.reshape(3,3),30,90,.3); print("出発",b)
for i in range(len(rec)):
    R=np.zeros(9); mujoco.mju_quat2Mat(R,rec[i,3:7].astype(float)); RR=R.reshape(3,3); q1,e,a=ikm.ik(P[i],RR,q,60)
    if e+a>.5:                                                          # はまったら、すぐ手前の姿勢を少しゆらして解き直す（遠い姿勢へは飛ばない）
        c0=(1e9,None)
        for k in range(60):
            s=np.clip(q+rng_ik.normal(0,.08+.01*k,7),ikm.LO,ikm.HI); q2,e2,a2=ikm.ik(P[i],RR,s,60); c=20*max(0,e2+a2-.3)+np.abs(q2-q).max()
            if c<c0[0]: c0=(c,q2,e2,a2)
            if e2+a2<.3 and np.abs(q2-q).max()<.35: break
        if c0[2]+c0[3]<e+a: q1,e,a=c0[1:]
    ok=e+a<1; Q.append(q1 if ok or not Q else Q[-1]); q=Q[-1]; E.append((e,a))
Q=np.array(Q); E=np.array(E); V=np.degrees(np.abs(np.diff(gaussian_filter1d(Q,1.,axis=0),axis=0))/(dt*st)); M=np.degrees(np.minimum(Q-LO,HI-Q)); bad=E.sum(1)>1
print("コマ",len(Q),"位置誤差 中央 %.2fmm 99%% %.2fmm 最大 %.1fmm"%(np.median(E[:,0]),np.quantile(E[:,0],.99),E[:,0].max()),"向き最大 %.1f度"%E[:,1].max(),"届かないコマ %.1f%%"%(bad.mean()*100)); print("関節ごとの最大の速さ(度/秒)",V.max(0).round(),"99.9%",np.quantile(V,.999,axis=0).round()); print("限界までの余裕(度)",M.min(0).round(1))
if bad.any(): t=np.flatnonzero(bad)*dt*st; print("届かない時刻",np.unique(t.round())[:40])
np.save(sys.argv[1]+f"_arm{w}.npy",Q)
