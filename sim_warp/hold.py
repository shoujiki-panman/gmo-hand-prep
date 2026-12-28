"""育てるときに使っていない条件で、5分間の本番を試す。 python hold.py 候補 番号,.. 秒 何通り 種 T,T,.. [ばらつき]"""
from fast import *
B=pickle.load(open(sys.argv[1],"rb")); ix=[int(x) for x in sys.argv[2].split(",")]; secs=float(sys.argv[3]); n=int(sys.argv[4]); sd=int(sys.argv[5]); Ts=[float(x) for x in sys.argv[6].split(",")]; lev=float(sys.argv[7]) if len(sys.argv)>7 else 1.
rng=np.random.default_rng(sd); RL=[real(rng,lev) for _ in range(n)]
for T in Ts:
    t=time.time(); o=run_batch([B[i][1] for i in ix for _ in range(n)],[{**CTL, **{a: v for a, v in B[i][2].items() if a != 'retry'}, 'T': T, 'wang': .12, 'wrot': .03, 'omax': 2., 'regrasp': 0} for i in ix for _ in range(n)],RL*len(ix),list(range(sd*1000,sd*1000+n))*len(ix),secs).reshape(len(ix),n,10)
    for j,i in enumerate(ix): a=o[j]; print(f"T={T} #{i} もった {np.sum(a[:,0]>=secs-.01)}/{n} 平均 {a[:,0].mean():.0f}秒 最小 {a[:,0].min():.0f} | 粒 平均 {a[:,1].mean():.1f} 最小 {a[:,1].min():.0f} 最大 {a[:,1].max():.0f} | 空 {a[:,2].mean():.1f} 落 {a[:,3].mean():.1f} つかめた {np.sum(a[:,5])}/{n}  {time.time()-t:.0f}s",flush=True)
    np.save(f"out/hold_{sd}_{T}.npy",o)
