"""1粒ずつの測定。  python measure.py gap 1（開き×位置ずれ×向き合わせ） ／ speed 1（速さ） ／ ball（前の球の結果の検算）"""
import sys, os
from sweep import *
os.makedirs("out",exist_ok=True)
C=dict(tilt=60,back=.002,z=.0042,errz=.3); A=dict(tilt=35,back=.006,z=None,errz=.3)
def go(tag,cfgs,seed):
    t=time.time(); B=60; out=[]
    order=np.random.default_rng(seed).permutation(len(cfgs)); cfgs=[cfgs[i] for i in order]
    for b in range(0,len(cfgs),B):
        ch=cfgs[b:b+B]; r=run(ch,R_ARM,seed=seed*100+b)
        out+=[{**{k:v for k,v in c.items() if k!="sch"},"T":round(cyc(c["sch"]),2),**x} for c,x in zip(ch,r)]
        json.dump(out,open(f"out/{tag}_{seed}.json","w")); print(tag,b+len(ch),len(cfgs),round(time.time()-t),flush=True)
if sys.argv[1]=="gap":
    sd=int(sys.argv[2]); go("gap",[{**C,"gap":g,"err":e,"align":a,"sch":scaled(5.0)} for g in (9,12,15,18) for e in (0.7,1.4,2.1,2.8) for a in (0,1) for _ in range(30)],sd)
if sys.argv[1]=="speed":
    sd=int(sys.argv[2]); cf=[{**C,"gap":15,"err":1.4,"align":1,"sch":s} for s in (NOW,scaled(5),scaled(4),scaled(3)) for _ in range(40)]
    cf+=[{**A,"gap":15,"err":1.4,"align":a,"sch":NOW} for a in (0,1) for _ in range(40)]
    cf+=[{**C,"gap":15,"err":1.4,"align":0,"sch":NOW} for _ in range(40)]; go("speed",cf,sd)
if sys.argv[1] == "ball":      # gmo-hand-prep の球の結果（9mm 5/5、5mm 1/5）と比べ、5mm の直し方を確かめる
    for name, mm_, back, z, gap in (("9mm 今", 9., .006, None, 15), ("5mm 今", 5., .006, None, 11), ("5mm 先端から2mmではさむ", 5., .002, .0036, 11)):
        r = run([dict(gap=gap, err=0, errz=0, tilt=35, back=back, z=z, align=0, sch=NOW) for _ in range(20)], R_ARM, ball=mm_)
        print(name, sum(x["ok"] for x in r), "/", len(r), flush=True)
