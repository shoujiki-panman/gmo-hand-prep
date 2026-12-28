"""fast.c を Python から使う。持ち方（dict）・動かし方・現実のばらつきを渡して、まとめて試す。"""
import ctypes, subprocess
from contest_pick import *
import mujoco as mjm
MJ = os.path.dirname(mjm.__file__); HERE = os.path.dirname(os.path.abspath(__file__)); LIB = [f for f in os.listdir(MJ) if f.startswith("libmujoco.so")][0]
def build_c():
    so, src = f"{HERE}/libfast.so", f"{HERE}/fast.c"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src): subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", src, "-o", so, f"-I{MJ}/include", f"-L{MJ}", f"-l:{LIB}", f"-Wl,-rpath,{MJ}", "-lm"])
    return ctypes.CDLL(so)
class Env(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in "L ang top table rest w2 plate_r heading0".split()] + [("plate", ctypes.c_double * 4), ("lo", ctypes.c_double * 6), ("hi", ctypes.c_double * 6)] + [("qt", ctypes.c_int), ("qh", ctypes.c_int), ("qm", ctypes.c_int * 6), ("hk", ctypes.c_int), ("ba", ctypes.c_int), ("es", ctypes.c_int), ("nbean", ctypes.c_int), ("qb", ctypes.c_int * 64), ("nbc", ctypes.c_int), ("pad", ctypes.c_int), ("bb", ctypes.c_int), ("vb", ctypes.c_int)]
C = build_c(); _a = (ctypes.c_int * 4)(); C.sizes(_a); assert _a[0] == ctypes.sizeof(Env) and list(_a)[1:] == [30, 21, 13], list(_a)
C.batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_double] + [ctypes.c_void_p] * 2 + [ctypes.c_int]; C.batch.restype = None
NBEAN = int(os.environ.get("NBEAN", 30)); _r = np.random.default_rng(5); SZ, MS, MU = sample_beans(_r, NBEAN); FM = build_free(SZ, MS, MU, np.tile([.5, 0, TOP + .0045, 1, 0, 0, 0], (NBEAN, 1)) + np.c_[np.arange(NBEAN) * .02, np.zeros((NBEAN, 6))])
for t in (FM.body_treeid[FM.body("tw_A").id], FM.body_treeid[FM.jnt_bodyid[0]]): FM.tree_sleep_policy[t] = mjm.mjtSleepPolicy.mjSLEEP_NEVER
_h = [g for g in range(FM.ngeom) if FM.geom(g).name.startswith("c_")]; assert _h == list(range(_h[0], _h[0] + len(_h)))
EV = Env(TW["L"], ANG, TOP, g1.TABLE_TOP, REST_H, W2, PLATE_R, HEADING0, (ctypes.c_double * 4)(*np.ravel(PLATES)), qt=QT, qh=QH, qm=(ctypes.c_int * 6)(*[int(x) for x in QM]), hk=FM.joint("tw_hinge").id, ba=FM.body("tw_A").id, es=FM.equality("setup").id, nbean=NBEAN, nbc=len(_h), pad=_h[0], bb=FM.body('bean0').id, vb=int(FM.jnt_dofadr[FM.body('bean0').jntadr[0]]))
for i in range(NBEAN): EV.qb[i] = int(FM.jnt_qposadr[FM.body(f"bean{i}").jntadr[0]])
CTL = dict(gap_open=14., lead=1, ff=1, regrasp=1, drift=9., T=4., creep=.8, press=1., touch=1, adapt=.012, turn=14., span=60, squeeze=1., settle=0., omax=2., wrot=.03, wang=.12, topen=.8, recenter=0., over=.5, retry=0.)
RK = "mu kp k da ta jit df tf dv gn tn push lead".split(); IDEAL = dict(mu=PAD_MU, kp=1., k=1., da=0., ta=1e-6, jit=0., df=0., tf=1e-6, dv=0., gn=0., tn=0., push=0., lead=1.)
def real(rng, lev=1.):
    """現実のばらつき。lev=1 が論文の値を参考にした幅、0 で理想"""
    u = rng.uniform; r = dict(mu=u(.4, 1.0), kp=u(.8, 1.2), k=u(.8, 1.2), da=u(.02, .06), ta=u(.03, .08), jit=u(.2, .5), df=u(.01, .04), tf=u(.02, .05), dv=u(.06, .15), gn=.5, tn=.5, push=u(0, .15), lead=1 + rng.normal(0, .2)); return {k: IDEAL[k] + lev * (r[k] - IDEAL[k]) for k in RK}
def gvec(c): return np.concatenate([c["q"], c["rear"], np.ravel(c["Rt"]), [float(i in c["S"]) for i in (1, 2, 3, 4)], [c["sg"], c["k"], c["dt"], c["df"], c["sqf"], c["sqt"], c["tilt"], c["s"]]]).astype(float)
def run_batch(cs, ctl, reals, seeds, secs, rec=False):
    n = len(cs); G = np.array([gvec(c) for c in cs]); K = np.array([[x[k] for k in CTL] for x in ctl], float); R = np.array([[x[k] for k in RK] for x in reals], float); s = np.array(seeds, np.uint64); out = np.zeros((n, 10)); nr = int(secs / .002) // 17 + 1; rb = np.zeros((n, nr, FM.nq)) if rec else None
    C.batch(FM._address, ctypes.addressof(EV), n, G.ctypes.data, K.ctypes.data, R.ctypes.data, s.ctypes.data, secs, out.ctypes.data, rb.ctypes.data if rec else None, nr); return (out, rb) if rec else out
if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=180); B = sorted(pickle.load(open("out/pks.pkl", "rb")), key=lambda x: x[0]); c = B[5][1]
    print("豆の並び確認 qveladr", [int(FM.jnt_dofadr[FM.body(f'bean{i}').jntadr[0]]) for i in range(NBEAN)], "QT", QT, "QH", QH, "qb", list(EV.qb)[:NBEAN], "dof tw", int(FM.jnt_dofadr[FM.body('tw_A').jntadr[0]]))
    for lev, rg in ((0, 0), (1, 0), (1, 1)):
        rng = np.random.default_rng(3); n = 16; t = time.time(); o = run_batch([c] * n, [dict(CTL, regrasp=rg)] * n, [real(rng, lev) for _ in range(n)], range(100, 100 + n), 60.); print(f"ばらつき{lev} 持ち直し{rg} 計算 {time.time()-t:.1f}s  持てた秒 平均 {o[:,0].mean():.1f} 粒 {o[:,1].mean():.1f}"); print(o[:6])
