"""自分でつかむ版の動画。 python video_pick.py a|b 記録 世界 出力 [分割の番号 本数 [間引き]]
a＝実際の速さ（つかむ→運ぶ）、b＝5分間を8倍速"""
import json, subprocess
from render_free import *
from PIL import Image, ImageDraw, ImageFont
seg, src, w, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; part, parts = (int(v) for v in sys.argv[5:7]) if len(sys.argv) > 6 else (0, 1); STEP = int(sys.argv[7]) if len(sys.argv) > 7 else 1
def font(k, s):
    for p in (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{k}.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"):
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default(s)
DTR, W, H, HD, FPS, SP = .034, 1080, 1350, 96, 30, 8; INK, YEL, GR, WH = (28, 32, 40), (255, 205, 60), (190, 196, 206), (255, 255, 255); f1, f2, f3 = font("Bold", 38), font("Bold", 62), font("Bold", 27); CAP = os.environ.get("CAP", "").split("|") if os.environ.get("CAP") else None
z = np.load(src + ".npz"); rec, sz, qb = z["rec"], z["sizes"], z["qb"]; mid = np.array([*PLATES.mean(0), TOP]); q = rec[0, w]; T = np.zeros(9); mujoco.mju_quat2Mat(T, q[21:25].astype(float)); st = (q[18], q[19], np.arctan2(T[3], T[0]))
S = FreeScene(sz, W, H - 2 * HD, stand=(st, float(os.environ.get("REST_H", .020)), ((.007, .003), (.106, .003)))); sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
def count(q): x = q[qb[:, None] + np.arange(3)]; return int(((np.hypot(x[:, 0] - PLATES[1, 0], x[:, 1] - PLATES[1, 1]) < PLATE_R) & (x[:, 2] > TOP) & (x[:, 2] < TOP + .011)).sum())
stand = np.array([st[0] + .06 * np.cos(st[2]), st[1] + .06 * np.sin(st[2]), .77])
def cam(t):                                             # 置き台に寄る → 引く → 全体
    a = sm((t - .1) / .5) * (1 - sm((t - 2.0) / 1.2)); b = sm((t - 3.0) / 1.2) * (1 - sm((t - 12.5) / 2)); wide = (mid + [-.04, -.06, .13], 1.05, 156, -20); L, D, A, E = wide
    for k, (l, d, az, el) in ((a, (stand + [0, 0, .01], .37, 180, -11)), (b, (mid + [-.01, -.02, .055], .47, 190, -15))): L, D, A, E = L * (1 - k) + np.asarray(l) * k, D * (1 - k) + d * k, A * (1 - k) + az * k, E * (1 - k) + el * k
    return L, D, A, E
AQ = np.load(os.environ["ARMQ"]) if os.environ.get("ARMQ") else None                 # armreal.py で確かめた腕の動きを、そのまま描く（体はずらさない）
if AQ is not None:
    import selfc; selfc.left_pose(S.d, S.m); S.j = 0
    def _arm(p, R): S.d.qpos[S.jq] = AQ[min(S.j, len(AQ) - 1)]; S.m.body_pos[S.root], S.m.body_quat[S.root] = S.root0; return 0, 0
    S.arm = _arm
    for g in range(S.m.ngeom):                                                         # 机も皿と一緒に動かす（ロボットが立ち位置を変えるのと同じ）
        if S.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and S.m.geom_size[g][0] > .2 and abs(S.m.geom_pos[g][0] - .55) < .02: S.m.geom_pos[g][:2] += [float(os.environ.get("PLATE_DX", 0)), float(os.environ.get("PLATE_DY", -.08))]; print("机", S.m.geom_size[g], S.m.geom_pos[g])
    _c = (mid + [-.05, -.07, .175], .86, 162, -17)
    def cam(t): return _c
if os.environ.get("STILL"):
    for t in os.environ["STILL"].split(","): S.j = int(float(t) / DTR); S.pose(rec[S.j, w], qb); Image.fromarray(S.shot(*cam(float(t)))).resize((540, 578)).save(out + f"_{t}.png")
    sys.exit()
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
n = min(int(float(os.environ.get('ASEC', 15)) / DTR), len(rec)) if seg == "a" else len(rec) // SP; R = range(n * part // parts, n * (part + 1) // parts, STEP); mul = 1 if seg == "a" else SP; hold = 75 if seg == "b" and part == parts - 1 else int(os.environ.get('HOLD', 0)); last = -1
for k in range(max(0, R.start * mul - 60), R.start * mul, 4): S.j = k; S.pose(rec[k, w], qb)
for k in list(R) + [R.stop - 1] * hold:
    j = min(k * mul, len(rec) - 1) if k < n - 1 or seg == "a" else len(rec) - 1; q = rec[j, w]; t = j * DTR if j < len(rec) - 1 else len(rec) * DTR
    S.j = j
    if j != last: S.pose(q, qb); im = S.shot(*(cam(t) if seg == "a" else (cam(t) if AQ is not None else (mid + [-.01, -.03, .055], .60, 184, -27)))); last = j
    fr = np.full((H, W, 3), INK, np.uint8); fr[HD:H - HD] = im; im_ = Image.fromarray(fr); d = ImageDraw.Draw(im_)
    d.text((32, 34), CAP[0] if CAP else "", font=f1, fill=WH, anchor="lm"); d.text((32, 74), CAP[1] if CAP else "", font=f3, fill=GR, anchor="lm"); d.text((W - 32, H - 48), f"{count(q)} 粒", font=f2, fill=YEL, anchor="rm"); d.text((32, H - 48), f"{t:4.1f} 秒" if seg == "a" else f"{int(t)//60}:{int(t)%60:02d}", font=f1, fill=GR, anchor="lm"); ff.stdin.write(np.asarray(im_).tobytes())
ff.stdin.close(); ff.wait(); print("動画", out)
