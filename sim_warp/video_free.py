"""固定なし版の動画。 python video_free.py a|b 成功した記録 世界 落とした記録 世界 出力 [何本に分けたうちの何本目 本数]"""
import subprocess
import json
from render_free import *
from PIL import Image, ImageDraw, ImageFont
seg, sA, wA, sB, wB, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]; part, parts = (int(v) for v in sys.argv[7:9]) if len(sys.argv) > 8 else (0, 1); STEP = int(sys.argv[9]) if len(sys.argv) > 9 else 1
def font(w, s):
    for p in (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"):
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default(s)
DTR = .034     # 記録の間隔（秒）
W, PH, HD, FPS, SP = 1080, 640, 96, 30, 8; H = 2 * (PH + HD); INK, YEL, GR, RED, WH = (28, 32, 40), (255, 205, 60), (190, 196, 206), (255, 120, 100), (255, 255, 255)
f1, f2, f3 = font("Bold", 36), font("Bold", 60), font("Medium", 30); mid = np.array([*PLATES.mean(0), TOP])
def load(s): z = np.load(s + ".npz"); return z["rec"], z["sizes"], z["qb"]
def count(q, qb): x = q[qb[:, None] + np.arange(3)]; return int(((np.hypot(x[:, 0] - PLATES[1, 0], x[:, 1] - PLATES[1, 1]) < PLATE_R) & (x[:, 2] > TOP) & (x[:, 2] < TOP + .011)).sum())
def text(img, items):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for xy, s, f, c, an in items: d.text(xy, s, font=f, fill=c, anchor=an)
    return np.asarray(im)
def enc(): return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
def split(n): a = n * part // parts; b = n * (part + 1) // parts; return range(a, b, STEP)
ff = enc(); rec, sz, qb = load(sA)
if seg == "a":                                            # 実際の速さ。全体 → 指先へ寄る → 皿2まで
    S = FreeScene(sz, W, H - 2 * HD, shadow=2048); n = int(15.0 * FPS); sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); R = split(n)
    for k in range(max(0, R.start - 60), R.start, 3): S.pose(rec[k, wA], qb)
    for k in R:
        q = rec[k, wA]; S.pose(q, qb); t = k * DTR; u = sm((t - .8) / 2.2) * (1 - sm((t - 11) / 2.5)); tool = np.array([.33, .0, TOP + .075]) * .45 + (q[18:21] * .5 + q[:3] * .5) * .55
        look = (mid + [-.06, 0, .15]) * (1 - u) + (tool + [0, 0, -.02]) * u; im = S.shot(look, 1.15 * (1 - u) + .40 * u, 156 - 8 * u, -18 - 6 * u); fr = np.full((H, W, 3), INK, np.uint8); fr[HD:H - HD] = im
        ff.stdin.write(text(fr, [((32, 48), "固定なし：指だけでピンセットを持つ（実際の速さ）", f1, WH, "lm"), ((W - 32, H - 48), f"{count(q, qb)} 粒", f2, YEL, "rm"), ((32, H - 48), f"{t:4.1f} 秒", f1, GR, "lm")]).tobytes())
else:                                                     # 8倍速。上＝指をゆるめすぎて落とした回、下＝開きを見ながら持ち続けた回
    recB, szB, qbB = load(sB); L = json.load(open(sB + ".json"))["log"][wB]; td = [x["t"] for x in L if x["r"] == "tool"][0]; kd = min(len(recB) - 1, int((td + .6) / DTR)); V = (mid + [-.01, 0, .035], .50, 150, -38)
    S, SB = FreeScene(sz, W, PH), FreeScene(szB, W, PH); n = len(rec) // SP; hold = 75 if part == parts - 1 else 0; R = split(n); ib = None; cB = 0; lb = -1
    for k in list(R) + [R.stop - 1] * hold:
        j = k * SP; q = rec[j, wA]; S.pose(q, qb); ia = S.shot(*V); jb = min(j, kd)
        if jb != lb:
            for v in ([jb] if lb >= 0 else [max(0, jb - 30), jb]): SB.pose(recB[v, wB], qbB)
            ib = SB.shot(*V); lb = jb; cB = count(recB[jb, wB], qbB)
        t = (j if k < n - 1 else len(rec)) * DTR; m = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"; fr = np.full((H, W, 3), INK, np.uint8); fr[HD:HD + PH] = ib; fr[2 * HD + PH:] = ia; dead = j * DTR > td
        items = [((32, 48), "指をゆるめすぎた回", f1, WH, "lm"), ((W - 32, 48), f"{cB} 粒", f2, YEL, "rm"), ((W / 2 + 110, 48), f"{m(td)} 落とした" if dead else m(t), f1, RED if dead else GR, "mm"),
                 ((32, HD + PH + 48), "開きを見て加減した回", f1, WH, "lm"), ((W - 32, HD + PH + 48), f"{count(q, qb)} 粒", f2, YEL, "rm"), ((W / 2 + 110, HD + PH + 48), m(t), f1, GR, "mm"), ((W - 24, HD + PH - 26), f"{SP}倍速", f3, (60, 64, 72), "rm")]
        ff.stdin.write(text(fr, items).tobytes())
ff.stdin.close(); ff.wait(); print("動画", out)
