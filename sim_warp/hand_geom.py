"""gmo-hand-prep/sim から、G1＋BrainCo の右手とピンセットの形・逆運動学を読み込む。"""
import sys, os
from pathlib import Path
import numpy as np, mujoco
from PIL import ImageFont
SIM = Path(os.environ.get("GMO_SIM", Path(__file__).resolve().parent.parent / "sim"))     # このフォルダを gmo-hand-prep の直下に置いたとき
_orig = ImageFont.truetype
def _tt(path, size=10, *a, **k):          # ヒラギノが無い環境でも読み込めるようにする
    try: return _orig(path, size, *a, **k)
    except OSError: return ImageFont.load_default()
ImageFont.truetype = _tt
sys.path.insert(0, str(SIM))
import g1_demo_video as g1, chopsticks_look as cl, chopsticks_pick as cp, tweezers_look as tl, tweezers_pick as tp
ImageFont.truetype = _orig
