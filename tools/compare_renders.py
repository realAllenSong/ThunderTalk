"""Two folders of pictures must be equal, pixel for pixel: python tools/compare_renders.py A B"""
import sys
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage


def pixels(path: Path) -> np.ndarray:
    img = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB32)
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)[:, :, :3].astype(int)


a, b = Path(sys.argv[1]), Path(sys.argv[2])
bad, names = 0, sorted({p.name for p in a.glob("*.png")} | {p.name for p in b.glob("*.png")})
for name in names:
    if not (a / name).exists() or not (b / name).exists():
        print(f"{name}: only on one side")
        bad += 1
        continue
    x, y = pixels(a / name), pixels(b / name)
    if x.shape != y.shape:
        print(f"{name}: sizes {x.shape} {y.shape}")
        bad += 1
        continue
    off = np.abs(x - y).max(2)
    if off.any():
        where = np.argwhere(off)
        print(f"{name}: {len(where)} pixels differ, by up to {off.max()}, "
              f"from {where.min(0)[::-1].tolist()} to {where.max(0)[::-1].tolist()}")
        bad += 1
print(f"{len(names) - bad}/{len(names)} equal")
sys.exit(1 if bad or not names else 0)
