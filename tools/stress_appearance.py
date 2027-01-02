"""Light and dark, over and over, with the whole window open: python tools/stress_appearance.py [TIMES]
No exception, no growth in widgets or memory, and the stylesheets end as they began."""
import os
import resource
import sys
import tempfile
import time

os.environ.update(HOME=tempfile.mkdtemp(prefix="tt-stress-"), QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1")
from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from thundertalk.core.history import HistoryStore  # noqa: E402
from thundertalk.core.settings import Settings  # noqa: E402
from thundertalk.core.state import AppState  # noqa: E402
from thundertalk.ui import theme  # noqa: E402

times = int(sys.argv[1]) if len(sys.argv) > 1 else 100
app = QApplication([])
theme.start_appearance(app, "light")
from thundertalk.ui.main_window import MainWindow  # noqa: E402
from thundertalk.ui.studio import speak_tab  # noqa: E402

speak_tab.AUTO_PRELOAD = False
errors = []
sys.excepthook = lambda *e: errors.append(e[1])
w = MainWindow(Settings(), HistoryStore(), AppState("cmd_r"))
w.proofread_page._detect_clis_fn = lambda *_a, **_k: []          # they answer late and add cards of their own
w.proofread_page._detect_servers_fn = lambda *_a, **_k: []
w.show()
PAGES = ["home", "models", "hotwords", "proofread", "settings", "about", "studio"]


def settle():
    for _ in range(3):
        app.processEvents()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def sheets():
    return sorted(x.styleSheet() for x in w.findChildren(object) if hasattr(x, "styleSheet"))


def mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


for page in PAGES:
    w.navigate(page)
    settle()
for _ in range(40):
    settle()
    time.sleep(0.02)
first, count = sheets(), len(app.allWidgets())
slow, early = 0.0, 0.0
for i in range(times):
    for look in ("dark", "light"):
        t = time.perf_counter()
        theme.set_appearance(app, look)
        slow = max(slow, time.perf_counter() - t)
        w.navigate(PAGES[(2 * i + (look == "light")) % len(PAGES)])
        settle()
    if i == times // 4:
        early = mb()
now = len(app.allWidgets())
same = sheets() == first
if not same:
    from collections import Counter
    a, b = Counter(first), Counter(sheets())
    print("gone:", [x[:160] for x in (a - b)][:5], "new:", [x[:160] for x in (b - a)][:5])
print(f"{2 * times} switches, slowest {slow * 1000:.0f} ms, widgets {count} -> {now}, peak memory "
      f"{early:.0f} -> {mb():.0f} MB, sheets back to the start: {same}, errors {errors}", flush=True)
os._exit(0 if same and not errors and now <= count + 20 and mb() - early < 60 else 1)
