"""Activate optional wheels before Transformers probes backend availability."""
import sys
from pathlib import Path

# Double-clicked in the disk image: the small native window moves the app out and opens it.
# Before anything else loads, because a full start from the image takes many seconds.
from thundertalk.core.relocate import hand_over  # noqa: E402
hand_over()

# Preserve source for standard-library introspection by torch JIT/dynamo.
stdlib = str(Path(sys._MEIPASS) / "runtime_stdlib")
sys.path.insert(0, stdlib)
from thundertalk.core.runtime import activate  # noqa: E402
activate()
