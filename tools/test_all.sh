#!/bin/bash
# Every test file, in four processes, two at a time (one process for all of them runs out of memory).
# Exits non-zero if any part fails. Usage: tools/test_all.sh   (from the repository root)
export ELBOWROOM_SKIP=1 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python; OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
part() { ls tests/test_*.py | awk -v n="$1" 'NR % 4 == n' | xargs nice -n 19 "$PY" -m pytest -q >"$OUT/$1" 2>&1; echo $? >"$OUT/$1.rc"; }
(part 0; part 2) & (part 1; part 3) & wait
bad=0
for n in 0 1 2 3; do
  grep -E "^(FAILED|ERROR)" "$OUT/$n"; grep -E "[0-9]+ passed" "$OUT/$n" | tail -1 | tee -a "${TEST_TOTALS:-/dev/null}"
  [ "$(cat "$OUT/$n.rc")" = 0 ] || bad=1
done
exit $bad
