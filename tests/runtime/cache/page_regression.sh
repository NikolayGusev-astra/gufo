#!/bin/bash
# Run from repository root with TMPDIR set to a private scratch directory.
set -euo pipefail
umask 077
t=$(mktemp -d "${TMPDIR:?}/gufo-regress.XXXXXXXX")
trap 'rm -rf "$t"' EXIT
export TMPDIR="$t" CLANG_MODULE_CACHE_PATH="$t/modules"
python3 -IB - "$t" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
executor = Path('src/families/qwen/qwen4exp_engine/rocm/executor.hpp').read_text()
start = '  void MtpRewind('
if executor.count(start) != 1:
    raise SystemExit('review MtpRewind locator')
i = executor.index(start)
j = executor.index('\n  }', i) + 4
(out / 'rewind.inc').write_text(executor[i:j] + '\n')
source = Path('tests/runtime/cache/checkpoint_test.cpp').read_text()
main = 'int main() {'
if source.count(main) != 1:
    raise SystemExit('review checkpoint fixture locator')
(out / 'driver.cpp').write_text(source.replace(main,
    '#include "tests/runtime/cache/page_regression.inc"\n' + main + '\n  PageRegression();'))
PY
flags=(-ffunction-sections -fdata-sections -Wl,--gc-sections)
if [[ $(uname -s) == Darwin ]]; then flags=(-Wl,-dead_strip); fi
"${CXX:-c++}" -std=c++20 -pthread -I. -Iinclude -I"$t" -DGUFO_CACHE_TESTING \
  -DGUFO_QWEN4_KV8=1 -DGUFO_STATE_PAGE_CAP=3 -UNDEBUG "${flags[@]}" \
  "$t/driver.cpp" tests/runtime/cache/fake_adapter.cpp \
  src/runtime/cache/{checkpoint,completion,identity,ledger,slot,prefix_index,retention}.cpp \
  -o "$t/check"
"$t/check"
