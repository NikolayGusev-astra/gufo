#!/bin/bash
# Run from Gufo root. No GPU, weights, network or service required.
set -euo pipefail
work=$(mktemp -d "${TMPDIR:?}/gufo-pressure.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" CLANG_MODULE_CACHE_PATH="$work/modules"
"${CXX:-c++}" -std=c++20 -pthread -I. -DGUFO_STATE_PAGE_CAP=8192 -UNDEBUG \
  src/runtime/mem/account.cpp -x c++ - -o "$work/check" <<'CPP'
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/hip/live_page_cap.hpp"
#include <cassert>
#include <cstdio>
using namespace gufo::mem;
int main() {
  using K = SessionFit::Kind;
  constexpr auto pool = GUFO_STATE_PAGE_CAP * kPageBytes;
  constexpr auto whole = 16 * GufoKv8Window::Whole() * kPageBytes;
  constexpr auto backing = 1024 * kPageBytes;
  constexpr auto demand = 1540 * kPageBytes;
  constexpr auto session = demand + whole / 16 + 12345;
  const auto device = FitSessions(16, session, demand, 16 * session);
  assert(device.kind == K::kFits);  // device-only admission misses pressure
  const auto start = PoolFit(device, 16, session, demand, pool);
  assert(start.kind == K::kShared && start.cap_bytes == pool);
  const auto fit = PoolFit(start, 16, 0, demand, pool, whole, backing);
  assert(fit.kind == K::kShared && fit.cap_bytes == 5584 * kPageBytes);
  assert(PoolFit(device, 16, session, demand, 0).kind == K::kRefused);
  assert(PoolFit(start, 16, 0, demand, pool, pool, 1).kind == K::kRefused);
  assert(PoolFit(start, 16, 0, demand, pool, pool - demand, 1).kind == K::kRefused);
  assert(PoolFit(device, 16, session, demand, 16 * session).kind == K::kFits);
  assert(PoolFit({K::kShared, 1, demand}, 16, session, demand, pool).cap_bytes == demand);
  auto& ledger = StateLedger::Process();
  ledger.SetPromiseCap(fit.cap_bytes);
  {
    struct Slot : StateAccount { Slot() : StateAccount(2048) {} } slots[16];
    for (auto& slot : slots) {
      auto* owner = &slot;
      for (int i = 0; i < 22; ++i)
        slot.AddRegion({544, 266240}, 1, [owner](std::size_t rows) {
          assert(rows == 0);
          owner->OnUnmap(27 * kPageBytes);
        });
    }
    constexpr auto tokens = 100000;
    const auto bytes = slots[0].BytesFor(tokens);
    assert(bytes == 594 * kPageBytes);
    for (int i = 0; i < 9; ++i) {
      assert(slots[i].Claim(tokens) && slots[i].OnMap(bytes));
      if (i < 6) assert(slots[i].SetNeed(0)); // idle mappings still charged
    }
    assert(!StateReservation(bytes).ok());
    assert(!slots[9].Claim(tokens) && slots[9].need_tokens() == 0);
    assert(slots[0].TrimTo(0) == bytes);
    StateReservation retry(bytes);
    assert(retry.ok() && slots[9].Claim(tokens, &retry));
    assert(retry.bytes() == 0 && slots[9].OnMap(bytes));
    for (int i = 6; i < 10; ++i)
      assert(slots[i].need_tokens() == tokens && slots[i].mapped_bytes() == bytes);
    assert(ledger.ChargedBytes() == 9 * bytes);
  }
  assert(ledger.ChargedBytes() == 0);
  ledger.SetPromiseCap(0);
  puts("PASS: device fit vs pool cap, idle trim, four active claims, zero residual charge");
}
CPP
"$work/check"
