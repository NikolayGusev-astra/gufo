// CPU-only C16 KV8 snapshot admission. Build with account.cpp and H=8192.
#include "src/runtime/hip/live_page_cap.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/trio_metrics.hpp"
#include <cassert>
#include <cstdio>
using namespace gufo::mem;
int main() {
  constexpr auto page = kPageBytes, whole = 16 * GufoKv8Window::Whole();
  constexpr auto budget = std::size_t{6} << 30, committed = 1024 * page;
  constexpr auto cap = (GUFO_STATE_PAGE_CAP - whole) * page - committed;
  static_assert(whole == 1584 && cap == 5584 * page);
  auto& ledger = StateLedger::Process();
  ledger.SetPromiseCap(cap);
  std::atomic<std::size_t> pending{};
  {
    struct Slot : StateAccount { Slot() : StateAccount(2048) {} } slots[16];
    for (auto& s : slots) {
      for (int i = 0; i < 22; ++i)
        s.AddRegion({544, 266240}, 1, [](std::size_t) {});
      assert(s.Claim(32768) && s.OnMap(198 * page));
    }
    auto attempt = [&](CopyTicket& t, std::size_t active, std::size_t pooled,
                       std::size_t bytes = 512 * kPageBytes,
                       std::size_t surrendered = 0) {
      CopyClaims claims{ledger.PromiseCap(), ledger.ChargedBytes()};
      for (auto& s : slots) claims.mapped_bytes += s.TryMappedBytes();
      return t.Try(pending, bytes, budget, committed, surrendered, active,
                   pooled, whole + claims.mapped_bytes / page, claims);
    };
    assert(ledger.ChargedBytes() == 16 * 220 * page);
    CopyTicket denied;
    gufo::trio::Metrics counters;
    counters.RecordGrant(denied);  // No debit on the bypass path.
    {
      CopyTicket legacy;
      assert(legacy.Try(pending, page, budget, committed, 0, 1, 1540, whole));
      counters.RecordGrant(legacy);
    }
    { // Also exercise a fully committed 6 GiB, not only the prepared prefix.
      constexpr auto tight = (GUFO_STATE_PAGE_CAP - whole) * page - budget;
      static_assert(tight == 3536 * page);
      CopyClaims claims{tight, ledger.ChargedBytes(), 16 * 198 * page};
      CopyTicket yes;
      assert(!denied.Try(pending, page, budget, budget, 0, 16, 351,
                         whole + 16 * 198, claims));
      assert(yes.Try(pending, page, budget, budget, 0, 16, 352,
                     whole + 16 * 198, claims));
      counters.RecordGrant(denied);
      counters.RecordGrant(yes);
      const auto text = counters.Render(LivePageCap{GUFO_STATE_PAGE_CAP});
      assert(text.find("gufo_trio_ticket_granted_total 2\n") != std::string::npos);
      assert(text.find("gufo_trio_ticket_granted_legacy_total 1\n") != std::string::npos);
      assert(text.find("gufo_trio_ticket_granted_claims_total 1\n") != std::string::npos);
    }
    assert(!denied.Try(pending, page, budget, committed, 0, 16, 352,
                       whole + 16 * 198)); // old veto without shared accounts
    assert(!attempt(denied, 16, 351) && !pending);
    {
      CopyTicket yes;
      assert(attempt(yes, 16, 352));
      assert(!attempt(denied, 16, 352, 512 * page + 1));
      assert(pending == 512 * page && ledger.ChargedBytes() == 3520 * page);
    }
    assert(!pending && !attempt(denied, 16, 352, 512 * page, 513 * page));
    for (int i = 1; i < 16; ++i) assert(slots[i].SetNeed(0));
    assert(ledger.ChargedBytes() == (15 * 198 + 220) * page);
    assert(!attempt(denied, 1, 21)); // idle rows cannot pay the 22-page gap
    { CopyTicket yes; assert(attempt(yes, 1, 22)); }
    StateReservation next(594 * page);
    assert(next.ok() && !attempt(denied, 2, 615));
    { CopyTicket yes; assert(attempt(yes, 2, 616)); }
    assert(next.bytes() == 594 * page && !pending);
    assert(!StateReservation(ledger.ChargeableBytes() + page).ok());
    assert(slots[0].OnMap(22 * page)); // active growth still covered
    assert(!attempt(denied, 2, 593));
    { CopyTicket yes; assert(attempt(yes, 2, 594)); }
  }
  assert(!ledger.ChargedBytes() && !pending);
  ledger.SetPromiseCap(0);
  puts("PASS: C16 351/352, idle 21/22, reservation 615/616, growth, refunds");
}
