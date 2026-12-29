// Only linked in the standalone CPU driver, never in the server.
#include "src/runtime/cache/retention.hpp"
#include "src/runtime/hip/live_page_cap.hpp"
#include <cstdlib>
#include <optional>

// No disk backend: fail if any durable path is taken.
namespace gufo::cache {
DiskReadPin DiskDescription::Pin() const { std::abort(); }
bool DiskDescription::Quarantined() const { std::abort(); }
}

namespace {
struct CpuExecutor {
  struct Draft {
    unsigned position, blocks;
    bool residual_valid;
  };
  struct Hook {
    Draft* state;
    unsigned from, to, calls = 0;
    bool fail = false;
    void BeforeWrite(bool draft, unsigned first, unsigned end,
                     unsigned first_block, unsigned end_block) {
      assert(draft && first == to && end == from);
      assert(state->position == from && state->residual_valid);
      assert(first_block == std::min(state->blocks, to / 4));
      assert(end_block == state->blocks);
      ++calls;
      if (fail) throw std::bad_alloc();
    }
  };
  struct Session { Draft mtp_; Hook* continuation_hooks_; };
  struct Config { unsigned compress_ratio = 4; };
  Config config() const { return {}; }
  // Compile the actual inline method against CPU-only session fields.
#include "rewind.inc"
};

void Rewind() {
  CpuExecutor exec;
  for (unsigned end : {17u, 266239u, 266240u}) {
    for (unsigned lag = 0; lag <= 16; ++lag) {
      const auto target = end - lag;
      for (unsigned blocks : {end / 4, end / 4 - 1}) {
        CpuExecutor::Session s{{end, blocks, true}, nullptr};
        CpuExecutor::Hook hook{&s.mtp_, end, target};
        s.continuation_hooks_ = &hook;
        if (lag) {
          hook.fail = true;
          try { exec.MtpRewind(s, target); assert(false); }
          catch (const std::bad_alloc&) {}
          assert(hook.calls == 1 && s.mtp_.position == end);
          assert(s.mtp_.blocks == blocks && s.mtp_.residual_valid);
          hook.fail = false;
        }
        exec.MtpRewind(s, target);
        assert(s.mtp_.position == target && s.mtp_.residual_valid == !lag);
        assert(s.mtp_.blocks == std::min(blocks, target / 4));
        assert(hook.calls == (lag ? 2u : 0u));
      }
    }
  }
}

void PageRegression() {
  Rewind();
  auto& cap = gufo::mem::state_page_cap;
  auto yes = [] { return true; };
  auto no = [] { return false; };
  assert(cap.used() == 0 && cap.TryCreate(yes));
  Fixture live, control, restored;
  {
    auto id = live.adapter.CompatibilityIdentity();
    PrefixIndex index(live.ledger);
    index.Register(id, live.adapter.Components());
    RetentionPolicy policy(live.ledger, index, nullptr, 1);
    auto history = ExecutionHistory::Cold(live.ledger, live.adapter.Components(), id);
    live.Append(8, 41);
    control.Append(8, 41);
    assert(policy.Admit({live.tokens, id, {}}, [&] { return live.Capture(history); }));
    const auto old = live.tokens;
    auto lookup = [&] { return index.Lookup({id, old, InputIdentity(old.size())}); };
    auto hit = lookup();
    assert(hit.selected && hit.selected->checkpoint);
    std::optional<ChunkReference> pin = hit.selected->checkpoint->Components()[0].chunks[0].PinPersistence();
    live.Append(4, 97);
    control.Append(4, 97);
    const auto before = live.ledger.Snapshot();
    // Fail the second handle, unwind the first, preserve the live charge.
    unsigned attempts = 0;
    assert(!policy.Admit({live.tokens, id, {}}, [&]() -> std::shared_ptr<const Checkpoint> {
      ++attempts;
      assert(cap.TryCreate(yes));
      assert(!cap.TryCreate(no) && cap.used() == 2);
      assert(cap.Destroy(yes));
      throw std::bad_alloc();
    }));
    assert(attempts == 1 && cap.used() == 1);
    assert(live.ledger.Snapshot().bytes == before.bytes && lookup().selected);
    live.ledger.FailAfter(LedgerStep::kConvert, 1);
    assert(!policy.Admit({live.tokens, id, {}}, [&] { return live.Capture(history); }));
    const auto failed = live.ledger.Snapshot();
    assert(failed.bytes == before.bytes && failed.reserved_bytes == before.reserved_bytes);
    assert(failed.persistence_pinned_bytes == before.persistence_pinned_bytes);
    assert(policy.Size() == 1 && lookup().selected && live.slot->IsValid());
    AssertSameState(live, control);
    assert(cap.TryCreate(yes) && cap.TryCreate(yes));
    assert(!cap.TryCreate([] { std::abort(); return true; }));
    assert(!cap.Destroy(no) && cap.used() == 3);
    assert(cap.Destroy(yes) && cap.Destroy(yes));
    assert(policy.Admit({live.tokens, id, {}}, [&] { return live.Capture(history); }));
    assert(policy.Size() == 1 && !lookup().selected);
    auto current = index.Lookup({id, live.tokens, InputIdentity(live.tokens.size())});
    assert(current.selected && current.selected->checkpoint);
    assert(current.selected->checkpoint->Id() != hit.selected->checkpoint->Id());
    Fixture latest;
    latest.Restore(*current.selected->checkpoint);
    AssertSameState(latest, control);
    restored.Restore(*hit.selected->checkpoint);
    hit = {};
    assert(live.ledger.Snapshot().persistence_pinned_bytes > 0);
    pin.reset();
    assert(live.ledger.Snapshot().persistence_pinned_bytes == 0);
    restored.Append(4, 97);
    AssertSameState(restored, control);
    live.Append(1, 53);
    control.Append(1, 53);
    AssertSameState(live, control);
  }
  assert(live.ledger.Snapshot().total_bytes == 0);
  assert(cap.Destroy(yes) && cap.used() == 0);
  std::cout << "PASS: draft rewind, allocation refusal, pinned eviction, restore and continuation\n";
}
}  // namespace
