#pragma once
#include <atomic>
#include <cstddef>

namespace gufo::mem {
// Count physical pool handles, not virtual mappings. A successful allocation
// owns one charge until its final release, including time on free lists.
class LivePageCap {
 public:
  explicit constexpr LivePageCap(std::size_t limit) noexcept : limit_(limit) {}
  std::size_t used() const noexcept { return used_.load(); }

  template<class Create>
  bool TryCreate(Create create) noexcept {
    auto n = used();
    do {
      if (n >= limit_) {
        ++refused_;
        return false;
      }
    } while (!used_.compare_exchange_weak(n, n + 1));
    if (create()) {
      ++created_;
      return true;
    }
    ++create_failed_;
    used_.fetch_sub(1);
    return false;
  }

  // Caller owns one distinct, unreleased handle. Never refund on failure.
  template<class Release>
  bool Destroy(Release release) noexcept {
    if (!used() || !release()) {
      ++release_failed_;
      return false;
    }
    ++released_;
    used_.fetch_sub(1);
    return true;
  }
  struct Pages {
    std::size_t limit, charged, created, released, refused, create_failed, release_failed;
    bool valid;
  };
  Pages ReadPages() const noexcept {
    // Monotone success counters bracket the charge load. Never spin
    // indefinitely on a busy pool or subtract inconsistent readings.
    Pages p{};
    for (int attempt = 0; attempt < 8; ++attempt) {
      p.created = created_.load();
      p.released = released_.load();
      p.charged = used();
      p.limit = limit_;
      if (created_.load() == p.created && released_.load() == p.released &&
          p.released <= p.created && p.created - p.released <= p.charged &&
          p.charged <= p.limit) {
        p.valid = true;
        break;
      }
    }
    p.refused = refused_.load();
    p.create_failed = create_failed_.load();
    p.release_failed = release_failed_.load();
    return p;
  }
 private:
  std::atomic<std::size_t> created_{}, released_{}, refused_{};
  std::atomic<std::size_t> create_failed_{}, release_failed_{};
  const std::size_t limit_;
  std::atomic<std::size_t> used_{0};
};

#ifdef GUFO_STATE_PAGE_CAP
static_assert(GUFO_STATE_PAGE_CAP >= 0);
inline constinit LivePageCap state_page_cap{GUFO_STATE_PAGE_CAP};
#endif

// Logical window, no KV sharing. Per-region rounding, not aggregate rounding.
struct GufoKv8Window {
  static constexpr std::size_t window = 266240, page = 2u << 20;
  static constexpr std::size_t Pages(std::size_t bytes) {
    return bytes / page + (bytes % page != 0);
  }
  static constexpr std::size_t Whole() { return 11 * Pages((window / 4 + 1) * 256); }
  static constexpr std::size_t Rows(std::size_t end, std::size_t margin) {
    return end >= window || margin >= window - end ? window : end + margin;
  }
  static constexpr std::size_t Session(std::size_t trunk, std::size_t draft,
                                       std::size_t margin) {
    return Whole() + 20 * Pages(Rows(trunk, margin) * 544) +
                     2 * Pages(Rows(draft, margin) * 544);
  }
};

#ifndef GUFO_STATE_PAGE_CAP
#error Define GUFO_STATE_PAGE_CAP consistently for the experimental build
#endif
// Additional veto for optional RAM copies. This is not a reservation for
// future decode. Actual handle creation still goes through TryCreate.
class CopyTicket {
  inline static std::atomic<std::size_t> pending{0};
  std::size_t held = 0;
 public:
  CopyTicket() = default;
  CopyTicket(const CopyTicket&) = delete;
  CopyTicket& operator=(const CopyTicket&) = delete;
  ~CopyTicket() { if (held) pending.fetch_sub(held); }
  bool Try(std::size_t bytes, std::size_t budget,
           std::size_t active = 16) noexcept {
    if (held) return false;
    if (!bytes) return true;
    constexpr auto page = GufoKv8Window::page;
    if (!active || active > 16) return false;
    // w49: all slots pay whole regions, only active slots pay full rows.
    // Assume no overlap with already charged handles, including pool stock.
    using W = GufoKv8Window;
    constexpr auto rows = W::Session(W::window, W::window, 0) - W::Whole();
    const auto live = 16 * W::Whole() + active * rows;
    constexpr std::size_t cap = GUFO_STATE_PAGE_CAP;
    const auto need = GufoKv8Window::Pages(bytes);
    auto n = pending.load();
    do {
      const auto used = state_page_cap.used();
      if (used >= cap || live >= cap - used) return false;
      auto room = cap - used - live;
      if (budget/page < room) room = budget/page;
      if (n > room || need > room - n) return false;
    } while (!pending.compare_exchange_weak(n,n+need));
    held = need;
    return true;
  }
};
}  // namespace gufo::mem
