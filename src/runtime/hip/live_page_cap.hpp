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

  // Hint for the refill worker only. TryCreate still owns the atomic debit.
  bool CanCreate(std::size_t count = 1) const noexcept {
    return count <= limit_ - used();
  }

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
// Per-cache throttle for in-flight payload bytes, NOT a physical charge.
// A ticket permits an attempt; only ReserveBacking owns storage. Do not
// subtract kBackingFree's complement here: that includes reservations by
// these same tickets and evictable checkpoints.
class CopyTicket {
  std::atomic<std::size_t>* pending_{};
  std::size_t held_{};

public:
  CopyTicket() = default;
  CopyTicket(const CopyTicket&) = delete;
  CopyTicket& operator=(const CopyTicket&) = delete;
  ~CopyTicket() {
    if (pending_)
      pending_->fetch_sub(held_);
  }
  bool Try(std::atomic<std::size_t>& pending, std::size_t bytes,
           std::size_t budget, std::size_t committed, std::size_t surrendered,
           std::size_t active, std::size_t pooled, std::size_t mapped) noexcept {
    if (pending_ || !active || active > 16 || surrendered > committed)
      return false;
    using W = GufoKv8Window;
    constexpr auto whole = 16 * W::Whole();
    constexpr auto rows = W::Session(W::window, W::window, 0) - W::Whole();
    // Single-device C16: Whole is backed at slot creation. Credit no
    // context mappings (possibly idle/aliased), future creates or loans.
    // Leave even the full active row demand in the live pool. This is a
    // veto, not a promise against subsequent admissions or pool changes.
    if (mapped < whole || pooled < active * rows ||
        whole + active * rows > GUFO_STATE_PAGE_CAP)
      return false;
    const auto resident = committed - surrendered;
    const auto room = resident < budget ? resident : budget;
    auto n = pending.load();
    do {
      if (n > room || bytes > room - n)
        return false;
    } while (!pending.compare_exchange_weak(n, n + bytes));
    held_ = bytes;
    pending_ = &pending;
    return true;
  }
};
}  // namespace gufo::mem
