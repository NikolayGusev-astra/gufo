#pragma once
#include <atomic>
#include <cstddef>
#include <optional>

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
struct CopyClaims {
  std::size_t cap_bytes{}, charged_bytes{}, mapped_bytes{};
};

// Per-cache throttle for in-flight payload bytes, NOT a physical charge.
// A ticket permits an attempt; only ReserveBacking owns storage. Do not
// subtract kBackingFree's complement here: that includes reservations by
// these same tickets and evictable checkpoints.
class CopyTicket {
  std::atomic<std::size_t>* pending_{};
  std::size_t held_{};

public:
  enum class Reason {
    kNone, kCacheBusy, kInvalid, kChargeChanged, kGeometry,
    kClaims, kPool, kLegacyPool, kLegacyCap, kRoom
  };
  // Stack-only observations, not a second ledger snapshot. Absent = not read.
  struct Observation {
    bool granted_with_claims{};
    Reason reason{Reason::kNone};
    const char* detail{"unclassified"};
    bool credit_missed{};
    std::optional<bool> fixed;
    std::optional<std::size_t> active, cap, charged, credit, pooled, mapped,
        committed, surrendered, room, pending;
  } observed;
  bool Refuse(Reason reason, const char* detail) noexcept {
    observed.reason = reason;
    observed.detail = detail;
    return false;
  }
  bool Debited() const noexcept { return pending_ != nullptr; }
  CopyTicket() = default;
  CopyTicket(const CopyTicket&) = delete;
  CopyTicket& operator=(const CopyTicket&) = delete;
  ~CopyTicket() {
    if (pending_)
      pending_->fetch_sub(held_);
  }
  bool Try(std::atomic<std::size_t>& pending, std::size_t bytes,
           std::size_t budget, std::size_t committed, std::size_t surrendered,
           std::size_t active, std::size_t pooled, std::size_t mapped,
           CopyClaims claims = {}) noexcept {
    observed.pooled = pooled;
    observed.mapped = mapped;
    observed.committed = committed;
    observed.surrendered = surrendered;
    if (pending_) return Refuse(Reason::kInvalid, "held");
    if (!active || active > 16) return Refuse(Reason::kInvalid, "active");
    if (surrendered > committed) return Refuse(Reason::kInvalid, "surrendered");
    using W = GufoKv8Window;
    constexpr auto whole = 16 * W::Whole();
    constexpr auto rows = W::Session(W::window, W::window, 0) - W::Whole();
    if (mapped < whole)
      return Refuse(Reason::kInvalid, "mapped_below_whole");
    if (claims.cap_bytes) {
      // Fixed backing only. PoolFit has already excluded whole and backing.
      // Keep every unbacked claim (including unattached reservations) in
      // pooled handles. An idle mapping cancels at most its own charge;
      // never treat aliases, future creates or loans as free handles.
      constexpr std::size_t limit = GUFO_STATE_PAGE_CAP;
      const auto cap = W::Pages(claims.cap_bytes);
      if (whole > limit) return Refuse(Reason::kGeometry, "whole");
      if (cap > limit - whole) return Refuse(Reason::kGeometry, "cap");
      if (W::Pages(committed) > limit - whole - cap)
        return Refuse(Reason::kGeometry, "committed");
      if (!claims.charged_bytes) return Refuse(Reason::kClaims, "zero_charge");
      if (claims.charged_bytes > claims.cap_bytes)
        return Refuse(Reason::kClaims, "over_cap");
      if (claims.mapped_bytes > claims.charged_bytes)
        return Refuse(Reason::kClaims, "credit_over_charge");
      if (W::Pages(claims.mapped_bytes) > mapped - whole)
        return Refuse(Reason::kClaims, "credit_over_mapped");
      if (W::Pages(claims.charged_bytes - claims.mapped_bytes) > pooled)
        return Refuse(Reason::kPool, "pool");
    } else {
      if (pooled < active * rows) return Refuse(Reason::kLegacyPool, "legacy_pool");
      if (whole + active * rows > GUFO_STATE_PAGE_CAP)
        return Refuse(Reason::kLegacyCap, "legacy_cap");
    }
    const auto resident = committed - surrendered;
    const auto room = resident < budget ? resident : budget;
    auto n = pending.load();
    do {
      if (n > room || bytes > room - n) {
        observed.room = room;
        observed.pending = n;
        return Refuse(Reason::kRoom, bytes > room ? "payload" : "pending");
      }
    } while (!pending.compare_exchange_weak(n, n + bytes));
    held_ = bytes;
    pending_ = &pending;
    observed.granted_with_claims = claims.cap_bytes != 0;
    return true;
  }
};
}  // namespace gufo::mem
