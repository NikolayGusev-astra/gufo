#pragma once
#include <atomic>
#include <cstdint>
#include <string>

namespace gufo::trio {
struct Metrics {
  using Cell = std::atomic<std::uint64_t>;
  Cell ram_budget_bytes{};
  Cell ram_hits{};
  Cell live_hits{};
  Cell disk_hits{};
  Cell misses{};
  Cell ram_tokens{};
  Cell live_tokens{};
  Cell ram_restored_bytes{};
  Cell ram_remapped_bytes{};
  Cell ram_captures{};
  Cell ram_copied_bytes{};
  Cell ram_admitted{};
  Cell ram_removed{};
  Cell ram_admission_refused{};
  Cell copy_limit_refused{};
  Cell ticket_refused{};
  Cell ticket_granted_legacy{};
  Cell ticket_granted_claims{};
  Cell ticket_refused_cache_busy{};
  Cell ticket_refused_invalid{};
  Cell ticket_refused_charge_changed{};
  Cell ticket_refused_geometry{};
  Cell ticket_refused_claims{};
  Cell ticket_refused_pool{};
  Cell ticket_refused_legacy_pool{};
  Cell ticket_refused_legacy_cap{};
  Cell ticket_refused_room{};
  Cell capture_refused{};
  Cell headroom_refused{};
  Cell mtp_rounds{};
  Cell mtp_proposed{};
  Cell mtp_accepted{};

  template<class Ticket>
  void RecordGrant(const Ticket& ticket) noexcept {
    if (!ticket.Debited()) return;
    auto& counter = ticket.observed.granted_with_claims ? ticket_granted_claims
                                                       : ticket_granted_legacy;
    ++counter;
  }

  void Lookup(bool live, bool disk, std::uint64_t tokens,
              std::uint64_t restored, std::uint64_t remapped) noexcept {
    if (!tokens) {
      ++misses;
    } else if (live) {
      live_tokens += tokens;
      ++live_hits;
    } else if (disk) {
      ++disk_hits;
    } else {
      ram_tokens += tokens;
      ram_restored_bytes += restored;
      ram_remapped_bytes += remapped;
      ++ram_hits;
    }
  }
  void Draft(std::uint32_t proposed, std::uint32_t accepted) noexcept {
    if (!proposed) return;
    mtp_proposed += proposed;
    mtp_accepted += accepted;
    ++mtp_rounds;
  }

  template<class Cap>
  std::string Render(const Cap& cap) const {
    std::string out;
    auto sample = [&](const char* key, std::uint64_t value) {
      out += "gufo_trio_";
      out += key;
      out += ' ';
      out += std::to_string(value);
      out += '\n';
    };
    sample("ram_budget_bytes", ram_budget_bytes.load());
    sample("ram_hits_total", ram_hits.load());
    sample("live_hits_total", live_hits.load());
    sample("disk_hits_total", disk_hits.load());
    sample("misses_total", misses.load());
    sample("ram_tokens_total", ram_tokens.load());
    sample("live_tokens_total", live_tokens.load());
    sample("ram_restored_bytes_total", ram_restored_bytes.load());
    sample("ram_remapped_bytes_total", ram_remapped_bytes.load());
    sample("ram_captures_total", ram_captures.load());
    sample("ram_copied_bytes_total", ram_copied_bytes.load());
    sample("ram_admitted_total", ram_admitted.load());
    sample("ram_removed_total", ram_removed.load());
    sample("ram_admission_refused_total", ram_admission_refused.load());
    sample("copy_limit_refused_total", copy_limit_refused.load());
    sample("ticket_refused_total", ticket_refused.load());
    const auto legacy = ticket_granted_legacy.load();
    const auto claims = ticket_granted_claims.load();
    sample("ticket_granted_total", legacy + claims);
    sample("ticket_granted_legacy_total", legacy);
    sample("ticket_granted_claims_total", claims);
    sample("ticket_refused_cache_busy_total", ticket_refused_cache_busy.load());
    sample("ticket_refused_invalid_total", ticket_refused_invalid.load());
    sample("ticket_refused_charge_changed_total", ticket_refused_charge_changed.load());
    sample("ticket_refused_geometry_total", ticket_refused_geometry.load());
    sample("ticket_refused_claims_total", ticket_refused_claims.load());
    sample("ticket_refused_pool_total", ticket_refused_pool.load());
    sample("ticket_refused_legacy_pool_total", ticket_refused_legacy_pool.load());
    sample("ticket_refused_legacy_cap_total", ticket_refused_legacy_cap.load());
    sample("ticket_refused_room_total", ticket_refused_room.load());
    sample("capture_refused_total", capture_refused.load());
    sample("headroom_refused_total", headroom_refused.load());
    sample("mtp_rounds_total", mtp_rounds.load());
    sample("mtp_proposed_total", mtp_proposed.load());
    sample("mtp_accepted_total", mtp_accepted.load());
    const auto p = cap.ReadPages();
    sample("pages_cap", p.limit);
    sample("pages_charged", p.charged);
    sample("pages_created_total", p.created);
    sample("pages_released_total", p.released);
    sample("pages_refused_total", p.refused);
    sample("pages_create_failed_total", p.create_failed);
    sample("pages_release_failed_total", p.release_failed);
    sample("pages_valid", p.valid);
    if (p.valid) {
      sample("pages_handles", p.created - p.released);
      sample("pages_pending", p.charged - (p.created - p.released));
    }
    return out;
  }
};
inline constinit Metrics metrics{};
}  // namespace gufo::trio
