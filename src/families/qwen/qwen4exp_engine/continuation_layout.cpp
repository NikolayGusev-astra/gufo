#include "src/runtime/c16_trial.hpp"
#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace gufo::models::qwen4exp {
namespace {
// Only KV8 may reuse the 4K trial's minimum copy envelope for a long
// window. This is neither a live row limit nor a snapshot truncation.
constexpr bool LongKv8Trial(std::uint32_t context) {
#if defined(GUFO_QWEN4_KV8)
  return context == 266240;
#else
  (void)context;
  return false;
#endif
}
bool IsDraft(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftResidual;
}
bool IsPool(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}
}  // namespace

ContinuationLayout::ContinuationLayout(const Config& c, bool mtp,
                                       std::uint32_t context,
                                       std::uint32_t kept_rows,
                                       std::size_t draft_window_bytes,
                                       std::uint32_t trunk_shards)
    : context_(context), ratio_(c.compress_ratio), mtp_(mtp),
      c16_eligible_(c.MatchGeometry() == kQwen4_35B_A3BGeometry &&
                    (context == 4096 || context == 8448 ||
                     context == 16640 || context == 33024 ||
                     LongKv8Trial(context)) && mtp && trunk_shards == 1 &&
                    !draft_window_bytes) {
  if (!context || context > c.MaxContextLength() || !ratio_ ||
      !c.full_attention_interval || !c.num_layers || !c.AttentionKvDim() ||
      !c.indexer_head_dim || !c.indexer_top_k || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_v_heads || !c.HcDim() || !c.vocab_size ||
      (mtp && !kept_rows) || !trunk_shards ||
      c.ssm_num_k_heads % trunk_shards || c.ssm_num_v_heads % trunk_shards ||
      c.num_kv_heads % trunk_shards)
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
#if defined(GUFO_QWEN4_KV8)
  if (trunk_shards != 1 || draft_window_bytes || c.rope_scaling.Enabled() ||
      c.MatchGeometry() != kQwen4_35B_A3BGeometry || c.num_kv_heads != 2 ||
      c.head_dim != 256)
    throw std::invalid_argument("unsupported KV8 continuation geometry");
#endif
  // This rank's trunk heads, as the device model keeps them.
  const std::size_t key_dim =
      std::size_t{c.ssm_num_k_heads / trunk_shards} * c.ssm_head_dim;
  const std::size_t value_heads = c.ssm_num_v_heads / trunk_shards;
  const std::size_t conv_channels = 2 * key_dim + value_heads * c.ssm_head_dim;
  const std::size_t kv_dim =
      std::size_t{c.num_kv_heads / trunk_shards} * c.head_dim;
  const auto kv_bytes = [](std::size_t values) {
#if defined(GUFO_QWEN4_KV8)
    return values / 32 * 34;
#else
    return values * 2;
#endif
  };
  // Every pass pools the indexer blocks it completes, so a frontier keeps at
  // most one incomplete block of raw keys.
  raw_capacity_ = std::min(context, std::max(ratio_ - 1, 1U));
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            1,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? cache::Rows{256} : 0,
                            state},
                           part,
                           layer});
  };
  add(ContinuationPart::kTokens, sizeof(std::int32_t), 0);
  add(ContinuationPart::kLogits, 0, std::size_t{c.vocab_size} * sizeof(float));
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if (c.IsLinearLayer(layer)) {
      add(ContinuationPart::kConvolution, 0,
          std::size_t{c.ssm_conv_kernel - 1} * conv_channels * sizeof(float),
          layer);
      add(ContinuationPart::kRecurrent, 0,
          value_heads * c.ssm_head_dim * c.ssm_head_dim * sizeof(float), layer);
    } else {
      add(ContinuationPart::kKey, kv_bytes(kv_dim), 0, layer);
      add(ContinuationPart::kValue, kv_bytes(kv_dim), 0, layer);
      add(ContinuationPart::kPooledKeys, std::size_t{c.indexer_head_dim} * 2, 0,
          layer);
      add(ContinuationPart::kRawKeys, 0,
          std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float),
          layer);
    }
  }
  if (c.ple_layer >= 0)
    add(ContinuationPart::kPleHistory, 0,
        std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float));
  if (mtp) {
    add(ContinuationPart::kDraftKey, kv_bytes(c.AttentionKvDim()), 0);
    add(ContinuationPart::kDraftValue, kv_bytes(c.AttentionKvDim()), 0);
    add(ContinuationPart::kDraftPooledKeys, std::size_t{c.indexer_head_dim} * 2,
        0);
    add(ContinuationPart::kDraftRawKeys, 0,
        std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float));
    add(ContinuationPart::kDraftResidual, 0,
        std::size_t{c.HcDim()} * sizeof(float));
    add(ContinuationPart::kKeptHidden, 0,
        std::size_t{kept_rows} * c.HcDim() * sizeof(float));
  }
  if (draft_window_bytes)
    add(ContinuationPart::kDraftWindow, 0, draft_window_bytes);
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
    std::uint32_t draft_blocks) const {
  if (target > context_ || draft > target || blocks > target / ratio_ ||
      draft_blocks > draft / ratio_ ||
      target - blocks * ratio_ > raw_capacity_ ||
      draft - draft_blocks * ratio_ > raw_capacity_ ||
      (!mtp_ && (draft || draft_blocks)))
    throw std::invalid_argument("invalid qwen4exp continuation frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& component : components_) {
    const bool draft_part = IsDraft(component.part);
    // Private state belongs to this target checkpoint, including the lagging
    // predictor's residual and raw ring. Its execution frontier is recorded
    // by the draft row components and private metadata.
    positions.push_back(
        {component.descriptor.id,
         component.descriptor.kind == cache::ComponentKind::kPrivateState
             ? target
         : IsPool(component.part) ? (draft_part ? draft_blocks : blocks)
                                  : (draft_part ? draft : target)});
  }
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    bytes += component.descriptor.state_bytes;
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram, std::uint32_t concurrency) const {
  // Isolated wide16 trial: bound the actual backing grant, not just CLI RAM.
  const auto max_gib = (context_ == 33024 || LongKv8Trial(context_)) ? 15ULL
                       : context_ == 16640 ? 9ULL : 8ULL;
  const bool trial = concurrency == 16 && c16_eligible_ &&
                     gufo::c16::admitted && ram >= (6ULL << 30) &&
                     ram <= (max_gib << 30);
  if (!concurrency || (concurrency > 8 && !trial))
    throw std::invalid_argument("invalid continuation backing concurrency");
  // Private frontiers, rows and tails share the same committed pages. Fixed
  // per-component classes can exhaust private backing while rows remain free.
  // Contiguous page groups retain one payload owner and charge all slack.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  if (trial) {
    // Longer snapshots compete for spare pages at capture time.
    const auto copy_rows = LongKv8Trial(context_) ? 4096U : context_;
    // One prefix per session plus one tail per append component.
    // Pooled components hold one row per completed compression block.
    auto left = blocks / concurrency;
    for (const auto& c : components_) {
      const auto& d = c.descriptor;
      const auto rows = IsPool(c.part) ? copy_rows / ratio_ : copy_rows;
      const auto chunks = d.row_bytes ? (rows + 255) / 256 + 1 : 1;
      if (d.row_bytes && (d.rows_per_chunk != 256 || d.row_bytes > ram / 256))
        throw std::invalid_argument("C16 row geometry");
      const auto bytes = d.row_bytes ? d.row_bytes * 256 : d.state_bytes;
      const auto pages = bytes / page + (bytes % page != 0);
      if (pages > left / chunks)
        throw std::invalid_argument("C16 insufficient pages; use --cache-ram-bytes off");
      left -= pages * chunks;
    }
    gufo::c16::partial_copy = LongKv8Trial(context_);
  }
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t target,
                                         std::uint32_t draft,
                                         std::uint32_t blocks,
                                         std::uint32_t draft_blocks) const {
  const auto positions = Positions(target, draft, blocks, draft_blocks);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes += components_[i].descriptor.row_bytes * positions[i].valid_rows;
  return bytes;
}
}  // namespace gufo::models::qwen4exp
