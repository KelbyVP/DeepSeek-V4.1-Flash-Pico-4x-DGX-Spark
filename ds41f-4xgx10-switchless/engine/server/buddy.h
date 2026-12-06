#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace srv {

// Contiguous power-of-2 buddy-aligned KV unit pool over [0, nunits).
// Placements are always power-of-2 aligned (u % span == 0); primary key is best fit (smallest
// enclosing free buddy order), with tie-breaking bottom-up for small spans (<= 4 units) and
// top-down for large spans (>= 8 units) so short/medium and 512K/1M sessions pack from opposite ends.
// Note: a pool size that is not a multiple of max_span cannot place a max_span block in the tail.
class BuddyPool {
 public:
  void init(int nslots, int nunits, int max_span) {
    nslots_ = nslots;
    nunits_ = nunits;
    max_span_ = max_span;
    owner_.assign(std::max(0, nunits), -1);
    slot_unit_.assign(std::max(0, nslots), -1);
    slot_span_.assign(std::max(0, nslots), 0);
    used_ = 0;
  }

  bool enabled() const { return nunits_ > 0; }
  int nslots() const { return nslots_; }
  int nunits() const { return nunits_; }
  int max_span() const { return max_span_; }
  int used_units() const { return used_; }

  int slot_unit(int s) const {
    return (s >= 0 && s < nslots_) ? slot_unit_[s] : -1;
  }
  int slot_span(int s) const {
    return (s >= 0 && s < nslots_) ? slot_span_[s] : 0;
  }
  bool is_bound(int s) const { return slot_span(s) > 0; }

  int span_for(int need, int unit_ctx) const {
    int sp = 1;
    if (unit_ctx <= 0) return max_span_;
    while (sp < max_span_ && (int64_t)sp * unit_ctx < (int64_t)need) sp <<= 1;
    return sp;
  }

  void free_slot(int s) {
    if (s < 0 || s >= nslots_ || slot_span_[s] <= 0) return;
    const int u = slot_unit_[s];
    const int sp = slot_span_[s];
    int freed = 0;
    for (int i = 0; i < sp; ++i) {
      if (u + i >= 0 && u + i < nunits_ && owner_[u + i] == s) {
        owner_[u + i] = -1;
        ++freed;
      }
    }
    used_ -= freed;
    slot_unit_[s] = -1;
    slot_span_[s] = 0;
  }

  void bind(int s, int u, int span) {
    if (s < 0 || s >= nslots_) {
      std::fprintf(stderr, "buddy: bind bad slot %d of %d\n", s, nslots_);
      std::abort();
    }
    free_slot(s);
    if (span == 0) return;
    if (span < 1 || span > max_span_ || (span & (span - 1)) != 0 || u < 0 || (u % span) != 0 ||
        u + span > nunits_ || !range_free(u, span)) {
      std::fprintf(stderr, "buddy: bind bad range slot=%d u=%d span=%d nunits=%d\n", s, u, span, nunits_);
      std::abort();
    }
    slot_unit_[s] = u;
    slot_span_[s] = span;
    for (int i = 0; i < span; ++i) owner_[u + i] = s;
    used_ += span;
  }

  int find_free(int span) const {
    if (!enabled() || span < 1 || span > nunits_) return -1;
    const bool top_down = span >= 8;
    int best_u = -1;
    int best_order = max_span_ * 2 + 1;
    for (int u = 0; u + span <= nunits_; u += span) {
      if (!range_free(u, span)) continue;
      // Measure largest aligned power-of-2 free buddy block enclosing [u, u + span).
      int ord = span;
      while (ord * 2 <= max_span_) {
        const int next = ord * 2;
        const int base = (u / next) * next;
        if (base + next > nunits_ || !range_free(base, next)) break;
        ord = next;
      }
      const bool better = (best_u < 0) || (ord < best_order) ||
                          (ord == best_order && (top_down ? (u > best_u) : (u < best_u)));
      if (better) {
        best_u = u;
        best_order = ord;
      }
    }
    return best_u;
  }

  template <class CanEvict, class LruKey>
  int plan_alloc(int span, CanEvict&& can_evict, LruKey&& lru_key, std::vector<int>& victims) const {
    victims.clear();
    if (!enabled() || span < 1 || span > nunits_) return -1;
    const int free_u = find_free(span);
    if (free_u >= 0) return free_u;

    const bool top_down = span >= 8;
    int best_u = -1;
    uint64_t best_newest = UINT64_MAX;
    int best_vcount = INT32_MAX;
    std::vector<int> cand;
    for (int u = 0; u + span <= nunits_; u += span) {
      cand.clear();
      bool ok = true;
      uint64_t newest = 0;
      for (int i = 0; i < span; ++i) {
        const int s = owner_[u + i];
        if (s < 0) continue;
        if (!can_evict(s)) {
          ok = false;
          break;
        }
        if (std::find(cand.begin(), cand.end(), s) == cand.end()) {
          cand.push_back(s);
          const uint64_t k = lru_key(s);
          if (k > newest) newest = k;
        }
      }
      if (!ok) continue;
      const bool better = (best_u < 0) || (newest < best_newest) ||
                          (newest == best_newest && (int)cand.size() < best_vcount) ||
                          (newest == best_newest && (int)cand.size() == best_vcount &&
                           (top_down ? (u > best_u) : (u < best_u)));
      if (better) {
        best_u = u;
        best_newest = newest;
        best_vcount = (int)cand.size();
        victims = cand;
      }
    }
    return best_u;
  }

  template <class CanEvict, class LruKey>
  int pick_logical_slot(CanEvict&& can_evict, LruKey&& lru_key) const {
    for (int s = 0; s < nslots_; ++s) {
      if (slot_span_[s] == 0) return s;
    }
    int best = -1;
    uint64_t best_k = UINT64_MAX;
    for (int s = 0; s < nslots_; ++s) {
      if (!can_evict(s)) continue;
      const uint64_t k = lru_key(s);
      if (best < 0 || k < best_k) {
        best = s;
        best_k = k;
      }
    }
    return best;
  }

  // Verification helper for tests.
  bool check_invariants() const {
    if (!enabled()) return true;
    int counted = 0;
    std::vector<int> seen(nunits_, -1);
    for (int s = 0; s < nslots_; ++s) {
      const int sp = slot_span_[s];
      const int u = slot_unit_[s];
      if (sp == 0) {
        if (u != -1) return false;
        continue;
      }
      if (sp < 1 || sp > max_span_ || (sp & (sp - 1)) != 0) return false;
      if (u < 0 || u + sp > nunits_ || (u % sp) != 0) return false;
      for (int i = 0; i < sp; ++i) {
        if (seen[u + i] != -1) return false;
        if (owner_[u + i] != s) return false;
        seen[u + i] = s;
      }
      counted += sp;
    }
    if (counted != used_) return false;
    for (int u = 0; u < nunits_; ++u) {
      if (seen[u] != owner_[u]) return false;
    }
    return true;
  }

 private:
  bool range_free(int u, int span) const {
    for (int i = 0; i < span; ++i)
      if (owner_[u + i] >= 0) return false;
    return true;
  }

  int nslots_ = 0;
  int nunits_ = 0;
  int max_span_ = 16;
  int used_ = 0;
  std::vector<int> owner_;
  std::vector<int> slot_unit_;
  std::vector<int> slot_span_;
};

}  // namespace srv
