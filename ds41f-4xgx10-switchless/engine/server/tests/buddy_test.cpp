#undef NDEBUG
#include "../buddy.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "buddy_test FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

using srv::BuddyPool;

static void test_span_for() {
  BuddyPool bp;
  bp.init(80, 128, 16);
  CHECK(bp.span_for(1, 65536) == 1);
  CHECK(bp.span_for(65536, 65536) == 1);
  CHECK(bp.span_for(65537, 65536) == 2);
  CHECK(bp.span_for(131072, 65536) == 2);
  CHECK(bp.span_for(131073, 65536) == 4);
  CHECK(bp.span_for(262144, 65536) == 4);
  CHECK(bp.span_for(262145, 65536) == 8);
  CHECK(bp.span_for(524288, 65536) == 8);
  CHECK(bp.span_for(524289, 65536) == 16);
  CHECK(bp.span_for(1048576, 65536) == 16);
  CHECK(bp.span_for(2000000, 65536) == 16);
}

static void test_top_down_and_bottom_up() {
  BuddyPool bp;
  bp.init(80, 128, 16);
  CHECK(bp.check_invariants());

  int u0 = bp.find_free(1);
  CHECK(u0 == 0);
  bp.bind(0, u0, 1);

  int u1 = bp.find_free(1);
  CHECK(u1 == 1);
  bp.bind(1, u1, 1);

  int u_big = bp.find_free(16);
  CHECK(u_big == 112);
  bp.bind(2, u_big, 16);

  int u_big2 = bp.find_free(16);
  CHECK(u_big2 == 96);
  bp.bind(3, u_big2, 16);

  int u2 = bp.find_free(2);
  CHECK(u2 == 2);
  bp.bind(4, u2, 2);

  CHECK(bp.used_units() == 36);
  CHECK(bp.check_invariants());
}

static void test_unaligned_hole_and_oversized() {
  // nunits=8: bind four span-2 blocks at 0,2,4,6, free 2 and 4 -> [2,6) is contiguous but unaligned for span 4.
  BuddyPool bp;
  bp.init(8, 8, 16);
  bp.bind(0, 0, 2);
  bp.bind(1, 2, 2);
  bp.bind(2, 4, 2);
  bp.bind(3, 6, 2);
  bp.free_slot(1);
  bp.free_slot(2);
  CHECK(bp.find_free(4) == -1);
  std::vector<int> v;
  // All remaining slots pinned -> plan_alloc(4) must fail instead of returning unaligned u=2.
  CHECK(bp.plan_alloc(4, [](int) { return false; }, [](int) -> uint64_t { return 0; }, v) == -1);
  // Span larger than nunits must fail cleanly.
  CHECK(bp.find_free(16) == -1);
  CHECK(bp.plan_alloc(16, [](int) { return true; }, [](int) -> uint64_t { return 0; }, v) == -1);
  CHECK(bp.check_invariants());
}

static void test_oracle_property() {
  const int sizes[] = {1, 3, 8, 15, 16, 17, 20, 24, 40, 100, 128, 144};
  std::mt19937 rng(20261206);
  const int spans[] = {1, 2, 4, 8, 16};
  for (int nunits : sizes) {
    const int nslots = std::min(64, std::max(4, nunits + 4));
    BuddyPool bp;
    bp.init(nslots, nunits, 16);
    std::vector<uint64_t> lru(nslots, 0);
    std::vector<char> flying(nslots, 0);
    uint64_t clk = 0;

    for (int step = 0; step < 4000; ++step) {
      const int op = rng() % 10;
      if (op < 3) {
        const int s = rng() % nslots;
        if (bp.is_bound(s) && !flying[s]) {
          bp.free_slot(s);
          CHECK(bp.check_invariants());
        }
        continue;
      }
      if (op < 5) {
        const int s = rng() % nslots;
        if (bp.is_bound(s)) flying[s] = !flying[s];
        continue;
      }
      const int sp = spans[rng() % 5];
      auto can_ev = [&](int s) { return !flying[s]; };
      auto lru_of = [&](int s) { return lru[s]; };

      // Brute-force feasibility oracle: does any aligned [u, u+sp) exist with no flying owners?
      bool oracle_free = false;
      bool oracle_evict = false;
      for (int u = 0; u + sp <= nunits; u += sp) {
        bool all_free = true, all_ev = true;
        for (int s = 0; s < nslots; ++s) {
          if (!bp.is_bound(s)) continue;
          const int su = bp.slot_unit(s), ssp = bp.slot_span(s);
          if (su + ssp <= u || su >= u + sp) continue;
          all_free = false;
          if (flying[s]) all_ev = false;
        }
        if (all_free) oracle_free = true;
        if (all_ev) oracle_evict = true;
      }

      const int fu = bp.find_free(sp);
      CHECK((fu >= 0) == oracle_free);
      if (fu >= 0) CHECK((fu % sp) == 0 && fu + sp <= nunits);

      std::vector<int> victims;
      const int u = bp.plan_alloc(sp, can_ev, lru_of, victims);
      CHECK((u >= 0) == oracle_evict);
      if (u >= 0) {
        CHECK((u % sp) == 0 && u + sp <= nunits);
        BuddyPool copy = bp;
        for (int vs : victims) {
          CHECK(!flying[vs]);
          copy.free_slot(vs);
        }
        int ls = copy.pick_logical_slot(can_ev, lru_of);
        if (ls >= 0) {
          for (int vs : victims) bp.free_slot(vs);
          if (bp.is_bound(ls)) bp.free_slot(ls);
          bp.bind(ls, u, sp);
          lru[ls] = ++clk;
          flying[ls] = (rng() % 2) ? 1 : 0;
        }
      }
      CHECK(bp.check_invariants());
    }
  }
}

int main() {
  test_span_for();
  test_top_down_and_bottom_up();
  test_unaligned_hole_and_oversized();
  test_oracle_property();
  std::printf("buddy_test: ALL PASS\n");
  return 0;
}
