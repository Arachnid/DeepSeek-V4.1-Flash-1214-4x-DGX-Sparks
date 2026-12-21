// TP=8 checks the direct mesh separately with the production host schedules,
// socket watch, flag mapping, byte ranges and eight-rank Direct-MR model.
// TP=4: A rank's dealings with its neighbours' sockets (comm/peers.h), model checked: the functions ring.cpp calls,
// run breadth-first through every state that rings of 4, 3 and 2 ranks reach (ring.cpp has 4: kRanks),
// against an environment that does its worst. Each rank is a main thread (peers::kUp, the ring in use, the
// stop broadcast of the engine or none as in ring_test, peers::kDown, the process's end) and a proxy thread
// (a look at both sockets, or its end once told); a barrier and an allgather are their single reads and
// writes, token by token. Between any two steps of any thread the environment may kill any rank (its
// sockets close at once, or stay open while a core is written), end a dead rank's teardown, run or hold
// back any thread (a proxy's look too), and fail or let pass a write to a neighbour that has gone.
//   c++ -std=c++17 -O2 -I engine -o /tmp/peers_model engine/comm/tests/peers_model.cpp && /tmp/peers_model
//   python3 engine/comm/tests/peers_mutants.py     # each deliberate bug in peers.h must fail this
//
// Invariants, at every state:
//   1  while no rank was killed, no rank leaves the ring (the exit for a neighbour's death) or aborts on a
//      socket: not at start-up, not in use, not in a clean stop, however the ranks' steps interleave
//   2  once a rank has closed its sockets in a clean stop, no proxy is running in any rank: a rank that
//      stopped cleanly is never taken for dead (kills or none)
//   3  while a rank uses the ring, every rank's proxy runs (no kill)
//   4  no proxy runs while a rank still connects its queue pairs (no kill)
//   5  a rank leaves only when the neighbour it names has closed its socket (kills or none)
// and from every state, with an environment that keeps still (each thread of each rank takes a step a
// round, each on what it saw when the round began; a dead rank's teardown ends with the round):
//   6  without a kill every rank ends its clean stop, within kRounds[..].clean rounds
//   7  after a kill every socket of every rank (rank 0's too) is closed within kRounds[..].kill rounds, and
//      where every survivor's proxy runs and its main thread has not come to the stop, within n / 2 rounds
//      (one look a rank of distance from the dead one; a rank leaves at its first look after a neighbour
//      has closed, and its own sockets close with it), and one more when the dead rank writes a core
// Not shown: that the kernel reports a closed socket as the model has it (a box that loses power or a
// cable closes none); the two threads' races on the descriptors; aborts elsewhere (die() on a failed
// completion writes a core where cores are written); the 10 ms themselves; the bootstrap before the
// sockets exist.
#include <array>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "comm/peers.h"
#include "comm/ring.h"

namespace peers = comm::peers;

#if DSGB10_RANKS == 4
constexpr int kMaxRanks = 4;
constexpr int kNever = 100;  // rounds: more than any run takes

// A main thread's steps. A barrier is kSend/kRecv twice (rank 0 writes first: ring.cpp barrier()), an
// allgather kSend, kRecv n - 1 times.
enum Op : uint8_t { kConnect, kSend, kRecv, kStart, kUse, kTell, kJoin, kClose, kExit };
const char* const kOpName[] = {"connected", "write", "read", "start-proxy", "done-with-the-ring", "tell-proxy",
                               "join-proxy", "close", "exit0"};
enum Proxy : uint8_t { kNoProxy, kRuns, kEnded };
enum How : uint8_t { kLives, kKilled, kLeft, kAborted, kClean };  // a ghost: how a rank came to its end

struct Rank {
  uint8_t pc = 0;  // the main thread's next step
  uint8_t proxy = kNoProxy, told = 0;
  uint8_t alive = 1;  // the process runs
  uint8_t open = 1;   // its two sockets (a dead rank's stay open while its core is written)
  uint8_t how = kLives;
};
struct State {
  Rank r[kMaxRanks];
  uint8_t tok[kMaxRanks] = {};  // tok[k]: bytes rank k wrote to its next rank that it has not read
};

// The universe: n ranks, all with the same steps.
struct Universe {
  int n = 4;
  bool bcast = true;  // the engine's stop broadcast before ~Ring (serve.cpp, cmd.cpp follow); ring_test has none
  std::vector<Op> prog[kMaxRanks];
  int use = 0, down = 0;  // where kUse is; ~Ring's first step
};

Universe universe(int n, bool bcast) {
  Universe u;
  u.n = n, u.bcast = bcast;
  for (int k = 0; k < n; ++k) {
    std::vector<Op>& p = u.prog[k];
    auto add = [&](peers::Step s) {
      switch (s) {
        case peers::Step::kBarrier:
          for (int lap = 0; lap < 2; ++lap) p.push_back(k == 0 ? kSend : kRecv), p.push_back(k == 0 ? kRecv : kSend);
          break;
        case peers::Step::kStartProxy: p.push_back(kStart); break;
        case peers::Step::kStopProxy: p.push_back(kTell); break;
        case peers::Step::kJoinProxy: p.push_back(kJoin); break;
        case peers::Step::kClose: p.push_back(kClose); break;
      }
    };
    p.push_back(kConnect);  // the queue pairs (Ring::Ring, connect_link)
    for (const peers::Step s : peers::kUp) add(s);
    u.use = (int)p.size();
    p.push_back(kUse);  // collectives, which need every proxy; its end is the environment's (the stop is given)
    if (bcast)
      for (int i = 0; i + 1 < n; ++i) p.push_back(kSend), p.push_back(kRecv);
    u.down = (int)p.size();
    for (const peers::Step s : peers::kDown) add(s);
    p.push_back(kExit);
  }
  return u;
}

void end(Rank& me, How how, bool open) {
  me = Rank{};
  me.alive = 0, me.open = open, me.how = how;
}
// ring.cpp leave(): exit 3; the kernel closes the sockets of a rank that did not shut them when it has torn
// the process down.
void leave(State& x, int k, peers::Verdict v) { end(x.r[k], kLeft, x.r[k].open && !v.shut); }

// What poll shows rank k on its socket to the next rank, and to the previous one.
unsigned seen_next(const Universe& u, const State& s, int k) {
  return s.r[(k + 1) % u.n].open ? 0 : peers::kClosed | peers::kData;
}
unsigned seen_prev(const Universe& u, const State& s, int k) {
  const int prev = (k + u.n - 1) % u.n;
  return (s.r[prev].open ? 0u : peers::kClosed | peers::kData) | (s.tok[prev] ? peers::kData : 0u);
}

// A write to a neighbour that has gone: the kernel may take it (the bytes are lost) or fail it.
bool may_fail(const Universe& u, const State& s, int k) {
  const Rank& me = s.r[k];
  return me.alive && me.open && u.prog[k][me.pc] == kSend && !s.r[(k + 1) % u.n].open;
}

// One step of rank k's main thread, on what it sees in `snap`, applied to x. False: it waits.
bool main_step(const Universe& u, const State& snap, State& x, int k, bool fails) {
  const Rank& was = snap.r[k];
  Rank& me = x.r[k];
  const int next = (k + 1) % u.n, prev = (k + u.n - 1) % u.n;
  switch (u.prog[k][was.pc]) {
    case kSend:  // ring.cpp put()
      if (!was.open) return end(me, kAborted, false), true;  // a closed descriptor: die()
      if (!snap.r[next].open) {
        if (fails) return leave(x, k, peers::lost(peers::kNext)), true;
      } else {
        ++x.tok[k];
      }
      break;
    case kRecv:  // ring.cpp get()
      if (!was.open) return end(me, kAborted, false), true;
      if (snap.tok[prev]) --x.tok[prev];
      else if (!snap.r[prev].open) return leave(x, k, peers::lost(peers::kPrev)), true;
      else return false;
      break;
    case kStart: me.proxy = kRuns; break;
    case kTell: me.told = 1; break;
    case kJoin:
      if (was.proxy == kRuns) return false;
      break;
    case kClose: me.open = 0; break;
    case kExit: return end(me, kClean, false), true;
    case kConnect:
    case kUse: break;
  }
  ++me.pc;
  return true;
}

using Key = std::array<uint64_t, 2>;
struct KeyHash {
  size_t operator()(const Key& k) const { return (size_t)(k[0] * 0x9e3779b97f4a7c15ull ^ (k[1] + 0x7f4a7c15ull) * 0xff51afd7ed558ccdull); }
};
// Everything in a state is read by a step or an invariant.
Key key(const State& s) {
  Key k{0, 0};
  for (int i = 0; i < kMaxRanks; ++i) {
    const Rank& r = s.r[i];
    k[0] = k[0] << 16 | (uint64_t)(r.pc | r.proxy << 6 | r.told << 8 | r.alive << 9 | r.open << 10 | r.how << 11);
    k[1] = k[1] << 8 | s.tok[i];
  }
  return k;
}

struct Label {
  uint8_t rank, kind, op;
};
enum : uint8_t { kMain, kWriteFails, kLook, kProxyEnds, kKill, kKillCore, kTornDown };

struct Search {
  Universe u;
  std::vector<State> nodes;
  std::vector<int32_t> parent;
  std::vector<Label> label;
  std::unordered_map<Key, bool, KeyHash> seen;
  std::unordered_map<Key, int8_t, KeyHash> rounds_of;  // need()'s answers
  int fails = 0;
  int worst_clean = 0, worst_kill = 0, worst_near = 0;

  std::string trace(int at) const {
    std::vector<int> path;
    for (int i = at; i > 0; i = parent[i]) path.push_back(i);
    std::string t;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      const Label& l = label[*it];
      t += " r" + std::to_string(l.rank) + ":";
      switch (l.kind) {
        case kMain: t += kOpName[l.op]; break;
        case kWriteFails: t += "write-fails"; break;
        case kLook: t += "look-leaves"; break;
        case kProxyEnds: t += "proxy-ends"; break;
        case kKill: t += "KILLED"; break;
        case kKillCore: t += "KILLED(core)"; break;
        case kTornDown: t += "torn-down"; break;
      }
    }
    return t;
  }
  void fail(int at, const Label* then, int inv, const char* what) {
    if (fails++ >= 3) return;
    std::string t = trace(at);
    if (then) t += " r" + std::to_string(then->rank) + (then->kind == kLook ? ":look-leaves" : ":?");
    std::printf("INVARIANT %d violated (%d ranks%s): %s\n  trace:%s\n", inv, u.n, u.bcast ? ", a stop broadcast" : "",
                what, t.c_str());
  }

  bool killed(const State& s) const {
    for (int k = 0; k < u.n; ++k)
      if (s.r[k].how == kKilled) return true;
    return false;
  }
  void invariants(const State& s, int at) {
    const bool kill = killed(s);
    bool closed = false, runs = false, all_run = true, uses = false, connects = false;
    for (int k = 0; k < u.n; ++k) {
      const Rank& r = s.r[k];
      if (!kill && r.how == kLeft) fail(at, nullptr, 1, "a rank left the ring, and no rank was killed");
      if (!kill && r.how == kAborted) fail(at, nullptr, 1, "a rank aborted on a socket, and no rank was killed");
      closed |= r.how == kClean || (r.alive && !r.open);
      runs |= r.alive && r.proxy == kRuns;
      all_run &= r.alive && r.proxy == kRuns;
      uses |= r.alive && r.pc == u.use;
      connects |= r.alive && u.prog[k][r.pc] == kConnect;
      if (s.tok[k] > 7) fail(at, nullptr, 0, "the model's count of bytes on a link overflows");
    }
    if (closed && runs) fail(at, nullptr, 2, "a rank closed its sockets in a clean stop while a proxy still runs");
    if (!kill && uses && !all_run) fail(at, nullptr, 3, "a rank uses the ring while some rank's proxy does not run");
    if (!kill && connects && runs) fail(at, nullptr, 4, "a proxy runs while a rank still connects its queue pairs");
  }

  void push(const State& x, int from, Label l) {
    if (!seen.emplace(key(x), true).second) return;
    nodes.push_back(x), parent.push_back(from), label.push_back(l);
    invariants(x, (int)nodes.size() - 1);
  }

  // The environment's moves from a state, and each thread's own step.
  void successors(int at) {
    const State s = nodes[at];
    for (int k = 0; k < u.n; ++k) {
      const Rank& me = s.r[k];
      const uint8_t rk = (uint8_t)k;
      if (!me.alive) {
        if (me.open) {  // the core is written, the process torn down
          State x = s;
          x.r[k].open = 0;
          push(x, at, {rk, kTornDown, 0});
        }
        continue;
      }
      for (int fails = 0; fails < 2; ++fails) {
        if (fails && !may_fail(u, s, k)) continue;
        State x = s;
        if (main_step(u, s, x, k, fails)) push(x, at, {rk, fails ? kWriteFails : kMain, u.prog[k][me.pc]});
      }
      if (me.proxy == kRuns) {  // ring.cpp proxy_loop(): once round the loop, with a look
        State x = s;
        if (!peers::proxy_runs(me.told)) {
          x.r[k].proxy = kEnded;
          push(x, at, {rk, kProxyEnds, 0});
        } else {
          const peers::Verdict v = peers::check(seen_next(u, s, k), seen_prev(u, s, k));
          if (v.gone != peers::kNone) {
            const Label l{rk, kLook, 0};
            if (s.r[v.gone == peers::kNext ? (k + 1) % u.n : (k + u.n - 1) % u.n].open)
              fail(at, &l, 5, "a rank left the ring for a neighbour whose socket had not closed");
            leave(x, k, v);
            push(x, at, l);
          }
        }
      }
      for (int core = 0; core < 2; ++core) {
        State x = s;
        end(x.r[k], kKilled, core && me.open);
        push(x, at, {rk, core ? kKillCore : kKill, 0});
      }
    }
  }

  // A round of the environment that keeps still.
  State round(const State& s, unsigned fail_mask) const {
    State x = s;
    for (int k = 0; k < u.n; ++k) {
      const Rank& me = s.r[k];
      if (!me.alive) continue;
      // the main thread first: a read that waits on a neighbour is woken when it goes, before the next look
      main_step(u, s, x, k, fail_mask >> k & 1);
      if (!x.r[k].alive || me.proxy != kRuns) continue;
      if (!peers::proxy_runs(me.told)) {
        x.r[k].proxy = kEnded;
      } else {
        const peers::Verdict v = peers::check(seen_next(u, s, k), seen_prev(u, s, k));
        if (v.gone != peers::kNone) leave(x, k, v);
      }
    }
    for (int k = 0; k < u.n; ++k)
      if (!s.r[k].alive && s.r[k].open) x.r[k].open = 0;
    return x;
  }
  // The rounds until every socket of every rank is closed (after no kill: by a clean stop), at worst over
  // the writes to a rank that has gone; kNever when a round changes nothing.
  int need(const State& s) {
    const Key ks = key(s);
    const auto it = rounds_of.find(ks);
    if (it != rounds_of.end()) return it->second;
    bool down = true, clean = true;
    unsigned choices = 0;
    for (int k = 0; k < u.n; ++k) {
      down &= !s.r[k].alive && !s.r[k].open;
      clean &= s.r[k].how == kClean || s.r[k].how == kLives;
      if (may_fail(u, s, k)) choices |= 1u << k;
    }
    int worst = 0;
    if (!killed(s) && !clean) {
      worst = kNever;
    } else if (!down) {
      for (unsigned mask = 0; mask < 1u << u.n; ++mask) {
        if (mask & ~choices) continue;
        const State x = round(s, mask);
        const int rest = key(x) == ks ? kNever : need(x);
        if (rest + 1 > worst) worst = rest + 1;
      }
      if (worst > kNever) worst = kNever;
    }
    rounds_of[ks] = (int8_t)worst;
    return worst;
  }
  void converges(int at) {
    const State& s = nodes[at];
    const int rounds = need(s);
    const bool kill = killed(s);
    if (rounds >= kNever) return fail(at, nullptr, kill ? 7 : 6, kill ? "after a kill, a surviving rank never ends" : "the clean stop never ends");
    if (!kill) {
      if (rounds > worst_clean) worst_clean = rounds;
      return;
    }
    if (rounds > worst_kill) worst_kill = rounds;
    bool near = true, core = false;  // near: every survivor's proxy runs, its main thread before ~Ring
    for (int k = 0; k < u.n; ++k) {
      const Rank& r = s.r[k];
      if (r.alive) near &= r.proxy == kRuns && r.pc < u.down;
      else core |= r.open;
    }
    if (!near) return;
    if (rounds - core > worst_near) worst_near = rounds - core;
    if (rounds - core > u.n / 2) fail(at, nullptr, 7, "after a kill with every proxy running, a socket is still open after n / 2 looks");
  }

  size_t run() {
    nodes.push_back(State{}), parent.push_back(0), label.push_back({0, 0, 0});
    for (int k = u.n; k < kMaxRanks; ++k) nodes[0].r[k] = Rank{0, 0, 0, 0, 0, kClean};  // no such rank
    seen.emplace(key(nodes[0]), true);
    for (size_t at = 0; at < nodes.size() && !fails; ++at) successors((int)at);
    for (size_t at = 0; at < nodes.size() && !fails; ++at) converges((int)at);
    return nodes.size();
  }
};

// Found by lowering each until the search failed. clean: a whole life from the first step (the steps of
// one rank, and a token goes one rank on a round). kill: the same less what a dead rank cuts short; the
// longest are the starts and stops in which no proxy runs, where a rank learns of a death only by its
// main thread's next read from the rank before it.
struct Rounds {
  int n;
  bool bcast;
  int clean, kill;
  size_t floor;  // about half of a healthy run's states: a search that stops exploring fails
};
constexpr Rounds kRounds[] = {
    {2, false, 40, 6, 140},   {2, true, 42, 6, 170},    {3, false, 56, 8, 1000},
    {3, true, 60, 8, 1900},   {4, false, 72, 11, 6500}, {4, true, 78, 11, 27000},
};

#else
namespace {
using namespace comm;

bool check_mesh_hello() {
  for (bool single_rail : {false, true}) {
    const mesh::Hello server{0, 4096, 1, mesh::features(true, single_rail, true)};
    const mesh::Hello legacy{1, 4096, 1, mesh::features(true, single_rail)};
    const mesh::Hello v1{1, 4096, 1, uint8_t(legacy.features | (1u << 2))};
    if (server.agrees(legacy) || legacy.agrees(server) || server.agrees(v1) ||
        !server.agrees({1, 4096, 1, mesh::features(true, single_rail, true)})) return false;
  }
  const mesh::Hello me{0, 4096, 1, 1};
  const mesh::Hello paired{1, 4096, 1, mesh::features(true, true)};
  if (me.agrees(paired) || paired.agrees(me) || !paired.agrees({0, 4096, 1, mesh::features(true, true)}) ||
      paired.agrees({0, 4096, 1, mesh::features(false, true)})) return false;
  for (unsigned p = 1; p < kRanks; ++p) {
    if (!me.agrees({p, 4096, 1, 1}) || me.agrees({p, 8192, 1, 1}) ||
        me.agrees({p, 4096, 0, 1}) || me.agrees({p, 4096, 2, 1}) ||
        me.agrees({p, 4096, 1, 0}) || me.agrees({p, 4096, 1, 1, kSlots - 1}) ||
        me.agrees({p, 4096, 1, 1, kSlots, 4})) return false;
  }
  return true;
}

// Check each receiver independently. Every sender has two distinct flags,
// and the rail ranges exactly tile the requested bytes at their original offsets.
bool check_mesh_layout() {
  static_assert(kRanks == 8 && kDomains == 2 && kNumWait == 14);
  for (int dst = 0; dst < kRanks; ++dst) {
    std::bitset<kNumWait> flags;
    for (int src = 0; src < kRanks; ++src) {
      if (src == dst) continue;
      for (int rail = 0; rail < kDomains; ++rail) {
        const int i = mesh::wait_index(dst, src, rail);
        if (i < 0 || i >= kNumWait || flags[i]) return false;
        flags.set(i);
      }
    }
    if (!flags.all()) return false;
    for (Op op : {kOpAllExchange, kOpReduceScatter}) {
      for (uint32_t size : {0u, 1u, 8u, 16u, 63u, 64u, 128u, 4095u, 4096u, 4097u, 1u << 20, UINT32_MAX / kRanks}) {
        const uint32_t n = op == kOpAllExchange ? size : kRanks * size;
        const uint32_t off = op == kOpAllExchange ? 0 : dst * size;
        const auto a = mesh::segment(op, n, dst, 0), b = mesh::segment(op, n, dst, 1);
        if (a.off != off || b.off != off + a.len || b.off + b.len != off + size ||
            a.len != size / 2 || b.len != size - a.len) return false;
      }
    }
  }
  return true;
}

// Model the production chain plan. Delay any one chain while all other
// CQEs retire (including during posting retries). Neither a sender's local
// credit nor a receiver's 14-flag wait can complete with a tail outstanding.
bool check_mesh_chains() {
  static_assert(sizeof(Flag) == 64 && offsetof(Flag, pad) == 16);
  for (bool enabled : {false, true})
    for (Op op : {kOpAllExchange, kOpReduceScatter})
      // Include the 1.5 and 2 MiB owner slices of 12 and 16 MiB W2 bands.
      for (uint32_t len : {0u, 1u, 2u, 255u, 256u, 257u, 923u, 924u, 925u, 1023u, 1024u, 1025u,
                           1u << 20, 1536u * 256 * 4, 2048u * 256 * 4}) {
        const auto plan = mesh::plan(op, op == kOpReduceScatter ? kRanks * len : len, enabled);
        const bool pair = enabled && len <= 1024;
        const int tails = pair ? 7 : 14;
        if (plan.paired != pair || plan.tails() != tails) return false;
        for (uint64_t seq = 1; seq <= 2 * kSlots; ++seq) {
          std::bitset<kNumWait> arrivals[kRanks];
          for (int src = 0; src < kRanks; ++src) {
            int rails[kDomains]{}, posted = 0;
            for (int dst = 0; dst < kRanks; ++dst) {
              if (src == dst) continue;
              const uint32_t base = op == kOpReduceScatter ? dst * len : 0;
              uint32_t cursor = base;
              for (int i = 0; i < plan.chains_per_peer(); ++i) {
                const int d = plan.rail(src, dst, seq, i);
                if (d < 0 || d >= kDomains || (pair ? d == plan.rail(src, dst, seq + 1, i) : d != i)) return false;
                ++rails[d];
                const auto part = plan.payload(dst, i);
                if (part.off != cursor || part.len > len - (cursor - base)) return false;
                cursor += part.len;
                const int first = mesh::wait_index(dst, src, i);
                for (int j = 0; j < (pair ? 2 : 1); ++j) {
                  const int flag = first + j;
                  if (flag >= kNumWait || flag != mesh::wait_index(dst, src, i + j) || arrivals[dst][flag]) return false;
                  arrivals[dst].set(flag);
                }
                ++posted;
              }
              if (cursor != base + len) return false;
            }
            if (posted != tails || (pair && (rails[0] < 3 || rails[1] < 3))) return false;
            for (int slow = 0; slow < posted; ++slow) {
              int pending = plan.tails();
              for (int i = posted - 1; i >= 0; --i)
                if (i != slow && --pending <= 0) return false;
              if (--pending != 0) return false;
            }
          }
          for (const auto& flags : arrivals)
            if (!flags.all()) return false;
        }
      }
  return true;
}

// All combinations of data and/or closure on the seven sockets. Every
// survivor detects a closed peer in one look, regardless of pending data.
bool check_mesh_death() {
  for (int rank = 0; rank < kRanks; ++rank) {
    for (unsigned mask = 0; mask < 1u << (2 * (kRanks - 1)); ++mask) {
      unsigned seen[kRanks]{}, bits = mask;
      int gone = peers::kNone;
      for (int p = 0; p < kRanks; ++p) {
        if (p == rank) continue;
        seen[p] = bits & 3;
        bits >>= 2;
        if ((seen[p] & peers::kClosed) && gone == peers::kNone) gone = p;
      }
      if (peers::check_mesh(rank, seen) != gone) return false;
    }
  }
  return true;
}

// Run the real start/stop barriers, three broadcast chunks and the fallback
// allgather without any socket buffering. Enabled pairs are disjoint, so
// their order cannot affect progress. Propagate knowledge only send -> recv
// to also check barrier safety when writes return before their peer reads.
bool check_mesh_control() {
  enum Event { Send, Receive, Connect, Start, Use, Stop, Join, Close };
  struct Action {
    Event event;
    int peer = -1, tag = -1;
  };
  std::vector<Action> program[kRanks];
  for (int r = 0; r < kRanks; ++r) {
    auto& q = program[r];
    int tag = 0;
    auto send = [&](int p) { q.push_back({Send, p, tag}); };
    auto recv = [&](int p) { q.push_back({Receive, p, tag}); };
    auto step = [&](peers::Step s) {
      switch (s) {
        case peers::Step::kBarrier: peers::mesh_barrier(r, kRanks, send, recv); ++tag; break;
        case peers::Step::kStartProxy: q.push_back({Start}); break;
        case peers::Step::kStopProxy: q.push_back({Stop}); break;
        case peers::Step::kJoinProxy: q.push_back({Join}); break;
        case peers::Step::kClose: q.push_back({Close}); break;
      }
    };
    q.push_back({Connect});
    for (auto s : peers::kUp) step(s);
    q.push_back({Use});
    for (int chunk = 0; chunk < 3; ++chunk, ++tag) peers::mesh_broadcast(r, kRanks, 0, send, recv);
    for (int root = 0; root < kRanks; ++root, ++tag) peers::mesh_broadcast(r, kRanks, root, send, recv);
    for (auto s : peers::kDown) step(s);
  }
  size_t pc[kRanks]{};
  std::bitset<kRanks> known[kRanks][Close + 1];
  int closed = 0, transfers = 0;
  while (closed < kRanks) {
    bool progress = false;
    for (int r = 0; r < kRanks; ++r) {
      if (pc[r] == program[r].size()) continue;
      const Action a = program[r][pc[r]];
      if (a.event == Receive) continue;
      if (a.event == Send) {
        const int p = a.peer;
        if (p < 0 || p >= kRanks || p == r || pc[p] == program[p].size()) return false;
        const Action b = program[p][pc[p]];
        if (b.event != Receive || b.peer != r) continue;
        if (b.tag != a.tag) return false;
        for (int i = Connect; i <= Join; ++i) known[p][i] |= known[r][i];
        ++pc[p];
        ++transfers;
      } else {
        if (a.event == Join) {
          if (!known[r][Stop][r]) return false;
        } else if (a.event != Connect && !known[r][a.event - 1].all()) return false;
        known[r][a.event].set(r);
        if (a.event == Close) ++closed;
      }
      ++pc[r];
      progress = true;
    }
    if (!progress) return false;
  }
  return transfers == (4 * 2 + 3 + kRanks) * (kRanks - 1);
}
}  // namespace
#endif

// Direct-MR. All dependencies are monotone, so check ALL interleavings via
// transitive closure: A precedes B in every topological order iff A is an
// ancestor of B. Otherwise schedule only B's ancestors, then B, delaying A.
// No edge for elapsed time, equal GPU speeds, or remote arrival implying a
// local CQE. A proxy can overwrite remotely the instant it starts a post.
// Independent parts of a transfer can be collapsed: wait_all needs them ALL,
// and sent needs ALL chain CQEs, each of which can be delayed arbitrarily.
namespace bands {
constexpr int ranks = comm::kRanks, first = 9, last = first + 19, end = last + 8;
enum Event { Write, Post, Proxy, Sent, ToPrev, ToNext, DonePrev, DoneNext, Wait, Read, Count };
constexpr int id(int s, Event e, int r) { return (s * Count + e) * ranks + r; }
constexpr int events = (end + 1) * Count * ranks;
enum Fault { None, NoCredit, NoRelayGuard };

bool check(int depth, int slots, bool pipe_in, bool pipe_out, bool direct, Fault fault = None) {
  std::vector<std::bitset<events>> before(events);
  const int lag = slots - depth;
  // Sequence, event, rank is a topological order, not a scheduling constraint.
  // The check on every edge also rules out cyclic waits.
  for (int s = 1; s <= end; ++s) {
    for (int e = Write; e < Count; ++e) {
      for (int r = 0; r < ranks; ++r) {
        const int here = id(s, Event(e), r);
        const int prev = (r + ranks - 1) % ranks, next = (r + 1) % ranks;
        auto need = [&](int t, Event what, int peer) {
          if (t < 1) return;
          const int dep = id(t, what, peer);
          if (dep >= here) std::abort();
          before[here] |= before[dep];
          before[here].set(dep);
        };
        const bool dmr = first <= s && s <= last;
        const bool pipe = !dmr && (s < first ? pipe_in : pipe_out);
        const int start = s < first ? 1 : dmr ? first : last + 1;
        switch (e) {
          case Write:
            // Both streams drain the preceding kernel locally. DMR has no
            // further wait on the first P bands, then needs g - (P - 1)
            // completed bands. Bulk can copy two ahead of wait_all.
            need(start - 1, Read, r);
            if (dmr) {
              const int g = s - first;
              if (g >= depth) need(first - 1 + g - (depth - 1), Read, r);
            } else if (pipe) {
              need(s - 2, Wait, r);
            } else {
              need(s - 1, Read, r);
            }
            break;
          case Post:
            need(s, Write, r);
            if (pipe) {
              need(s - 1, Wait, r);
              need(s - 2, Read, r);
            }
            break;
          case Proxy:
            need(s, Post, r);
            need(s - 1, Proxy, r);  // doorbells can be published out of order
            break;
          case Sent: need(s, Proxy, r); break;
          case ToPrev:
          case ToNext:
            if (direct) break;
            need(s, Proxy, e == ToPrev ? next : prev);  // incoming A
            need(s - 1, Event(e), r);
            if (fault != NoRelayGuard) need(s - 1, e == ToPrev ? DoneNext : DonePrev, r);
            break;
          case DonePrev:
          case DoneNext:
            if (direct) break;
            need(s, e == DonePrev ? ToPrev : ToNext, r);
            need(s - 1, Event(e), r);  // contiguous CQE prefix, checked separately below
            break;
          case Wait:
            need(s, Post, r);
            need(s - 1, Wait, r);
            if (direct) {
              for (int p = 0; p < ranks; ++p)
                if (p != r) need(s, Proxy, p);
            } else {
              need(s, Proxy, prev);
              need(s, Proxy, next);
              need(s, ToNext, prev);
              need(s, ToPrev, next);
            }
            if (fault != NoCredit) need(s - lag, Sent, r);
            break;
          case Read:
            need(s, Wait, r);
            need(s - 1, Read, r);  // last CTA, not just the one polling flags
            break;
        }
      }
    }
  }
  bool remote = true, local = true, nic = true, relay = true;
  for (int s = slots + 1; s <= end; ++s) {
    const int old = s - slots;
    for (int r = 0; r < ranks; ++r) {
      const auto& write = before[id(s, Write, r)];
      const auto& send = before[id(s, Proxy, r)];
      local &= write[id(old, Read, r)];
      nic &= write[id(old, Sent, r)];
      for (int peer = 0; peer < ranks; ++peer) {
        if (peer == r) continue;
        // Opposite data can only be relayed after this send starts.
        remote &= send[id(old, Read, peer)];
      }
      if (!direct) {
        // This write replaces the source of BOTH onward relays.
        relay &= send[id(old, DoneNext, (r + 1) % ranks)];
        relay &= send[id(old, DonePrev, (r + ranks - 1) % ranks)];
      }
    }
  }
  // Require a remote-read counterexample below the bound, independently
  // of the local checks. Also kill mutants disabling either CQE guard.
  const bool safe = slots >= 2 * depth;
  return remote == safe && (!safe || (local && nic == (fault != NoCredit) && relay == (fault != NoRelayGuard)));
}

// Exhaust every posting and completion order of a proxy's two relay
// directions, including overtaking at a change of PCI domain. Keep the
// actual outstanding WRs independently of the production progress tracker.
struct Relays {
  int posted[2]{};
  uint64_t completed[2]{};
  comm::RelayProgress progress[2]{};
};
bool check_relays() {
  std::vector<Relays> todo(1);
  std::unordered_map<uint64_t, bool> seen;
  bool overtook = false;
  for (size_t i = 0; i < todo.size(); ++i) {
    const Relays x = todo[i];
    auto add = [&](Relays y) {
      uint64_t key = 0;
      for (int d : {0, 1}) {
        const int n = __builtin_ctzll(~y.completed[d]);
        const auto& p = y.progress[d];
        if (y.posted[d] - n > 2 || p.done != (uint64_t)n || p.second != bool(y.completed[d] >> (n + 1)))
          return false;
        overtook |= p.second;
        key = (key << 7) | (y.posted[d] * 3 + (y.posted[d] - n));
        key = key * 2 + p.second;
      }
      if (seen.emplace(key, true).second) todo.push_back(y);
      return true;
    };
    bool progress = false;
    for (int d : {0, 1}) {
      if (x.posted[d] < end && x.progress[1 - d].done >= (uint64_t)x.posted[d]) {
        Relays y = x;
        ++y.posted[d];
        if (!add(y)) return false;
        progress = true;
      }
      for (int j = 0; j < x.posted[d]; ++j) {
        if ((x.completed[d] >> j) & 1) continue;
        Relays y = x;
        y.completed[d] |= 1ull << j;
        y.progress[d].complete(j + 1);
        if (!add(y)) return false;
        progress = true;
      }
    }
    if (!progress && (x.progress[0].done != end || x.progress[1].done != end)) return false;
  }
  std::printf("Relay CQEs: %zu states, at most two outstanding per direction, no deadlock\n", todo.size());
  return overtook;
}
}  // namespace bands

bool check_bands() {
  using namespace bands;
  static_assert(comm::kDmrDepth == 3 && comm::kSendLag == comm::kSlots - comm::kDmrDepth);
  if (ranks == 4 && !check_relays()) return false;
  int cases = 0;
  for (int depth : {2, comm::kDmrDepth})
    for (bool direct : {false, true})
      for (bool in : {false, true})
        for (bool out : {false, true}) {
          if (ranks == 8 && !direct) continue;
          for (int slots = depth; slots <= 8; ++slots) {
            if (!check(depth, slots, in, out, direct))
              return std::printf("FAIL P=%d slots=%d direct=%d bulk in/out=%d/%d\n", depth, slots, direct, in, out), false;
            ++cases;
          }
          if (!check(depth, comm::kSlots, in, out, direct, NoCredit)) return false;
          if (!direct && !check(depth, comm::kSlots, in, out, direct, NoRelayGuard)) return false;
        }
  std::printf("Direct-MR: %d cases, 20 bands, plain/bulk entry and exit, %s, delayed reads and sends; "
              "min slots P=2: 4, P=3: 6; DevChannel %zu bytes\n",
              cases, ranks == 4 ? "direct/relay" : "direct mesh", sizeof(comm::DevChannel));
  return true;
}

int main(int argc, char** argv) {
#ifdef DSGB10_TEST_FLEET
  // The standalone mutation test builds just this file, without fleet.cpp.
  // With CMake, also allow checking a fleet file without opening a device.
  if (argc == 2) {
    const auto& f = comm::fleet(argv[1]);
    for (int r = 0; r < comm::kRanks; ++r)
      std::printf("rank %d: %s %s\n", r, f.rank[r].next_ip[0].c_str(), f.rank[r].next_ip[1].c_str());
    return 0;
  }
#endif
  if (!check_bands()) return 1;
#if DSGB10_RANKS == 8
  if (!check_mesh_hello()) return std::puts("FAIL: mesh hello agreement"), 1;
  if (!check_mesh_layout()) return std::puts("FAIL: mesh flag or segment mapping"), 1;
  if (!check_mesh_chains()) return std::puts("FAIL: mesh chain coverage or send credits"), 1;
  if (!check_mesh_death()) return std::puts("FAIL: mesh socket watch"), 1;
  if (!check_mesh_control()) return std::puts("FAIL: mesh barrier, broadcast or shutdown"), 1;
  std::puts("peers_model: 8 ranks, hello, 14 flags, 7/14 chains, paired and dual-rail ranges, 131072 socket states, barriers, broadcast and allgather OK");
#else
  size_t total = 0;
  for (const Rounds& want : kRounds) {
    Search s;
    s.u = universe(want.n, want.bcast);
    const size_t states = s.run();
    if (s.fails) return 1;
    total += states;
    std::printf("  %d ranks%s: %zu states; rounds to the end: %d clean, %d after a kill, %d with every proxy running\n",
                want.n, want.bcast ? ", a stop broadcast" : "", states, s.worst_clean, s.worst_kill, s.worst_near);
    if (states < want.floor) return std::printf("only %zu states explored (floor %zu)\n", states, want.floor), 1;
    if (s.worst_clean != want.clean || s.worst_kill != want.kill || s.worst_near != want.n / 2)
      return std::printf("the rounds a run needs have changed: the bounds are no longer the least\n"), 1;
  }
  std::printf("peers_model: %zu states, 5 invariants hold; every clean stop ends and every ring with a dead rank goes down\n", total);
#endif
  return 0;
}
