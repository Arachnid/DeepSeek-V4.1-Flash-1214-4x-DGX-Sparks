// What a rank does about its peers' bootstrap sockets once the ring is up (ring.cpp: check_peers,
// put, get, proxy_loop, Ring's start and stop), apart from the sockets themselves, so that
// tests/peers_model.cpp runs these same functions through every state of a small ring. Plain values only:
// no clock, no I/O, no header.
#pragma once

namespace comm::peers {

// What a look at a neighbour's socket shows.
enum : unsigned {
  kData = 1,    // bytes to read (a barrier's token, an allgather's piece; the end of the stream reads too)
  kClosed = 2,  // the neighbour closed it or shut it down: its process exited, however it did
};
// What the proxy's look asks for and acts on. Only the closing of a socket counts: never data (the main
// thread's barriers and allgathers use these sockets while the proxy runs), never time.
constexpr unsigned kWatch = kClosed;

enum Side { kNone = -1, kNext = 0, kPrev = 1 };

// What a rank does next: nothing (gone == kNone), or it leaves the ring, exit status 3 and no core (the
// fault is in another rank, and a core would hold this rank's sockets open while it is written).
struct Verdict {
  Side gone = kNone;  // the neighbour whose socket closed
  bool shut = false;  // shut both sockets down first: the neighbours hear of it now, not after this process is torn down
};

// The proxy's look at both sockets, every 10 ms.
inline Verdict check(unsigned next, unsigned prev) {
  Verdict v;
  v.gone = next & kWatch ? kNext : prev & kWatch ? kPrev : kNone;
  v.shut = v.gone != kNone;
  return v;
}

// The main thread's own write (to the next rank) or read (from the previous one) found that neighbour
// gone, which a read that waits does before the proxy's next look: the same exit.
inline Verdict lost(Side s) { return {s, true}; }

// The proxy thread's loop goes on (and with it the looks) until the main thread tells it to stop.
inline bool proxy_runs(bool told_to_stop) { return !told_to_stop; }

// The mesh indexes sockets by absolute rank. Never treat unread control
// traffic as a death. The self entry has no socket.
template <int N>
inline int check_mesh(int self, const unsigned (&events)[N]) {
  for (int p = 0; p < N; ++p)
    if (p != self && (events[p] & kWatch)) return p;
  return kNone;
}

// The root collects one arrival per peer before releasing any. These
// schedules also drive the CPU model with synchronous (unbuffered) I/O.
template <class Send, class Receive>
void mesh_barrier(int rank, int ranks, Send send, Receive receive) {
  if (rank == 0) {
    for (int p = 1; p < ranks; ++p) receive(p);
    for (int p = 1; p < ranks; ++p) send(p);
  } else {
    send(0);
    receive(0);
  }
}

template <class Send, class Receive>
void mesh_broadcast(int rank, int ranks, int root, Send send, Receive receive) {
  if (rank == root) {
    for (int p = 0; p < ranks; ++p)
      if (p != rank) send(p);
  } else {
    receive(root);
  }
}

// A ring's start and its stop, as the main thread of every rank goes through them. A barrier is passed by
// one rank only once every rank has come to it.
enum class Step {
  kBarrier,
  kStartProxy,
  kStopProxy,  // told to stop
  kJoinProxy,  // and waited for: it looks at no socket from here on
  kClose,      // the sockets (and the links, the region)
};
// The first barrier: every queue pair is connected before a proxy runs (before anyone sends). The second:
// every proxy runs before a rank uses the ring.
constexpr Step kUp[] = {Step::kBarrier, Step::kStartProxy, Step::kBarrier};
// The first barrier: every rank is done with the ring before a proxy stops (a proxy relays for the others).
// The second: every proxy has ended before a socket closes, or a clean stop would pass for a death.
constexpr Step kDown[] = {Step::kBarrier, Step::kStopProxy, Step::kJoinProxy, Step::kBarrier, Step::kClose};

}  // namespace comm::peers
