// Mac-only stand-in for Vitis HLS hls_stream.h (C simulation semantics: unbounded FIFO).
#pragma once
#include <deque>
namespace hls { template <class T> class stream { std::deque<T> q; public:
  stream() {} stream(const char*) {} void write(const T& x) { q.push_back(x); }
  T read() { T x = q.front(); q.pop_front(); return x; } bool empty() const { return q.empty(); } }; }
