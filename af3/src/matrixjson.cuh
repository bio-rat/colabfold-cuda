#pragma once
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/syscall.h>

// The confidence files use fixed two-place decimals. Store the separator
// with each field so every common value needs one seven-byte copy.
namespace matrixjson {
struct Fields {
  char text[10000][8]{};
  Fields() {
    for (int i = 0; i < 10000; ++i) {
      auto p = text[i];
      p[0] = '0' + i / 1000; p[1] = '0' + i / 100 % 10; p[2] = '.';
      p[3] = '0' + i / 10 % 10; p[4] = '0' + i % 10; p[5] = ','; p[6] = ' ';
    }
  }
};

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline void appendRows(std::string& json, const float* values, int n, int i0, int i1) {
  static const Fields fields;
  char buf[8192];
  for (int i = i0; i < i1; ++i) {
    json += i ? ",\n  [" : "[";
    char* out = buf;
    for (int k = 0; k < n; ++k) {
      if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
      float v = values[(size_t)i * n + k];
      if (v >= 0 && v < 99.99f && !std::signbit(v)) {
        // Scaling binary32 by 100 is exact in binary64. Round half to
        // even as in to_chars, including exactly representable ties.
        double x = (double)v * 100;
        unsigned q = (unsigned)(x + 0.5);
        q -= (q - x == 0.5) & (q & 1);
        unsigned skip = q < 1000;
        std::memcpy(out, fields.text[q] + skip, 7);
        out += 7 - skip;
      } else {
        out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
        *out++ = ','; *out++ = ' ';
      }
    }
    json.append(buf, out - 2);
    json += ']';
  }
}
inline void append(std::string& json, const std::vector<float>& values, int n) {
  json += '[';
  appendRows(json, values.data(), n, 0, n);
  json += ']';
}
// append's text in pieces, to be written in order: the rows rendered by ranges on several threads (the last sample's
// confidence file is on the fold's clock, and 1,400 tokens' PAE is ~2M numbers). Each row is rendered exactly as append
// renders it, so the pieces together are the same bytes
// (how many threads a host loop over `work` items is cut across: one a `grain`, at most 8 and half the machine's.
// AF3_HOST_PAR=0: one)
inline int hostThreads(size_t work, size_t grain) {
  static const bool on = !(getenv("AF3_HOST_PAR") && !atoi(getenv("AF3_HOST_PAR")));
  static const size_t cap = (size_t)std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
  return on ? (int)std::max<size_t>(1, std::min(cap, work / grain)) : 1;
}
// (fable #705) The host tail's workers. A thread's start is ~100 us in this process, and the last sample's host work - on
// the fold's clock - started ten to forty of them (its tasks, and every loop's ranges). These threads are started once,
// sleep between folds, and are woken instead. A task is queued only when a sleeping worker is left for it; else a new
// worker starts with it, and past CAP the caller runs it itself - so a task that waits for another never waits for a
// worker. Host work only: no launch, no scratch<>(), nothing on STREAM (a sample's task does wait for its head's event,
// as its own thread did). AF3_HOST_POOL=0: a thread a task, as before
// (a worker's niceness above the launching thread's, 0: the same. The process's host work - the samples' scores and files,
// several threads each - is many runnable threads on few CPUs: on a 6-CPU slice at 200 tokens the thread that queues the
// confidence heads waited 1.5-5 ms for a CPU between two heads (nsys), the card idle. Below it, the workers take every
// CPU it leaves and none it wants. A thread a worker starts inherits it. The results are the same bytes either way)
inline int WORKER_NICE = 0;
inline void workerNice() {
  static thread_local int done = 0;
  if (WORKER_NICE <= done) return;
  setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), WORKER_NICE);     // (this thread only; best effort)
  done = WORKER_NICE;
}
struct HostPool {
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::function<void()>> q;
  int idle = 0, threads = 0;
  static constexpr int CAP = 64;
  void loop() {
    std::unique_lock<std::mutex> lk(m);
    for (;;) {
      ++idle;
      cv.wait(lk, [&] { return !q.empty(); });
      --idle;
      std::function<void()> f = std::move(q.front());
      q.pop_front();
      lk.unlock();
      workerNice();
      f();
      f = nullptr;
      lk.lock();
    }
  }
  // true: a worker has f. false: none is free and no more may start - the caller runs it
  bool give(std::function<void()> f) {
    std::unique_lock<std::mutex> lk(m);
    if (idle > (int)q.size()) { q.push_back(std::move(f)); lk.unlock(); cv.notify_one(); return true; }
    if (threads >= CAP) return false;
    ++threads;
    lk.unlock();
    try {
      std::thread([this, f = std::move(f)]() mutable { workerNice(); f(); f = nullptr; loop(); }).detach();
    } catch (...) {
      // (no thread: the caller, which gave a copy, runs its own)
      std::lock_guard<std::mutex> g(m);
      --threads;
      return false;
    }
    return true;
  }
  // up to n workers started now, idle: a task given later is a wake, not a thread's start (a start beside the samples'
  // scoring threads took the giving thread 0.5-4 ms; started from a thread the fold does not wait for)
  void reserve(int n) {
    std::unique_lock<std::mutex> lk(m);
    while (threads < std::min(n, CAP)) {
      ++threads;
      lk.unlock();
      try { std::thread([this] { workerNice(); loop(); }).detach(); }
      catch (...) { lk.lock(); --threads; return; }
      lk.lock();
    }
  }
};
inline bool hostPoolOn() {
  static const bool on = !(getenv("AF3_HOST_POOL") && !atoi(getenv("AF3_HOST_POOL")));
  return on;
}
// (never destroyed: its workers sleep on it. One a PROCESS: a fork()ed child - multigpu.cuh's ranks - has a copy of the
// parent's pool and none of its threads, so a task queued there would wait for ever; it starts its own on first use
// and never touches the copy, whose mutex may have been held at the fork. No lock here for the same reason)
inline HostPool& hostPool() {
  struct Owned { HostPool pool; long pid = 0; };
  static std::atomic<Owned*> cur{nullptr};
  const long me = (long)getpid();
  Owned* o = cur.load(std::memory_order_acquire);
  for (;;) {
    if (o && o->pid == me) return o->pool;
    Owned* fresh = new Owned;
    fresh->pid = me;
    if (cur.compare_exchange_strong(o, fresh, std::memory_order_acq_rel)) return fresh->pool;
    delete fresh;        // (another thread of this process was first: o is its pool now)
  }
}
// (std::async(std::launch::async, f) on a pool worker)
template <class F>
inline auto spawn(F&& f) -> std::future<decltype(f())> {
  using R = decltype(f());
  if (!hostPoolOn()) return std::async(std::launch::async, std::forward<F>(f));
  auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
  std::future<R> done = task->get_future();
  std::function<void()> run = [task] { (*task)(); };      // (a packaged_task keeps what f throws for the future's get())
  bool given = false;
  try { given = hostPool().give(run); } catch (...) {}     // (no room to queue it: here)
  if (!given) run();
  return done;
}
// (a pool task's future does not wait in its destructor as std::async's does: this does, for the futures it is given, so
// a scope left by an exception still waits for the tasks that read its locals)
template <class... F>
struct WaitAll {
  std::tuple<F&...> f;
  explicit WaitAll(F&... x) : f(x...) {}
  ~WaitAll() { std::apply([](auto&... x) { ((x.valid() ? x.wait() : void()), ...); }, f); }
};
template <class... F> WaitAll(F&...) -> WaitAll<F...>;
// (fn(k, i0, i1) over [0, n) cut into `parts` ranges, all done when this returns. Without the pool: range k on its own
// thread, range 0 on the caller. With it: the ranges are taken one at a time by the caller and by up to parts - 1 workers,
// whoever is first - the same ranges and the same fn(k, i0, i1) calls, so the same results; a worker that wakes after the
// last range was taken touches only the shared counter. fn is the caller's: this does not return, nor let an exception
// out, before every range that was taken has ended; what a range throws is kept, the first of them rethrown here)
template <class Fn>
inline void forRanges(int n, int parts, Fn&& fn) {
  parts = std::max(1, std::min(parts, std::max(n, 1)));
  if (parts > 1 && hostPoolOn()) {
    struct Job { std::atomic<int> next{0}, left{0}; std::mutex m; std::condition_variable cv; std::exception_ptr err; };
    auto job = std::make_shared<Job>();
    job->left.store(parts);
    auto* fp = &fn;
    std::function<void()> work = [job, fp, n, parts] {
      for (;;) {
        const int k = job->next.fetch_add(1);
        if (k >= parts) return;
        try { (*fp)(k, (int)((long long)n * k / parts), (int)((long long)n * (k + 1) / parts)); }
        catch (...) { std::lock_guard<std::mutex> g(job->m); if (!job->err) job->err = std::current_exception(); }
        if (job->left.fetch_sub(1) == 1) { std::lock_guard<std::mutex> g(job->m); job->cv.notify_all(); }
      }
    };
    try { for (int k = 1; k < parts; ++k) if (!hostPool().give(work)) break; } catch (...) {}   // (no worker: the caller takes the ranges)
    work();
    {
      std::unique_lock<std::mutex> lk(job->m);
      job->cv.wait(lk, [&] { return job->left.load() == 0; });
    }
    if (job->err) std::rethrow_exception(job->err);
    return;
  }
  std::vector<std::thread> th;
  th.reserve(parts - 1);
  for (int k = 1; k < parts; ++k) th.emplace_back([&fn, n, parts, k] { fn(k, (int)((long long)n * k / parts), (int)((long long)n * (k + 1) / parts)); });
  fn(0, 0, (int)((long long)n / parts));
  for (auto& t : th) t.join();
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline size_t renderRowsDirect(char* base, size_t cap, const float* values, int n, int i0, int i1, bool openB, bool closeB) {
  static const Fields fields;
  char* out = base;
  char* end = base + cap;
  if (openB) { if (end - out < 1) return 0; *out++ = '['; }
  for (int i = i0; i < i1; ++i) {
    if (end - out < 8) return 0;
    if (i) { out[0] = ','; out[1] = '\n'; out[2] = ' '; out[3] = ' '; out[4] = '['; out += 5; }
    else *out++ = '[';
    const float* row = values + (size_t)i * n;
    for (int k = 0; k < n; ++k) {
      if (__builtin_expect(end - out < 72, 0)) return 0;
      float v = row[k];
      if (v >= 0 && v < 99.99f && !std::signbit(v)) {
        double x = (double)v * 100;
        unsigned q = (unsigned)(x + 0.5);
        q -= (q - x == 0.5) & (q & 1);
        unsigned skip = q < 1000;
        std::memcpy(out, fields.text[q] + skip, 7);
        out += 7 - skip;
      } else {
        auto r = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2);
        if (r.ec != std::errc()) return 0;
        out = r.ptr;
        *out++ = ','; *out++ = ' ';
      }
    }
    out -= 2;
    *out++ = ']';
  }
  if (closeB) { if (end - out < 1) return 0; *out++ = ']'; }
  return (size_t)(out - base);
}
inline std::vector<std::string> renderParts(const float* values, int n, int parts) {
  parts = std::max(1, std::min(parts, std::max(n, 1)));
  static const bool directOn = ((getenv("AF3_POST_OPT") ? atoi(getenv("AF3_POST_OPT")) : 11) & 8) != 0;
  std::vector<std::string> piece(parts);
  auto rows = [&](int k) {
    const int i0 = (int)((long long)n * k / parts), i1 = (int)((long long)n * (k + 1) / parts);
    if (directOn && n > 0) {
      const size_t cap = (size_t)(i1 - i0) * ((size_t)n * 7 + 8) + 80;
      piece[k].resize(cap);
      const size_t written = renderRowsDirect(piece[k].data(), cap, values, n, i0, i1, k == 0, k == parts - 1);
      if (written > 0) { piece[k].resize(written); return; }
      piece[k].clear();
    }
    piece[k].reserve((size_t)(i1 - i0) * n * 7 + 16);
    if (k == 0) piece[k] += '[';
    appendRows(piece[k], values, n, i0, i1);
    if (k == parts - 1) piece[k] += ']';
  };
  forRanges(parts, parts, [&](int k, int, int) { rows(k); });
  return piece;
}
}  // namespace matrixjson
