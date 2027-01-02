// BytePiece: a byte-level unigram tokenizer and its Grow-and-Prune trainer.
//
// Search for "// [N]" or "// [N.M]". Start with the two path rules in [2.2]
// or the training loop in [8.4]. The implementation follows dependency order.
//
//   1. Foundations             BigVec, PyRef, SplitMix64, parallel_for
//   2. Segmentation            DoubleArrayTrie, forward_scores, traceback
//   3. Tokenizer model         BinLayout, TokenizerCore, encode_text
//   4. Corpus traversal        CorpusCache, CorpusReader, TrainingDecoder, TokenCounts
//   5. Vocabulary growth       PairRun, ByteCounts, MergeRanking, Growth
//   6. Constrained pruning     DeletionCost, PruneTarget, solve_prune, UnigramPruner
//   7. Leave-one-out scoring   UnigramLoo, SplitBatch, AnyGramConfig, Pruner
//   8. Training schedule       TrainingTier, TrainingPlan
//   9. CPython interface       py_encode, PyTokenizer_decode, py_train, PyInit__core
//
// Blogs:
// - https://kexue.fm/archives/9752
// - https://kexue.fm/archives/5476
// - https://kexue.fm/archives/9768
// - https://kexue.fm/archives/9811

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace bp {

// ============================================================================
// [1] Foundations
// ============================================================================

// [1.1] Token IDs and owned storage
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr int32_t kPadId = 0;
constexpr int32_t kBosId = 1;
constexpr int32_t kEosId = 2;
constexpr size_t kNumMetaTokens = 3;
constexpr size_t kNumBytes = 256;
constexpr const char* kMetaPieces[kNumMetaTokens] = {"<pad>", "<bos>", "<eos>"};

using Ids = std::vector<int32_t>;
using Offsets = std::vector<std::pair<int64_t, int64_t>>;
using PieceCounts = std::vector<std::pair<std::string, uint64_t>>;
using WordIds = std::vector<uint32_t>;

// OS-backed allocator for large arrays (>= 256 KiB): freed pages return directly to the kernel
// instead of lingering in per-thread malloc arenas; enables Linux Transparent Huge Pages and
// default-initializes trivial types on resize() to avoid touching physical pages before memcpy.
template <typename T>
struct BigAlloc {
    using value_type = T;
    static constexpr size_t kThreshold = 256u << 10;

    BigAlloc() = default;
    template <typename U>
    BigAlloc(const BigAlloc<U>&) noexcept {}

    T* allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = n * sizeof(T);
        if (bytes < kThreshold) return std::allocator<T>{}.allocate(n);
#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
        if (bytes >= (1u << 20)) madvise(p, bytes, MADV_HUGEPAGE);
#endif
        return static_cast<T*>(p);
#endif
    }

    void deallocate(T* p, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (bytes < kThreshold) { std::allocator<T>{}.deallocate(p, n); return; }
#ifdef _WIN32
        VirtualFree(p, 0, MEM_RELEASE);
#else
        munmap(p, bytes);
#endif
    }

    template <typename U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }

    template <typename U>
    bool operator==(const BigAlloc<U>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const BigAlloc<U>&) const noexcept { return false; }
};

template <typename T>
using BigVec = std::vector<T, BigAlloc<T>>;

// [1.2] Python references, thread state and errors
struct PyRef {
    PyObject* p = nullptr;
    PyRef() = default;
    explicit PyRef(PyObject* obj) : p(obj) {}
    ~PyRef() { Py_XDECREF(p); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& other) noexcept : p(other.p) { other.p = nullptr; }
    PyRef& operator=(PyRef&& other) noexcept {
        Py_XDECREF(p);
        p = other.p;
        other.p = nullptr;
        return *this;
    }
    PyObject* release() { PyObject* t = p; p = nullptr; return t; }
    operator PyObject*() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

struct AllowThreads {
    PyThreadState* state;
    AllowThreads() : state(PyEval_SaveThread()) {}
    ~AllowThreads() { PyEval_RestoreThread(state); }
};

static PyObject* py_err(PyObject* exc, const char* msg) {
    PyErr_SetString(exc, msg);
    return nullptr;
}

static bool fail(const char* msg, PyObject* exc = PyExc_ValueError) {
    PyErr_SetString(exc, msg);
    return false;
}

template <typename... Args>
static bool failf(PyObject* exc, const char* fmt, Args... args) {
    PyErr_Format(exc, fmt, args...);
    return false;
}

// [1.3] Random streams and parallel work
static uint64_t clock_seed() {
    return static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x123456789abcdef0ULL) : state(seed) {}
    inline uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        return mix64(state);
    }
    inline double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

static int default_threads() {
    static const unsigned int hc = std::thread::hardware_concurrency();
    return hc ? static_cast<int>(hc) : 4;
}

template <typename Cancel>
struct ThreadGroup {
    Cancel cancel;
    std::vector<std::thread> pool;
    std::mutex mutex;
    std::exception_ptr error;

    ThreadGroup(int n, Cancel cancel) : cancel(cancel) { pool.reserve(n); }

    template <typename F>
    void start(F fn) {
        pool.emplace_back([this, fn] {
            try {
                fn();
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) error = std::current_exception();
                cancel();
            }
        });
    }

    void join() {
        for (auto& th : pool) th.join();
        pool.clear();
        if (error) std::rethrow_exception(error);
    }

    ~ThreadGroup() {
        if (pool.empty()) return;
        cancel();
        for (auto& th : pool) th.join();
    }
};

template <typename F>
static void run_threads(int n_threads, F&& fn) {
    if (n_threads <= 1) { fn(0); return; }
    ThreadGroup group(n_threads - 1, [] {});
    for (int t = 1; t < n_threads; ++t) group.start([&, t] { fn(t); });
    fn(0);
    group.join();
}

template <typename F>
static void parallel_for(size_t n, int n_threads, F&& fn) {
    if (n == 0) return;
    n_threads = std::min<int>(n_threads, std::min<size_t>(n, default_threads()));
    if (n_threads <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    size_t chunk = std::max<size_t>(1, n / (size_t(n_threads) * 16));
    std::atomic<size_t> next{0};
    run_threads(n_threads, [&](int tid) {
        for (size_t begin; (begin = next.fetch_add(chunk, std::memory_order_relaxed)) < n;) {
            for (size_t i = begin, end = std::min(n, begin + chunk); i < end; ++i) fn(i, tid);
        }
    });
}

// ============================================================================
// [2] Segmentation
// ============================================================================

// [2.1] XOR double-array trie: prefix matches are outgoing edges
struct TrieVal {
    double score = 0.0;
    int32_t id = -1;
    uint32_t len = 0;
};
static_assert(sizeof(TrieVal) == 16, "TrieVal must be 16 bytes");
using TrieEntries = std::vector<std::pair<std::string, TrieVal>>;

struct alignas(32) RootEntry {
    double score = 0.0;
    int32_t node = -1;
    int32_t id = -1;
    int32_t base = 0;
    int32_t has_long = 0;
};
static_assert(sizeof(RootEntry) == 32, "RootEntry must be 32 bytes");

// Compact depth-1 view for training Viterbi (score is NEG_INF when the byte is not a piece).
struct TrainRoot {
    double score;
    int32_t node;
    int32_t base;
    int32_t has_long;
};

class DoubleArrayTrie {
public:
    std::vector<int32_t> base_vec, check_vec;
    std::vector<TrieVal> val_vec;
    const int32_t* base = nullptr;
    const int32_t* check = nullptr;
    const TrieVal* val = nullptr;
    std::unique_ptr<double[]> fwd_score;
    BigVec<int32_t> node_id;
    TrainRoot train_root[kNumBytes];
    size_t size = 0;
    int32_t max_len = 1;
    double min_score = 0.0;
    bool xor_padded = false;
    RootEntry root[kNumBytes];

    // Derived lookup tables for training scans; never serialized.
    void build_train_accel() {
        if (empty() || !xor_padded) return;
        node_id.resize(size);
        for (size_t i = 0; i < size; ++i) node_id[i] = val[i].id;
        for (size_t b = 0; b < kNumBytes; ++b) {
            const RootEntry& r = root[b];
            train_root[b] = {r.id >= 0 ? r.score : NEG_INF, r.node, r.base, r.has_long};
        }
    }

    void sync() {
        set_view(base_vec.data(), check_vec.data(), val_vec.data(), base_vec.size(), max_len);
        xor_padded = true;
    }

    void set_view(const int32_t* b, const int32_t* c, const TrieVal* v, size_t n, int32_t ml) {
        base = b;
        check = c;
        val = v;
        size = n;
        max_len = ml;
        xor_padded = false;
    }

    void reset() {
        base_vec = {};
        check_vec = {};
        val_vec = {};
        fwd_score.reset();
        node_id = {};
        set_view(nullptr, nullptr, nullptr, 0, 1);
    }

    bool empty() const { return size == 0 || val == nullptr; }

    template <bool Checked = true>
    inline int32_t step(int32_t node, uint8_t byte) const {
        uint32_t next = uint32_t(base[node]) ^ byte;
        return (!Checked || next < size) && check[next] == node ? int32_t(next) : -1;
    }

    void init_root() {
        min_score = 0.0;
        if (!size) return;
        fwd_score.reset(new double[size]);
        for (size_t i = 0; i < size; ++i) {
            fwd_score[i] = val[i].id >= 0 ? val[i].score : NEG_INF;
            if (val[i].id >= 0 && val[i].score < min_score) min_score = val[i].score;
        }
        for (size_t b = 0; b < kNumBytes; ++b) {
            int32_t node = step(0, uint8_t(b));
            root[b] = {node >= 0 ? val[node].score : 0.0, node, node >= 0 ? val[node].id : -1,
                       node >= 0 ? base[node] : 0, 0};
        }
    }

    void build(TrieEntries entries) {
        auto by_key = [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second.id < b.second.id);
        };
        std::sort(entries.begin(), entries.end(), by_key);
        entries.erase(std::unique(entries.begin(), entries.end(),
                                  [](const auto& a, const auto& b) { return a.first == b.first; }),
                      entries.end());
        max_len = 1;
        node_id = {};
        size_t cap = std::max<size_t>(512, entries.size() * 2);
        base_vec.assign(cap, 0);
        check_vec.assign(cap, -1);
        val_vec.assign(cap, TrieVal{});
        check_vec[0] = 0;

        struct Frame { int32_t node; size_t lo, hi; uint32_t depth; };
        struct Child { uint8_t byte; size_t lo, hi; };
        std::vector<Frame> stack{{0, 0, entries.size(), 0}};
        std::vector<Child> children;
        size_t first_free = 1, multi_free = 1;
        uint32_t max_base = 0;

        while (!stack.empty()) {
            auto [node, lo, hi, depth] = stack.back();
            stack.pop_back();
            if (lo >= hi) continue;
            if (entries[lo].first.size() == depth) {
                val_vec[node] = entries[lo++].second;
                max_len = std::max(max_len, int32_t(depth));
            }
            if (lo >= hi) continue;

            children.clear();
            for (size_t cur = lo, nxt; cur < hi; cur = nxt) {
                uint8_t c = static_cast<uint8_t>(entries[cur].first[depth]);
                for (nxt = cur + 1; nxt < hi && static_cast<uint8_t>(entries[nxt].first[depth]) == c; ++nxt) {}
                children.push_back({c, cur, nxt});
            }

            const bool multi = children.size() > 1;
            size_t pos = multi ? std::max(first_free, multi_free) : first_free;
            size_t cand = 0, probes = 0;
            while (true) {
                while (pos < cap && check_vec[pos] != -1) ++pos;
                cand = pos ^ children.front().byte;
                if ((cand | 0xFF) >= cap) {
                    cap = std::max(cand | 0xFF, cap + cap / 2) + 1;
                    base_vec.resize(cap, 0);
                    check_vec.resize(cap, -1);
                    val_vec.resize(cap, TrieVal{});
                }
                bool ok = cand != 0 && check_vec[pos] == -1;
                for (size_t k = 1; ok && k < children.size(); ++k)
                    ok = check_vec[cand ^ children[k].byte] == -1;
                if (ok) break;
                ++probes;
                ++pos;
            }
            if (multi && probes >= 16) multi_free = pos;
            base_vec[node] = int32_t(cand);
            max_base = std::max(max_base, uint32_t(cand));
            for (size_t k = children.size(); k-- > 0;) {
                int32_t child = int32_t(cand ^ children[k].byte);
                check_vec[child] = node;
                stack.push_back({child, children[k].lo, children[k].hi, depth + 1});
            }
            while (first_free < cap && check_vec[first_free] != -1) ++first_free;
            if (multi_free < first_free) multi_free = first_free;
        }
        const size_t keep = size_t(max_base | 0xFFu) + 1;
        while (cap > keep && check_vec[cap - 1] == -1) --cap;
        base_vec.resize(cap);
        check_vec.resize(cap);
        val_vec.resize(cap);
        sync();
        init_root();
        for (const auto& [piece, v] : entries) {
            if (piece.size() > 1) root[uint8_t(piece[0])].has_long = 1;
        }
    }
};

// [2.2] Viterbi and sampling: choose one predecessor per endpoint
// An incoming edge updates the prefix score and decides whether to keep its predecessor.
struct Viterbi {
    bool operator()(double& best, double prefix, double score) const {
        const double path = prefix + score;
        if (!(path > best)) return false;  // Earlier starts win ties: longest last piece.
        best = path;
        return true;
    }
};

struct SamplePath {
    double alpha;
    SplitMix64& rng;

    bool operator()(double& log_z, double prefix, double score) const {
        const double path = prefix + alpha * score;
        if (log_z == NEG_INF) {
            log_z = path;
            return true;
        }
        // Scale the old mass and the new path by exp(-hi), then sample from their sum.
        const double old = log_z, hi = std::max(old, path);
        const double r = std::exp(std::min(old, path) - hi);
        log_z = hi + std::log1p(r);
        return rng.uniform() * (1.0 + r) < (path > old ? 1.0 : r);
    }
};

// Packed traceback record (node + tracked byte length) for non-compact training windows.
struct BestBack {
    int32_t node;
    int32_t len;
};
static_assert(sizeof(BestBack) == 8, "BestBack must be 8 bytes");

// [2.3] Forward scores and the bounded horizon
struct Segmentation {
    std::vector<double> ring;
    std::vector<int32_t> best_node;
    std::vector<uint8_t> best_len;
    std::vector<BestBack> best_back;
    bool compact = false;

    size_t prepare(int32_t n, int32_t max_len, bool track_len = false) {
        size_t r = 1;
        while (r <= size_t(max_len)) r <<= 1;
        if (ring.size() < r) ring.resize(r);
        std::fill_n(ring.begin(), r, NEG_INF);
        ring[0] = 0.0;
        compact = max_len <= 255 && n > 65536;
        const size_t count = size_t(n) + 1;
        const bool keep_both = track_len && !compact && max_len <= 255;
        if (compact || keep_both) {
            if (best_len.size() < count) best_len.resize(count);
        }
        if (!compact || keep_both) {
            if (best_node.size() < count) best_node.resize(count);
        }
        return r - 1;
    }

    // Ring + training-window buffers (does not touch best_node).
    size_t prepare_train(int32_t n, int32_t max_len, bool compact_mode) {
        size_t r = 1;
        while (r <= size_t(max_len)) r <<= 1;
        if (ring.size() < r) ring.resize(r);
        std::fill_n(ring.begin(), r, NEG_INF);
        ring[0] = 0.0;
        compact = compact_mode && max_len <= 255;
        const size_t count = size_t(n) + 1;
        if (compact) {
            if (best_len.size() < count) best_len.resize(count);
        } else {
            if (best_back.size() < count) best_back.resize(count);
        }
        return r - 1;
    }
};

// Every piece is an edge s -> e. The live scores span at most max_len + 1 byte boundaries.
// With TrackLen (max_len <= 255), non-compact windows also record piece lengths in best_len,
// so traceback can step the e -> s chain without dependent trie lookups.
template <bool Checked, class Update, bool TrackLen = false>
static bool forward_scores(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                           int32_t max_len, Segmentation& seg, Update update) {
    const size_t mask = seg.prepare(n, max_len, TrackLen);
    double* __restrict ring = seg.ring.data();
    const double* __restrict fwd_score = trie.fwd_score.get();

    const bool keep_len = seg.compact || (TrackLen && max_len <= 255);
    uint8_t* __restrict best_len = keep_len ? seg.best_len.data() : nullptr;
    int32_t* __restrict best_node = seg.compact ? nullptr : seg.best_node.data();
    for (int32_t s = 0; s < n; ++s) {
        const size_t cur = size_t(s) & mask;
        const double prefix = ring[cur];
        ring[cur] = NEG_INF;
        if (prefix == NEG_INF) continue;
        auto relax = [&](int32_t e, int32_t node, double score) {
            if (!update(ring[size_t(e) & mask], prefix, score)) return;
            if (best_len) best_len[e] = uint8_t(e - s);
            if (best_node) best_node[e] = node;
        };
        const RootEntry& r = trie.root[text[s]];
        if (r.id >= 0) relax(s + 1, r.node, r.score);
        const int32_t end = s + std::min(max_len, n - s);
        if (!r.has_long || s + 1 >= end) continue;
        const uint32_t next = uint32_t(r.base) ^ text[s + 1];
        if ((Checked && next >= trie.size) || trie.check[next] != r.node) continue;
        int32_t node = int32_t(next);
        for (int32_t e = s + 2; ; ++e) {
            if (fwd_score[node] != NEG_INF) relax(e, node, fwd_score[node]);
            if (e == end) break;
            node = trie.step<Checked>(node, text[e]);
            if (node < 0) break;
        }
    }
    return ring[size_t(n) & mask] != NEG_INF;
}

// Branchless Viterbi forward for training windows (XOR-padded tries, max_len <= 255).
// Non-piece nodes carry NEG_INF, so prefix + score == NEG_INF never satisfies strict > and leaves
// best scores/predecessors untouched (value-preserving store). Identical results to forward_scores.
template <bool Compact>
static bool forward_scores_train(const DoubleArrayTrie& trie, const uint8_t* __restrict text, int32_t n,
                                 Segmentation& seg) {
    const int32_t max_len = trie.max_len;
    const size_t mask = seg.prepare_train(n, max_len, Compact);
    double* __restrict ring = seg.ring.data();
    BestBack* __restrict best = Compact ? nullptr : seg.best_back.data();
    uint8_t* __restrict best_len = Compact ? seg.best_len.data() : nullptr;
    const double* __restrict fwd_score = trie.fwd_score.get();
    const int32_t* __restrict check = trie.check;
    const int32_t* __restrict base = trie.base;
    const TrainRoot* __restrict train_root = trie.train_root;
    const int32_t main_n = n > max_len ? n - max_len : 0;
    for (int32_t s = 0; s < n; ++s) {
        const size_t cur = size_t(s) & mask;
        const double prefix = ring[cur];
        ring[cur] = NEG_INF;
        if (prefix == NEG_INF) continue;
        const int32_t end = s < main_n ? s + max_len : n;
        auto relax = [&](int32_t e, int32_t node, double score) {
            const size_t slot = size_t(e) & mask;
            const double path = prefix + score;
            const bool win = path > ring[slot];
            ring[slot] = win ? path : ring[slot];
            if constexpr (Compact) {
                if (win) best_len[e] = uint8_t(e - s);
            } else {
                const BestBack old = best[e];
                best[e] = {win ? node : old.node, win ? e - s : old.len};
            }
        };
        const uint8_t b0 = text[s];
        const TrainRoot& tr = train_root[b0];
        relax(s + 1, tr.node, tr.score);
        if (!tr.has_long || s + 1 >= end) continue;
        const uint32_t first = uint32_t(tr.base) ^ text[s + 1];
        if (check[first] != tr.node) continue;
        int32_t node = int32_t(first);
        double score = fwd_score[first];
        int32_t nb = base[first];
        for (int32_t e = s + 2; ; ++e) {
            relax(e, node, score);
            if (e == end) break;
            const uint32_t next = uint32_t(nb) ^ text[e];
            if (check[next] != node) break;
            node = int32_t(next);
            score = fwd_score[next];
            nb = base[next];
        }
    }
    return ring[size_t(n) & mask] != NEG_INF;
}

// [2.4] Recover a path, optionally keeping the last window open
enum class PathOrder { Forward, Backward };

template <PathOrder Order, bool WithOffsets = false, class Id>
static int32_t traceback(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                         const Segmentation& seg, std::vector<Id>& out, Offsets* offsets = nullptr,
                         int64_t base = 0, bool last = true) {
    const auto* best_len = seg.compact ? seg.best_len.data() : nullptr;
    const auto* best_node = seg.compact ? nullptr : seg.best_node.data();
    auto len_at = [&](int32_t e) {
        return best_len ? int32_t(best_len[e]) : int32_t(trie.val[best_node[e]].len);
    };
    int32_t end_pos = n;
    if (!last) {
        const int32_t stop = std::max<int32_t>(1, n - trie.max_len);
        while (end_pos > stop) {
            int32_t step = len_at(end_pos);
            if (end_pos - step <= 0) break;
            end_pos -= step;
        }
    }

    size_t old_size = out.size();
    for (int32_t e = end_pos; e > 0;) {
        int32_t s, id;
        if (best_len) {
            s = e - best_len[e];
            const RootEntry& r = trie.root[text[s]];
            if (s + 1 == e) {
                id = r.id;
            } else {
                int32_t node = int32_t(uint32_t(r.base) ^ text[s + 1]);
                for (int32_t i = s + 2; i < e; ++i) node = trie.step<false>(node, text[i]);
                id = trie.val[node].id;
            }
        } else {
            int32_t node = best_node[e];
            s = e - trie.val[node].len;
            id = trie.val[node].id;
        }
        out.push_back(id);
        if constexpr (WithOffsets) offsets->emplace_back(base + s, base + e);
        e = s;
    }
    if constexpr (Order == PathOrder::Forward) {
        std::reverse(out.begin() + old_size, out.end());
        if constexpr (WithOffsets) std::reverse(offsets->end() - (out.size() - old_size), offsets->end());
    }
    return end_pos;
}

static int32_t unigram_decode(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                              Segmentation& seg, Ids& out, Offsets* offsets, int64_t base,
                              double alpha, SplitMix64& rng, bool last) {
    auto score = [&](auto rule) {
        return trie.xor_padded ? forward_scores<false>(trie, text, n, trie.max_len, seg, rule)
                               : forward_scores<true>(trie, text, n, trie.max_len, seg, rule);
    };
    if (alpha < 0) {
        if (!score(Viterbi{})) return -1;
    } else {
        if (trie.min_score < 0.0) alpha = std::min(alpha, 1e300 / -trie.min_score);
        if (!score(SamplePath{alpha, rng})) return -1;
    }
    if (offsets) return traceback<PathOrder::Forward, true>(trie, text, n, seg, out, offsets, base, last);
    return traceback<PathOrder::Forward>(trie, text, n, seg, out, nullptr, 0, last);
}

// [2.5] Alternative splits for deletion candidates
// Only the edge 0 -> n spans the whole piece. A length cap of n - 1 excludes exactly that edge.
static void alt_viterbi_split(const DoubleArrayTrie& trie, const std::string& w, std::vector<uint32_t>& out) {
    thread_local Segmentation seg;
    out.clear();
    const int32_t n = int32_t(w.size());
    if (n <= 1) return;
    const auto* text = reinterpret_cast<const uint8_t*>(w.data());
    if (forward_scores<false>(trie, text, n, std::min(n - 1, trie.max_len), seg, Viterbi{}))
        traceback<PathOrder::Forward>(trie, text, n, seg, out);
}

// ============================================================================
// [3] Tokenizer model
// ============================================================================

// [3.1] Normalized text, pieces and registration flags
static PyObject* g_nfc_func = nullptr;
static PyObject* g_nfc_name = nullptr;

struct Utf8Text {
    const char* data = nullptr;
    size_t len = 0;
    PyRef owner;
    bool nfc_same = true;
    bool need_char_map = false;

    bool init(PyObject* obj) {
        Py_INCREF(obj);
        owner = PyRef(obj);
        if (PyBytes_Check(obj)) {
            data = PyBytes_AS_STRING(obj);
            len = size_t(PyBytes_GET_SIZE(obj));
            return true;
        }
        if (!PyUnicode_Check(obj)) return fail("text must be str or bytes", PyExc_TypeError);
        if (!PyUnicode_IS_ASCII(obj)) {
#if PY_VERSION_HEX >= 0x03090000
            PyObject* argv[2] = {g_nfc_name, obj};
            owner = PyRef(PyObject_Vectorcall(g_nfc_func, argv, 2, nullptr));
#else
            owner = PyRef(PyObject_CallFunctionObjArgs(g_nfc_func, g_nfc_name, obj, nullptr));
#endif
            if (!owner) return false;
            nfc_same = (owner.p == obj);
            need_char_map = true;
            obj = owner.p;
        }
        Py_ssize_t n = 0;
        data = PyUnicode_AsUTF8AndSize(obj, &n);
        len = size_t(n);
        return data != nullptr;
    }
};

struct PieceSlot {
    const char* ptr = "";
    uint32_t len = 0;
    bool is_str = false;
};

struct AddedToken {
    std::string content;
    int32_t id = kPadId;
    bool lstrip = false, rstrip = false, atomic = true, special = true;
};

enum EncodeStatus { kOk = 0, kUnsegmentable = -1, kDisallowedSpecial = -2 };

struct EncodeError {
    int status = kOk;
    int32_t token_id = -1;
    size_t byte_pos = 0;
};

constexpr uint8_t kFlagAtomic = 1;
constexpr uint8_t kFlagSpecial = 2;

struct EncodeParams {
    double alpha = -1.0;
    bool add_bos = false, add_eos = false, want_offsets = false, split_special = false, char_offsets = false;
    int64_t max_length = -1;
    const uint8_t* allowed_mask = nullptr;
    const uint8_t* disallowed_mask = nullptr;
};

// [3.2] Binary layout shared by serialization and mapping
constexpr char kModelMagic[] = "BPC20002";

static inline size_t align8(size_t x) { return (x + 7) & ~size_t(7); }

struct BinHeader {
    char magic[sizeof(kModelMagic) - 1];
    uint32_t version, flags, num_pieces, num_special;
    uint64_t trie_size;
    uint32_t trie_max_len, special_trie_max_len;
    uint64_t special_trie_size, blob_size, reserved;
};
static_assert(sizeof(BinHeader) == 64, "BinHeader must be 64 bytes");

struct BinSpecMeta {
    int32_t token_id, s_idx;
    uint8_t lstrip, rstrip, flags, pad;
};
static_assert(sizeof(BinSpecMeta) == 12, "BinSpecMeta must be 12 bytes");

template <class T>
struct BinArray {
    size_t offset, count;

    const T* at(const uint8_t* data) const { return reinterpret_cast<const T*>(data + offset); }
    T* at(char* data) const { return reinterpret_cast<T*>(data + offset); }
    void copy(char* data, const T* src) const {
        if (count) std::memcpy(data + offset, src, count * sizeof(T));
    }
};

struct BinTrie {
    BinArray<int32_t> base, check;
    BinArray<TrieVal> val;

    void store(char* data, const DoubleArrayTrie& trie) const {
        base.copy(data, trie.base);
        check.copy(data, trie.check);
        val.copy(data, trie.val);
    }

    void map(const uint8_t* data, DoubleArrayTrie& trie, uint32_t max_len) const {
        trie.set_view(base.at(data), check.at(data), val.at(data), val.count, int32_t(max_len));
    }
};

// The writer measures the image before allocating it. The reader computes the same
// offsets within the supplied buffer. Version 2 skips exactly the counts section.
struct BinLayout {
    BinArray<uint32_t> lengths;
    BinArray<uint8_t> is_str;
    BinArray<double> scores;
    BinArray<uint64_t> counts;
    BinArray<char> blob;
    BinArray<BinSpecMeta> added;
    BinTrie trie, special_trie;
    size_t size = sizeof(BinHeader);

    template <class T>
    bool place(BinArray<T>& section, uint64_t count, size_t limit) {
        if (count > (limit - size) / sizeof(T)) return false;
        section = {size, size_t(count)};
        size += align8(section.count * sizeof(T));
        return size <= limit;
    }

    bool place(BinTrie& t, uint64_t n, size_t limit) {
        return place(t.base, n, limit) && place(t.check, n, limit) && place(t.val, n, limit);
    }

    bool init(const BinHeader& h, size_t limit) {
        const auto n = h.num_pieces;
        size = sizeof(BinHeader);
        return size <= limit && place(lengths, n, limit) && place(is_str, n, limit) &&
               place(scores, n, limit) && place(counts, h.version == 3 ? n : 0, limit) &&
               place(blob, h.blob_size, limit) && place(added, h.num_special, limit) &&
               place(trie, h.trie_size, limit) && place(special_trie, h.special_trie_size, limit);
    }
};

static inline bool is_space_byte(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// [3.3] Vocabulary ownership, lookup and construction
struct TokenizerCore {
    DoubleArrayTrie trie, special_trie;
    std::deque<std::string> owned_strings;
    std::vector<PieceSlot> pieces;
    std::vector<PyObject*> py_pieces, py_ids;
    std::vector<double> scores;
    std::vector<uint64_t> counts;
    std::unordered_map<std::string_view, int32_t> piece2id;
    bool piece2id_ready = false;
    std::vector<AddedToken> added_tokens;
    std::map<std::string, int32_t, std::less<>> added_str2idx;
    std::vector<uint8_t> is_special_id;
    bool special_first_byte[256] = {false};
    int special_first_count = 0;
    char special_first_char = 0;
    Py_buffer model_buffer{};  // Pins the mapped bytes referenced by the tries and piece slots.
    mutable std::atomic<uint64_t> rng_state{clock_seed()};

    ~TokenizerCore() {
        for (PyObject* p : py_pieces) Py_XDECREF(p);
        for (PyObject* p : py_ids) Py_XDECREF(p);
        if (model_buffer.obj) PyBuffer_Release(&model_buffer);
    }

    uint64_t next_seed() const {
        return mix64(rng_state.fetch_add(0x9e3779b97f4a7c15ULL, std::memory_order_relaxed));
    }

    static inline uint64_t derive_seed(uint64_t base, uint64_t idx) {
        return mix64(base + (idx + 1) * 0x9e3779b97f4a7c15ULL);
    }

    void resize_vocab(size_t vocab) {
        pieces.resize(vocab, PieceSlot{});
        scores.resize(vocab, 0.0);
        counts.resize(vocab, 0);
        py_pieces.resize(vocab, nullptr);
        is_special_id.resize(vocab, 0);
        if (!py_ids.empty()) py_ids.resize(vocab, nullptr);
    }

    void store_piece(int32_t id, const std::string& text, bool is_str) {
        owned_strings.push_back(text);
        const std::string& s = owned_strings.back();
        pieces[id] = {s.data(), uint32_t(s.size()), is_str};
    }

    PyObject* get_py_piece(int32_t id) {
        if (id < 0 || size_t(id) >= pieces.size())
            return py_err(PyExc_IndexError, "token id out of range");
        if (!py_pieces[id]) {
            const PieceSlot& s = pieces[id];
            py_pieces[id] = s.is_str ? PyUnicode_FromStringAndSize(s.ptr, s.len)
                                     : PyBytes_FromStringAndSize(s.ptr, s.len);
            if (!py_pieces[id]) return nullptr;
        }
        Py_INCREF(py_pieces[id]);
        return py_pieces[id];
    }

    PyObject* get_py_id(int32_t id) {
        if (py_ids.empty()) py_ids.assign(pieces.size(), nullptr);
        if (!py_ids[id]) py_ids[id] = PyLong_FromLong(id);
        PyObject* obj = py_ids[id];
        Py_XINCREF(obj);
        return obj;
    }

    void invalidate_added() {
        added_tokens.clear();
        added_str2idx.clear();
        piece2id.clear();
        piece2id_ready = false;
        std::fill(std::begin(special_first_byte), std::end(special_first_byte), false);
        special_first_count = 0;
        std::fill(is_special_id.begin(), is_special_id.end(), 0);
        for (size_t i = 0; i < std::min(kNumMetaTokens, is_special_id.size()); ++i) is_special_id[i] = 1;
    }

    void register_added(const AddedToken& st) {
        int32_t idx = int32_t(added_tokens.size());
        added_tokens.push_back(st);
        added_str2idx[st.content] = idx;
        if (st.special) is_special_id[st.id] = 1;
        if (st.atomic) {
            uint8_t b = static_cast<uint8_t>(st.content[0]);
            if (!special_first_byte[b]) {
                special_first_byte[b] = true;
                ++special_first_count;
                special_first_char = static_cast<char>(b);
            }
        }
    }

    void ensure_piece2id() {
        if (piece2id_ready) return;
        piece2id.reserve(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            std::string_view sv(pieces[i].ptr, pieces[i].len);
            if (!pieces[i].is_str && !sv.empty()) piece2id.emplace(sv, int32_t(i));
        }
        piece2id_ready = true;
    }

    bool is_special(int32_t id) const {
        return id >= 0 && (id < int32_t(kNumMetaTokens) || (size_t(id) < is_special_id.size() && is_special_id[id]));
    }

    bool init(PyObject* items) {
        PyRef seq(PySequence_Fast(items, "items must be a sequence of (bytes, id, score, count)"));
        if (!seq) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
        TrieEntries entries;
        entries.reserve(n);
        std::vector<uint64_t> raw_counts;
        raw_counts.reserve(n);
        bool has_counts = false;
        size_t vocab = kNumMetaTokens;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* tup = PySequence_Fast_GET_ITEM(seq.p, i);
            if (!PyTuple_Check(tup)) return fail("each item must be a (bytes, id, score, count) tuple", PyExc_TypeError);
            Py_buffer p{};
            int id = 0;
            double sc = 0.0;
            unsigned long long cnt = 0;
            if (!PyArg_ParseTuple(tup, "y*idK:items", &p, &id, &sc, &cnt)) return false;
            if (!std::isfinite(sc)) {
                PyBuffer_Release(&p);
                return fail("piece score must be finite");
            }
            has_counts |= cnt > 0;
            if (id >= static_cast<int>(kNumMetaTokens) && p.len > 0) {
                vocab = std::max(vocab, size_t(id) + 1);
                entries.emplace_back(std::string(static_cast<char*>(p.buf), p.len),
                                     TrieVal{sc, id, uint32_t(p.len)});
                raw_counts.push_back(cnt);
            }
            PyBuffer_Release(&p);
        }
        resize_vocab(vocab);
        if (has_counts) {
            for (size_t k = 0; k < entries.size(); ++k) counts[entries[k].second.id] = raw_counts[k];
        }
        for (size_t i = 0; i < kNumMetaTokens; ++i) store_piece(i, kMetaPieces[i], true);
        invalidate_added();
        for (const auto& [piece, val] : entries) {
            if (pieces[val.id].len > 0) return failf(PyExc_ValueError, "duplicate token id %d in vocabulary", val.id);
            store_piece(val.id, piece, false);
            scores[val.id] = val.score;
        }
        trie.build(std::move(entries));
        return true;
    }

    void build_accelerators() {
        uint32_t max_base = 0;
        for (size_t i = 0; i < trie.size; ++i) {
            if (trie.base[i] < 0) { max_base = ~0u; break; }
            max_base = std::max(max_base, uint32_t(trie.base[i]));
        }
        trie.xor_padded = (max_base | 0xFFu) < trie.size;
        trie.init_root();
        for (size_t i = kNumMetaTokens; i < pieces.size(); ++i) {
            if (pieces[i].len > 1 && !pieces[i].is_str)
                trie.root[uint8_t(pieces[i].ptr[0])].has_long = 1;
        }
    }

    // [3.4] Register and match added tokens
    bool set_added_tokens(PyObject* specs_obj) {
        PyRef seq(PySequence_Fast(specs_obj, "specs must be (str, id, lstrip, rstrip, atomic, special)"));
        if (!seq) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
        std::vector<AddedToken> specs;
        specs.reserve(n);
        std::unordered_map<int32_t, std::string> seen_ids;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* tup = PySequence_Fast_GET_ITEM(seq.p, i);
            if (!PyTuple_Check(tup)) return fail("each added token must be a 6-tuple", PyExc_TypeError);
            const char* s = nullptr;
            Py_ssize_t slen = 0;
            int tid = 0, ls = 0, rs = 0, at = 0, sp = 0;
            if (!PyArg_ParseTuple(tup, "s#iiiii:added_tokens", &s, &slen, &tid, &ls, &rs, &at, &sp))
                return false;
            if (slen == 0 || tid < 0) return fail("added token content must be non-empty and id >= 0");
            std::string content(s, slen);
            auto [prev, inserted] = seen_ids.emplace(tid, content);
            if (!inserted && prev->second != content)
                return failf(PyExc_ValueError, "token id %d cannot be shared by '%s' and '%s'",
                             tid, prev->second.c_str(), content.c_str());
            if (tid < static_cast<int>(kNumMetaTokens) && content != kMetaPieces[tid])
                return failf(PyExc_ValueError, "token id %d is reserved for built-in '%s'", tid, kMetaPieces[tid]);
            if (size_t(tid) < pieces.size() && pieces[tid].len > 0 && !pieces[tid].is_str)
                return failf(PyExc_ValueError, "token id %d is already occupied by a normal piece", tid);
            specs.push_back({std::move(content), tid, ls != 0, rs != 0, at != 0, sp != 0});
        }

        for (const auto& old : added_tokens) {
            if (size_t(old.id) >= kNumMetaTokens) {
                pieces[old.id] = PieceSlot{};
                Py_CLEAR(py_pieces[old.id]);
            }
        }
        invalidate_added();
        TrieEntries entries;
        for (const auto& spec : specs) {
            if (size_t(spec.id) >= pieces.size()) resize_vocab(spec.id + 1);
            Py_CLEAR(py_pieces[spec.id]);
            store_piece(spec.id, spec.content, true);
            if (spec.atomic)
                entries.emplace_back(spec.content, TrieVal{0.0, int32_t(added_tokens.size()),
                                                           uint32_t(spec.content.size())});
            register_added(spec);
        }
        if (entries.empty()) special_trie.reset();
        else special_trie.build(std::move(entries));
        return true;
    }

    int find_special(const char* text, size_t pos, size_t n, const EncodeParams& params,
                     size_t& match_len, int32_t& blocked_idx) const {
        if (!special_first_byte[static_cast<uint8_t>(text[pos])]) return -1;
        int32_t node = 0, best = -1;
        const size_t end = std::min(n, pos + size_t(special_trie.max_len));
        for (size_t e = pos + 1; e <= end; ++e) {
            node = special_trie.step(node, static_cast<uint8_t>(text[e - 1]));
            if (node < 0) break;
            int32_t idx = special_trie.val[node].id;
            if (idx < 0) continue;
            if (params.disallowed_mask && params.disallowed_mask[idx]) {
                blocked_idx = idx;
                return kDisallowedSpecial;
            }
            if (!params.split_special && (!params.allowed_mask || params.allowed_mask[idx])) {
                best = idx;
                match_len = e - pos;
            }
        }
        return best;
    }

    // [3.5] Segment ordinary spans between atomic matches
    int segment_range(const char* text, size_t n, size_t byte_base, const EncodeParams& params,
                      SplitMix64& rng, Ids& out, Offsets& offsets) const {
        constexpr size_t kMaxSegmentBytes = 1 << 30;
        thread_local Segmentation seg;
        for (size_t pos = 0; pos < n;) {
            const int32_t chunk_len = int32_t(std::min(kMaxSegmentBytes, n - pos));
            const bool last = pos + size_t(chunk_len) == n;
            const auto* bytes = reinterpret_cast<const uint8_t*>(text + pos);
            const int64_t base = int64_t(byte_base + pos);
            const int32_t used = unigram_decode(trie, bytes, chunk_len, seg, out,
                                                params.want_offsets ? &offsets : nullptr, base, params.alpha, rng, last);
            if (used <= 0) return kUnsegmentable;
            pos += size_t(used);
        }
        return kOk;
    }

    int encode_text(const char* text, size_t n, const EncodeParams& params, uint64_t seed,
                    Ids& out, Offsets& offsets, EncodeError* err = nullptr) const {
        out.clear();
        offsets.clear();
        auto emit = [&](int32_t id, int64_t s, int64_t e) {
            out.push_back(id);
            if (params.want_offsets) offsets.emplace_back(s, e);
        };
        if (params.add_bos) emit(kBosId, 0, 0);
        SplitMix64 rng(seed);
        auto segment = [&](size_t s, size_t e) { return segment_range(text + s, e - s, s, params, rng, out, offsets); };
        bool scan_special = !special_trie.empty() && (!params.split_special || params.disallowed_mask);

        size_t pos = 0, seg_start = 0;
        if (scan_special) {
            while (pos < n) {
                if (special_first_count == 1) {
                    const auto* base = text + pos;
                    const auto* hit = static_cast<const char*>(std::memchr(base, special_first_char, n - pos));
                    if (!hit) break;
                    pos = size_t(hit - text);
                }
                size_t match_len = 0;
                int32_t blocked_idx = -1;
                int idx = find_special(text, pos, n, params, match_len, blocked_idx);
                if (idx == kDisallowedSpecial) {
                    if (err) *err = {kDisallowedSpecial, added_tokens[blocked_idx].id, pos};
                    return kDisallowedSpecial;
                }
                if (idx < 0) {
                    ++pos;
                    continue;
                }
                const AddedToken& st = added_tokens[idx];
                size_t trimmed_end = pos;
                if (st.lstrip) {
                    while (trimmed_end > seg_start && is_space_byte(uint8_t(text[trimmed_end - 1]))) --trimmed_end;
                }
                if (trimmed_end > seg_start && segment(seg_start, trimmed_end) != kOk) return kUnsegmentable;
                emit(st.id, int64_t(pos), int64_t(pos + match_len));
                pos += match_len;
                if (st.rstrip) {
                    while (pos < n && is_space_byte(static_cast<uint8_t>(text[pos]))) ++pos;
                }
                seg_start = pos;
            }
        }
        if (seg_start < n && segment(seg_start, n) != kOk) return kUnsegmentable;

        if (params.max_length >= 0) {
            size_t keep = (params.add_bos ? 1 : 0) + size_t(params.max_length);
            if (out.size() > keep) {
                out.resize(keep);
                if (params.want_offsets) offsets.resize(keep);
            }
        }
        if (params.add_eos) emit(kEosId, 0, 0);
        return kOk;
    }

    // [3.6] Write and load the model image
    PyObject* serialize() const {
        BinHeader hdr{};
        std::memcpy(hdr.magic, kModelMagic, sizeof(hdr.magic));
        hdr.version = 3;
        hdr.flags = added_tokens.empty() ? 0 : 1;
        hdr.num_pieces = uint32_t(pieces.size());
        hdr.num_special = uint32_t(added_tokens.size());
        hdr.trie_size = trie.size;
        hdr.trie_max_len = uint32_t(trie.max_len);
        hdr.special_trie_size = special_trie.size;
        hdr.special_trie_max_len = uint32_t(special_trie.max_len);
        for (const auto& piece : pieces) hdr.blob_size += piece.len;

        BinLayout layout;
        if (!layout.init(hdr, PY_SSIZE_T_MAX)) return py_err(PyExc_OverflowError, "binary model too large");
        PyRef out(PyBytes_FromStringAndSize(nullptr, Py_ssize_t(layout.size)));
        if (!out) return nullptr;
        char* buf = PyBytes_AS_STRING(out.p);
        std::memset(buf, 0, layout.size);  // Includes alignment padding for reproducible images.
        std::memcpy(buf, &hdr, sizeof(hdr));
        layout.scores.copy(buf, scores.data());
        layout.counts.copy(buf, counts.data());
        auto* lengths = layout.lengths.at(buf);
        auto* is_str = layout.is_str.at(buf);
        char* dst = layout.blob.at(buf);
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& piece = pieces[i];
            lengths[i] = piece.len;
            is_str[i] = piece.is_str;
            std::memcpy(dst, piece.ptr, piece.len);
            dst += piece.len;
        }
        auto* meta = layout.added.at(buf);
        for (size_t k = 0; k < added_tokens.size(); ++k) {
            const auto& st = added_tokens[k];
            const uint8_t flags = (st.atomic ? kFlagAtomic : 0) | (st.special ? kFlagSpecial : 0);
            meta[k] = {st.id, int32_t(k), uint8_t(st.lstrip), uint8_t(st.rstrip), flags, 0};
        }
        layout.trie.store(buf, trie);
        layout.special_trie.store(buf, special_trie);
        return out.release();
    }

    bool load_binary(const uint8_t* data, size_t size) {
        if (size < sizeof(BinHeader)) return fail("invalid binary model: truncated header");
        BinHeader hdr;
        std::memcpy(&hdr, data, sizeof(hdr));
        if (std::memcmp(hdr.magic, kModelMagic, sizeof(hdr.magic)) != 0 ||
            (hdr.version != 2 && hdr.version != 3) || hdr.num_pieces < kNumMetaTokens)
            return fail("invalid or unsupported binary model format");
        BinLayout layout;
        if (!layout.init(hdr, size)) return fail("corrupted binary model: section out of bounds");

        resize_vocab(hdr.num_pieces);
        std::copy_n(layout.scores.at(data), layout.scores.count, scores.data());
        std::copy_n(layout.counts.at(data), layout.counts.count, counts.data());
        const auto* lengths = layout.lengths.at(data);
        const auto* is_str = layout.is_str.at(data);
        const char* blob = layout.blob.at(data);
        size_t pos = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (lengths[i] > layout.blob.count - pos) return fail("corrupted binary model: piece blob overflow");
            pieces[i] = {blob + pos, lengths[i], is_str[i] != 0};
            pos += lengths[i];
        }

        layout.trie.map(data, trie, hdr.trie_max_len);
        layout.special_trie.map(data, special_trie, hdr.special_trie_max_len);
        build_accelerators();
        invalidate_added();
        const auto* meta = layout.added.at(data);
        for (size_t k = 0; k < layout.added.count; ++k) {
            const auto& st = meta[k];
            const int32_t id = st.token_id;
            if (id < 0 || size_t(id) >= pieces.size() || pieces[id].len == 0)
                return fail("corrupted binary model: bad special token");
            const uint8_t flags = st.flags ? st.flags : (kFlagAtomic | kFlagSpecial);
            register_added({std::string(pieces[id].ptr, pieces[id].len), id, st.lstrip != 0, st.rstrip != 0,
                            (flags & kFlagAtomic) != 0, (flags & kFlagSpecial) != 0});
        }
        return true;
    }
};

// ============================================================================
// [4] Corpus traversal
// ============================================================================

// [4.1] Document boundaries and UTF-8 piece states
static inline bool is_utf8_continuation(uint8_t b) { return (b & 0xC0) == 0x80; }

static inline bool is_ascii_digit(uint8_t b) { return b >= '0' && b <= '9'; }

// isolate_digits: 0 = off, 1 = one chunk per ASCII digit, >= 2 (UINT64_MAX = inf) = maximal digit runs.
static void split_training_chunks(const char* text, size_t len, uint64_t isolate_digits,
                                  std::vector<std::string>& out) {
    if (!isolate_digits) {
        if (len) out.emplace_back(text, len);
        return;
    }
    for (size_t pos = 0; pos < len;) {
        size_t end = pos + 1;
        if (is_ascii_digit(uint8_t(text[pos]))) {
            while (isolate_digits > 1 && end < len && is_ascii_digit(uint8_t(text[end]))) ++end;
        } else {
            while (end < len && !is_ascii_digit(uint8_t(text[end]))) ++end;
        }
        out.emplace_back(text + pos, end - pos);
        pos = end;
    }
}

static uint8_t utf8_piece_kind(const std::string& s) {
    // 0=COMPLETE (valid UTF-8), 1=CONT (single 0x80..0xBF),
    // 2=NEED1, 3=NEED2, 4=NEED3 (valid proper prefix of one 2/3/4-byte char), 5=INVALID.
    const auto* p = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    if (n == 0) return 5;
    if (n == 1 && is_utf8_continuation(p[0])) return 1;
    for (size_t i = 0; i < n;) {
        uint8_t b = p[i];
        if (b < 0x80) { ++i; continue; }
        size_t need = (b >= 0xC2 && b <= 0xDF) ? 2 :
                      (b >= 0xE0 && b <= 0xEF) ? 3 :
                      (b >= 0xF0 && b <= 0xF4) ? 4 : 0;
        if (need == 0) return 5;
        const size_t avail = std::min(need, n - i);
        for (size_t k = 1; k < avail; ++k)
            if (!is_utf8_continuation(p[i + k])) return 5;
        if (avail > 1 && ((need == 3 && ((b == 0xE0 && p[i + 1] < 0xA0) || (b == 0xED && p[i + 1] >= 0xA0))) ||
                          (need == 4 && ((b == 0xF0 && p[i + 1] < 0x90) || (b == 0xF4 && p[i + 1] >= 0x90)))))
            return 5;
        if (avail < need) return i == 0 ? uint8_t(1 + need - avail) : 5;
        i += need;
    }
    return 0;
}

static inline bool utf8_merge_ok(uint8_t ku, uint8_t kv) {
    return (ku == 0 && kv == 0) || (ku >= 2 && ku <= 4 && kv == 1);
}

// [4.2] Read Python iterables in bounded batches
struct BatchQueue {
    struct Item { size_t idx; std::vector<std::string> docs; };
    std::queue<Item> q;
    std::mutex m;
    std::condition_variable not_empty, not_full;
    size_t max_batches;
    bool done = false;

    explicit BatchQueue(size_t cap) : max_batches(cap) {}

    void push(size_t idx, std::vector<std::string>&& batch) {
        std::unique_lock<std::mutex> lk(m);
        not_full.wait(lk, [&] { return done || q.size() < max_batches; });
        if (done) return;
        q.push({idx, std::move(batch)});
        not_empty.notify_one();
    }

    void close() {
        std::lock_guard<std::mutex> lk(m);
        done = true;
        not_empty.notify_all();
        not_full.notify_all();
    }

    bool pop(Item& item) {
        std::unique_lock<std::mutex> lk(m);
        not_empty.wait(lk, [&] { return !q.empty() || done; });
        if (q.empty()) return false;
        item = std::move(q.front());
        q.pop();
        not_full.notify_one();
        return true;
    }
};

struct Progress {
    std::string label;
    bool enabled;
    std::chrono::steady_clock::time_point t0, last;
    size_t docs = 0, bytes = 0, result = 0;

    Progress(std::string name, bool on)
        : label(std::move(name)), enabled(on), t0(std::chrono::steady_clock::now()), last(t0) {}

    ~Progress() {
        if (!enabled) return;
        double s = secs();
        if (result)
            std::fprintf(stderr, "[%s] done: %zu pieces in %.2fs\n", label.c_str(), result, s);
        else if (docs || bytes)
            std::fprintf(stderr, "[%s] done: %zu docs, %.1f MB in %.2fs (%.1f MB/s)\n",
                         label.c_str(), docs, bytes / 1e6, s, bytes / 1e6 / std::max(s, 1e-9));
        else
            std::fprintf(stderr, "[%s] done in %.2fs\n", label.c_str(), s);
        std::fflush(stderr);
    }

    double secs() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    bool ready() {
        if (!enabled) return false;
        auto now = std::chrono::steady_clock::now();
        if (now - last < std::chrono::seconds(30)) return false;
        last = now;
        return true;
    }

    void tick(size_t n_docs, size_t n_bytes) {
        docs += n_docs;
        bytes += n_bytes;
        if (!ready()) return;
        double s = secs();
        std::fprintf(stderr, "[%s] %zu docs, %.1f MB (%.1fs, %.1f MB/s)\n",
                     label.c_str(), docs, bytes / 1e6, s, bytes / 1e6 / std::max(s, 1e-9));
        std::fflush(stderr);
    }

    void step(size_t n_pieces) {
        if (!ready()) return;
        std::fprintf(stderr, "[%s] %zu pieces (%.1fs)\n", label.c_str(), n_pieces, secs());
        std::fflush(stderr);
    }
};

constexpr size_t kBatchDocs = 1000;
constexpr size_t kBatchBytes = 4 << 20;

template <typename WorkerFn, typename OnBatchFn = std::nullptr_t>
static int feed_texts_pipeline(PyObject* texts, uint64_t isolate_digits, int workers,
                               WorkerFn&& worker_fn, Progress* prog = nullptr,
                               OnBatchFn&& on_batch = nullptr) {
    PyRef it(PyObject_GetIter(texts));
    if (!it) return -1;
    BatchQueue queue(size_t(workers) * 2 + 2);
    std::atomic<bool> failed{false};
    ThreadGroup group(workers, [&] {
        failed.store(true);
        queue.close();
    });
    for (int t = 0; t < workers; ++t) {
        group.start([&, t]() {
            BatchQueue::Item item;
            while (!failed.load(std::memory_order_relaxed) && queue.pop(item))
                worker_fn(item.docs, t, item.idx);
        });
    }

    std::vector<std::string> batch;
    batch.reserve(kBatchDocs);
    size_t batch_idx = 0, batch_docs = 0, batch_bytes = 0;
    auto flush = [&]() {
        if (prog) prog->tick(batch_docs, batch_bytes);
        if constexpr (!std::is_same_v<std::decay_t<OnBatchFn>, std::nullptr_t>) on_batch(batch);
        AllowThreads gil;
        queue.push(batch_idx++, std::move(batch));
        batch.clear();
        batch.reserve(kBatchDocs);
        batch_docs = batch_bytes = 0;
    };
    int rc = 0;
    while (!failed.load(std::memory_order_relaxed)) {
        PyRef item(PyIter_Next(it.p));
        if (!item) {
            if (PyErr_Occurred()) rc = -1;
            break;
        }
        Utf8Text text;
        if (!text.init(item.p)) {
            rc = -1;
            break;
        }
        split_training_chunks(text.data, text.len, isolate_digits, batch);
        ++batch_docs;
        batch_bytes += text.len;
        if (batch.size() >= kBatchDocs || batch_bytes >= kBatchBytes) flush();
    }
    if (!batch.empty() && rc == 0 && !failed.load()) flush();
    if (rc != 0) failed.store(true);
    {
        AllowThreads gil;
        queue.close();
        group.join();
    }
    return rc;
}

// [4.3] Cache normalized spans in RAM or a temporary file
struct SpillFile {
    int fd = -1;

    bool open_temp() {
#ifndef _WIN32
        const char* tmpdir = std::getenv("TMPDIR");
        std::string tmpl = std::string((tmpdir && *tmpdir) ? tmpdir : "/tmp") + "/bp_bu_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        fd = mkstemp(buf.data());
        if (fd < 0) return false;
        unlink(buf.data());
        return true;
#else
        return false;
#endif
    }

    bool write_all(const void* data, size_t n) {
#ifndef _WIN32
        const auto* p = static_cast<const uint8_t*>(data);
        while (n > 0) {
            ssize_t w = ::write(fd, p, n);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            p += size_t(w);
            n -= size_t(w);
        }
        return true;
#else
        (void)data; (void)n; return false;
#endif
    }

    bool pread_all(void* dst, size_t n, uint64_t off) const {
#ifndef _WIN32
        auto* p = static_cast<uint8_t*>(dst);
        while (n > 0) {
            ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            p += size_t(r);
            off += size_t(r);
            n -= size_t(r);
        }
        return true;
#else
        (void)dst; (void)n; (void)off; return false;
#endif
    }

    void close_all() {
#ifndef _WIN32
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }

    ~SpillFile() { close_all(); }
};

// Dual-tier corpus cache: 16 MiB fixed RAM slabs up to `limit` bytes, then an anonymous
// unlinked POSIX spill file read via ~1 MiB `pread` batches (falls back to streaming if disabled/unavailable).
struct CorpusCache {
    static constexpr size_t kSlabBytes = 16u << 20;
    struct SlabChunk { uint32_t slab, off, len; };

    size_t limit;
    bool in_ram, in_spill = false;
    uint64_t total_stored = 0;
    std::vector<BigVec<uint8_t>> slabs;
    std::vector<SlabChunk> ram_chunks;
    std::vector<size_t> chunk_order;
    SpillFile spill;
    std::vector<uint64_t> spill_offs{0};
    std::vector<std::pair<size_t, size_t>> spill_batches;
    std::vector<uint8_t> io_buf;

    explicit CorpusCache(size_t cache_limit) : limit(cache_limit), in_ram(cache_limit > 0) {}

    bool cached() const { return in_ram || in_spill; }
    size_t n_chunks() const {
        return in_ram ? ram_chunks.size() : (in_spill ? spill_offs.size() - 1 : 0);
    }

    void append_batch(const std::vector<std::string>& batch) {
        if (!cached()) return;
        size_t add_bytes = 0;
        for (const auto& s : batch) add_bytes += s.size();
        if (in_ram && total_stored + add_bytes > limit) {
            in_ram = false;
            bool ok = spill.open_temp();
            for (size_t si = 0; ok && si < slabs.size(); ++si) {
                if (!slabs[si].empty()) ok = spill.write_all(slabs[si].data(), slabs[si].size());
                BigVec<uint8_t>().swap(slabs[si]);
            }
            if (ok) {
                spill_offs.clear();
                spill_offs.reserve(ram_chunks.size() + 1);
                uint64_t cur = 0;
                spill_offs.push_back(0);
                for (const auto& rc : ram_chunks) {
                    cur += rc.len;
                    spill_offs.push_back(cur);
                }
                in_spill = true;
            } else {
                spill.close_all();
                std::vector<uint64_t>().swap(spill_offs);
            }
            std::vector<BigVec<uint8_t>>().swap(slabs);
            std::vector<SlabChunk>().swap(ram_chunks);
        }
        if (in_ram) {
            for (const auto& s : batch) {
                const size_t n = s.size();
                if (n == 0) continue;
                if (slabs.empty() || slabs.back().size() + n > kSlabBytes) {
                    slabs.emplace_back();
                    slabs.back().reserve(std::max(kSlabBytes, n));
                }
                auto& sl = slabs.back();
                uint32_t off = uint32_t(sl.size());
                sl.resize(off + n);
                std::memcpy(sl.data() + off, s.data(), n);
                ram_chunks.push_back({uint32_t(slabs.size() - 1), off, uint32_t(n)});
                total_stored += n;
            }
        } else if (in_spill) {
            io_buf.resize(add_bytes);
            uint8_t* dst = io_buf.data();
            for (const auto& s : batch) {
                if (s.empty()) continue;
                std::memcpy(dst, s.data(), s.size());
                dst += s.size();
                total_stored += s.size();
                spill_offs.push_back(total_stored);
            }
            if (!spill.write_all(io_buf.data(), add_bytes)) {
                in_spill = false;
                spill.close_all();
                std::vector<uint64_t>().swap(spill_offs);
            }
        }
    }

    void prepare() {
        const size_t nc = n_chunks();
        if (in_ram && nc > 0) {
            chunk_order.resize(nc);
            std::iota(chunk_order.begin(), chunk_order.end(), 0);
            std::sort(chunk_order.begin(), chunk_order.end(),
                      [&](size_t a, size_t b) { return ram_chunks[a].len > ram_chunks[b].len; });
        } else if (in_spill && nc > 0) {
            constexpr uint64_t kSpillBatchBytes = 1u << 20;
            for (size_t lo = 0; lo < nc;) {
                uint64_t base_off = spill_offs[lo];
                size_t hi = lo + 1;
                while (hi < nc && spill_offs[hi + 1] - base_off <= kSpillBatchBytes) ++hi;
                spill_batches.emplace_back(lo, hi);
                lo = hi;
            }
        }
    }
};

// [4.4] Decode training windows and assemble ordered streams
struct TokenStream {
    BigVec<uint32_t> tokens;
    BigVec<uint32_t> lens;

    // Prefix sums assign disjoint output ranges in input order, regardless of worker order.
    void join(std::vector<TokenStream>& batches, int workers) {
        struct Offset { size_t token, doc; };
        std::vector<Offset> start;
        start.reserve(batches.size());
        size_t nt = 0, nd = 0;
        for (const auto& batch : batches) {
            start.push_back({nt, nd});
            nt += batch.tokens.size();
            nd += batch.lens.size();
        }
        tokens.resize(nt);
        lens.resize(nd);
        parallel_for(batches.size(), workers, [&](size_t i, int) {
            auto& batch = batches[i];
            if (!batch.tokens.empty())
                std::copy(batch.tokens.begin(), batch.tokens.end(), tokens.data() + start[i].token);
            if (!batch.lens.empty())
                std::copy(batch.lens.begin(), batch.lens.end(), lens.data() + start[i].doc);
            batch = {};
        });
    }
};

struct ByteSpan {
    const uint8_t* data;
    size_t size;
};

struct alignas(64) TrainingDecoder {
    Segmentation seg;
    Ids ids;

    // Training tries are XOR-padded. Counters consume the backward path directly.
    int32_t window(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n, bool last) {
        ids.clear();
        if (trie.max_len <= 255) {
            if (trie.xor_padded && !trie.node_id.empty()) {
                const bool ok = n > 65536 ? forward_scores_train<true>(trie, text, n, seg)
                                          : forward_scores_train<false>(trie, text, n, seg);
                if (!ok) return -1;
                if (!seg.compact) return traceback_packed(trie, n, last);
                return traceback<PathOrder::Backward>(trie, text, n, seg, ids, nullptr, 0, last);
            }
            if (!forward_scores<false, Viterbi, true>(trie, text, n, trie.max_len, seg, Viterbi{})) return -1;
            if (!seg.compact) return traceback_by_len(trie, n, last);
            return traceback<PathOrder::Backward>(trie, text, n, seg, ids, nullptr, 0, last);
        }
        if (!forward_scores<false>(trie, text, n, trie.max_len, seg, Viterbi{})) return -1;
        return traceback<PathOrder::Backward>(trie, text, n, seg, ids, nullptr, 0, last);
    }

    // Backward traceback over packed (node, len) records using the compact node->id table.
    int32_t traceback_packed(const DoubleArrayTrie& trie, int32_t n, bool last) {
        const BestBack* __restrict best = seg.best_back.data();
        const int32_t* __restrict node_id = trie.node_id.data();
        int32_t end_pos = n;
        if (!last) {
            const int32_t stop = std::max<int32_t>(1, n - trie.max_len);
            while (end_pos > stop) {
                const int32_t step = best[end_pos].len;
                if (end_pos - step <= 0) break;
                end_pos -= step;
            }
        }
        for (int32_t e = end_pos; e > 0;) {
            const BestBack bb = best[e];
            ids.push_back(node_id[bb.node]);
            e -= bb.len;
        }
        return end_pos;
    }

    // Backward traceback over tracked lengths: identical endpoints and IDs to
    // traceback<Backward>, stepping from best_len instead of dependent trie lookups.
    int32_t traceback_by_len(const DoubleArrayTrie& trie, int32_t n, bool last) {
        const uint8_t* __restrict best_len = seg.best_len.data();
        const int32_t* __restrict best_node = seg.best_node.data();
        const TrieVal* __restrict val = trie.val;
        int32_t end_pos = n;
        if (!last) {
            const int32_t stop = std::max<int32_t>(1, n - trie.max_len);
            while (end_pos > stop) {
                const int32_t step = int32_t(best_len[end_pos]);
                if (end_pos - step <= 0) break;
                end_pos -= step;
            }
        }
        for (int32_t e = end_pos; e > 0;) {
            ids.push_back(val[best_node[e]].id);
            e -= int32_t(best_len[e]);
        }
        return end_pos;
    }

    const Ids& split(const DoubleArrayTrie& trie, std::string_view piece) {
        window(trie, reinterpret_cast<const uint8_t*>(piece.data()), int32_t(piece.size()), true);
        return ids;
    }

    template <class Emit>
    size_t decode(const DoubleArrayTrie& trie, ByteSpan text, Emit emit) {
        constexpr size_t kWin = 16u << 20;
        size_t emitted = 0;
        for (size_t pos = 0; pos < text.size;) {
            const int32_t n = int32_t(std::min(kWin, text.size - pos));
            const bool last = pos + size_t(n) == text.size;
            const int32_t used = window(trie, text.data + pos, n, last);
            if (used <= 0) break;
            emit(ids);
            emitted += ids.size();
            pos += size_t(used);
        }
        return emitted;
    }
};

struct CorpusReader {
    CorpusCache& cache;
    PyObject* texts;
    uint64_t isolate_digits;
    int workers;

    template <class Consume>
    bool read_cached(size_t nb, size_t width, bool ordered, Consume consume) const {
        std::atomic<size_t> next{0};
        std::atomic<bool> io_error{false};
        {
            AllowThreads gil;
            run_threads(workers, [&](int tid) {
                std::vector<uint8_t> buffer;
                while (!io_error.load(std::memory_order_relaxed)) {
                    const size_t bi = next.fetch_add(1, std::memory_order_relaxed);
                    if (bi >= nb) break;
                    if (cache.in_ram) {
                        const size_t lo = bi * width;
                        consume(tid, bi, std::min(width, cache.ram_chunks.size() - lo), [&](size_t i) {
                            const size_t pos = ordered ? lo + i : cache.chunk_order[lo + i];
                            const auto& c = cache.ram_chunks[pos];
                            return ByteSpan{cache.slabs[c.slab].data() + c.off, c.len};
                        });
                    } else {
                        const auto [lo, hi] = cache.spill_batches[bi];
                        const auto* offsets = cache.spill_offs.data() + lo;
                        const size_t bytes = size_t(offsets[hi - lo] - offsets[0]);
                        if (buffer.size() < bytes) buffer.resize(bytes);
                        if (!cache.spill.pread_all(buffer.data(), bytes, offsets[0])) {
                            io_error.store(true, std::memory_order_relaxed);
                            break;
                        }
                        consume(tid, bi, hi - lo, [&](size_t i) {
                            return ByteSpan{buffer.data() + (offsets[i] - offsets[0]),
                                            size_t(offsets[i + 1] - offsets[i])};
                        });
                    }
                }
            });
        }
        return !io_error.load() || fail("failed reading temporary spill file", PyExc_OSError);
    }

    // Counts may use longest-first scheduling. A token stream must retain document order.
    template <class Visit>
    bool scan(Visit visit, TokenStream* out = nullptr, Progress* progress = nullptr) const {
        const size_t n = cache.n_chunks();
        const size_t width = out ? std::clamp(n / (size_t(workers) * 8), size_t(64), size_t(4096)) : 32;
        const size_t nb = cache.in_ram ? (n + width - 1) / width : cache.spill_batches.size();
        std::vector<TokenStream> batches(out ? nb : 0);
        std::mutex publish;
        std::vector<TrainingDecoder> decoders(workers);
        auto consume = [&](int tid, size_t bi, size_t count, auto span_at) {
            TokenStream batch;
            if (out) {
                size_t bytes = 0;
                for (size_t i = 0; i < count; ++i) bytes += span_at(i).size;
                batch.tokens.reserve(bytes / 2 + count * 4);
                batch.lens.reserve(count);
            }
            for (size_t i = 0; i < count; ++i) {
                const auto span = span_at(i);
                if (!span.size) continue;
                const size_t before = batch.tokens.size();
                visit(span, tid, decoders[tid], out ? &batch.tokens : nullptr);
                if (out) batch.lens.push_back(uint32_t(batch.tokens.size() - before));
            }
            if (!out) return;
            if (cache.cached()) {
                batches[bi] = std::move(batch);
            } else {
                // Streaming discovers the batch count while other workers are publishing.
                std::lock_guard<std::mutex> lock(publish);
                if (bi >= batches.size()) batches.resize(bi + 1);
                batches[bi] = std::move(batch);
            }
        };

        if (!cache.cached()) {
            auto read = [&](const std::vector<std::string>& batch, int tid, size_t bi) {
                consume(tid, bi, batch.size(), [&](size_t i) {
                    const auto& s = batch[i];
                    return ByteSpan{reinterpret_cast<const uint8_t*>(s.data()), s.size()};
                });
            };
            if (feed_texts_pipeline(texts, isolate_digits, workers, read, progress)) return false;
        } else if (!read_cached(nb, width, out != nullptr, consume)) {
            return false;
        }
        if (out) {
            AllowThreads gil;
            out->join(batches, workers);
        }
        return true;
    }
};

// [4.5] Vocabulary scores and per-worker frequencies
static void build_vocab_trie(const PieceCounts& vocab, DoubleArrayTrie& trie,
                             std::vector<uint32_t>* pmeta = nullptr, bool ensure_unicode = false) {
    const size_t V = vocab.size();
    double total = 0.0;
    for (const auto& kv : vocab) total += double(std::max<uint64_t>(1, kv.second));
    const double lt = std::log(std::max(total, 1.0));
    TrieEntries entries;
    entries.reserve(V);
    if (pmeta) pmeta->resize(V);
    for (size_t id = 0; id < V; ++id) {
        const uint32_t pl = uint32_t(vocab[id].first.size());
        if (pmeta) (*pmeta)[id] = (pl << 3) | (ensure_unicode ? uint32_t(utf8_piece_kind(vocab[id].first)) : 0u);
        double sc = std::log(double(std::max<uint64_t>(1, vocab[id].second))) - lt;
        entries.emplace_back(vocab[id].first, TrieVal{sc, int32_t(id), pl});
    }
    trie.build(std::move(entries));
    trie.build_train_accel();
}

struct TokenCounts {
    std::vector<BigVec<uint64_t>> local;

    TokenCounts(int workers, size_t size) : local(workers) {
        for (auto& counts : local) counts.assign(size, 0);
    }

    template <class Store>
    void reduce(Store store) const {
        parallel_for(local.front().size(), int(local.size()), [&](size_t w, int) {
            uint64_t sum = 0;
            for (const auto& counts : local) sum += counts[w];
            store(w, sum);
        });
    }

    void collect(std::vector<uint64_t>& counts) const {
        counts.resize(local.front().size());
        reduce([&](size_t w, uint64_t n) { counts[w] = n; });
    }
};

// A high-order prune round needs both the ordered stream and its counts. The growth
// probe needs only the stream; a final count refresh needs only the frequencies.
static bool encode_stream(const CorpusReader& corpus, const PieceCounts& vocab, TokenStream* out,
                          std::vector<uint64_t>* counts = nullptr, DoubleArrayTrie* reuse = nullptr) {
    DoubleArrayTrie temporary;
    auto& trie = reuse ? *reuse : temporary;
    {
        AllowThreads gil;
        build_vocab_trie(vocab, trie);
    }
    TokenCounts frequencies(counts ? corpus.workers : 0, vocab.size());
    auto encode = [&](ByteSpan span, int tid, TrainingDecoder& decoder, BigVec<uint32_t>* tokens) {
        auto* freq = counts ? frequencies.local[tid].data() : nullptr;
        decoder.decode(trie, span, [&](const Ids& ids) {
            if (!tokens) {
                for (int32_t w : ids) ++freq[w];
                return;
            }
            const size_t start = tokens->size();
            tokens->resize(start + ids.size());
            auto* dst = tokens->data() + start;
            if (freq) {
                for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
                    *dst++ = uint32_t(*it);
                    ++freq[*it];
                }
            } else {
                std::copy(ids.rbegin(), ids.rend(), dst);
            }
        });
    };
    if (!corpus.scan(encode, out)) return false;
    if (counts) {
        AllowThreads gil;
        frequencies.collect(*counts);
    }
    return true;
}

// [4.6] Packed histograms for adjacent pairs and document counts
constexpr int kNumShards = 256;

// Compact 8-byte-per-slot hash map for keys < 2^40:
// packs (key40 << 24) | cnt24 into one uint64_t (cnt24 == 0xFFFFFF sentinel spills to overflow).
struct alignas(64) PackedPairMap {
    static constexpr uint64_t kCntMask = 0xFFFFFFULL;
    BigVec<uint64_t> table;
    std::unordered_map<uint64_t, uint64_t> overflow;
    size_t mask = 0, count = 0, grow_limit = 0;
    unsigned shift = 56;

    bool empty() const { return table.empty(); }
    static inline size_t shard_of(uint64_t key40) { return mix64(key40) >> 56; }
    inline size_t slot_of(uint64_t key40) const {
        return size_t((key40 * 0x9e3779b97f4a7c15ULL) >> shift);
    }

    void init(size_t cap) {
        size_t c = 256;
        unsigned bits = 8;
        while (c < cap) { c <<= 1; ++bits; }
        table.assign(c, 0);
        overflow.clear();
        mask = c - 1;
        shift = 64 - bits;
        count = 0;
        grow_limit = (c * 7) / 10;
    }

    void clear() {
        std::fill(table.begin(), table.end(), 0);
        overflow.clear();
        count = 0;
    }

    void rehash(size_t new_cap) {
        BigVec<uint64_t> old = std::move(table);
        table.assign(new_cap, 0);
        mask = new_cap - 1;
        --shift;
        grow_limit = (new_cap * 7) / 10;
        for (uint64_t e : old) {
            if (!e) continue;
            size_t idx = slot_of(e >> 24);
            while (table[idx]) idx = (idx + 1) & mask;
            table[idx] = e;
        }
    }

    inline void add(uint64_t key40, uint64_t delta, bool allow_grow) {
        if (allow_grow && count >= grow_limit) rehash(table.size() * 2);
        size_t idx = slot_of(key40);
        while (true) {
            uint64_t e = table[idx];
            if (!e) {
                if (delta < kCntMask) {
                    table[idx] = (key40 << 24) | delta;
                } else {
                    table[idx] = (key40 << 24) | kCntMask;
                    overflow[key40] = delta;
                }
                ++count;
                return;
            }
            if ((e >> 24) == key40) {
                uint64_t c = e & kCntMask;
                if (c < kCntMask && c + delta < kCntMask) {
                    table[idx] = e + delta;
                } else if (c < kCntMask) {
                    table[idx] = (key40 << 24) | kCntMask;
                    overflow[key40] = c + delta;
                } else {
                    overflow[key40] += delta;
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    template <typename F>
    void for_each(F&& fn) const {
        for (uint64_t e : table) {
            if (!e) continue;
            uint64_t key40 = e >> 24;
            uint64_t c = e & kCntMask;
            if (c == kCntMask) c = overflow.at(key40);
            fn(key40, c);
        }
    }
};

struct ShardedPackedPairs {
    struct alignas(64) Shard {
        PackedPairMap map;
        std::mutex lock;
    };
    Shard shards[kNumShards];

    struct FlushScratch {
        std::vector<uint64_t> packed[kNumShards];
        std::vector<std::pair<uint64_t, uint64_t>> big[kNumShards];
    };

    template <bool ShardByHigh20 = false>
    void flush_local(PackedPairMap& local, FlushScratch& scratch, int tid) {
        if (local.count == 0) return;
        for (uint64_t e : local.table) {
            if (!e) continue;
            uint64_t key40 = e >> 24;
            size_t s = ShardByHigh20 ? size_t((key40 >> 20) & (kNumShards - 1))
                                     : PackedPairMap::shard_of(key40);
            if ((e & PackedPairMap::kCntMask) < PackedPairMap::kCntMask)
                scratch.packed[s].push_back(e);
            else
                scratch.big[s].emplace_back(key40, local.overflow.at(key40));
        }
        const int start_s = (tid * 17) & (kNumShards - 1);
        for (int i = 0; i < kNumShards; ++i) {
            const int s = (start_s + i) & (kNumShards - 1);
            auto& pv = scratch.packed[s];
            auto& bv = scratch.big[s];
            if (pv.empty() && bv.empty()) continue;
            {
                std::lock_guard<std::mutex> lock(shards[s].lock);
                auto& sh = shards[s].map;
                if (sh.empty()) sh.init(1024);
                for (uint64_t e : pv) sh.add(e >> 24, e & PackedPairMap::kCntMask, true);
                for (const auto& kv : bv) sh.add(kv.first, kv.second, true);
            }
            pv.clear();
            bv.clear();
        }
        local.clear();
    }
};

// ============================================================================
// [5] Vocabulary growth
// ============================================================================

// [5.1] Count non-overlapping pairs, starting with bytes
// A run of r copies contributes floor(r/2) disjoint pairs. Different symbols reset the run.
struct PairRun {
    bool paired = false;

    bool take(uint32_t u, uint32_t v) {
        const bool overlap = u == v && paired;
        paired = u == v && !overlap;
        return !overlap;
    }
};

struct ByteCounts {
    std::array<uint64_t, kNumBytes> bytes{};
    std::array<uint64_t, kNumBytes * kNumBytes> pairs{};

    void add(std::string_view text) {
        if (text.empty()) return;
        const auto* p = reinterpret_cast<const uint8_t*>(text.data());
        ++bytes[p[0]];
        PairRun run;
        for (size_t i = 1; i < text.size(); ++i) {
            const uint8_t u = p[i - 1], v = p[i];
            ++bytes[v];
            if (run.take(u, v)) ++pairs[u * kNumBytes + v];
        }
    }

    void merge(const ByteCounts& other) {
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] += other.bytes[i];
        for (size_t i = 0; i < pairs.size(); ++i) pairs[i] += other.pairs[i];
    }
};

// [5.2] Rank merges by the change in unigram loss
// One ranking for the initial byte matrix and all later sparse pair tables.
struct MergeRanking {
    struct Pair { double gain; uint64_t count; uint32_t u, v; };
    using Pairs = BigVec<Pair>;
    const PieceCounts& vocab;
    double total;
    std::unordered_set<std::string>& tried;

    // Unigram NLL = phi(T) - sum_w phi(C_w). Only T, u, v and the new piece change.
    static double phi(double x) { return x > 0.0 ? x * std::log(x) : 0.0; }
    static double decrease(double x, double f) { return phi(x) - phi(x - f); }

    void score(Pairs& out, uint32_t u, uint32_t v, uint64_t count) const {
        if (count < 2) return;
        const double cu = double(vocab[u].second), cv = double(vocab[v].second);
        const double limit = u == v ? std::floor(cu / 2) : std::min(cu, cv);
        const double f = std::min(double(count), limit);
        if (f < 1) return;
        double gain = decrease(total, f) + phi(f);
        gain -= decrease(cu, u == v ? 2 * f : f);
        if (u != v) gain -= decrease(cv, f);
        if (gain > 0) out.push_back({gain, count, u, v});
    }

    bool operator()(const Pair& a, const Pair& b) const {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.count != b.count) return a.count > b.count;
        if (a.u != b.u) return vocab[a.u].first < vocab[b.u].first;
        return vocab[a.v].first < vocab[b.v].first;
    }

    void append(Pairs& pairs, size_t need, PieceCounts& dst) const {
        if (!need || pairs.empty()) return;
        const size_t k = std::min(pairs.size(), std::max(need * 3, need + 512));
        auto mid = pairs.begin() + k;
        if (mid != pairs.end()) std::nth_element(pairs.begin(), mid, pairs.end(), *this);
        // Different splits can spell the same piece. Sort the tail only if deduplication requires it.
        auto take = [&](auto begin, auto end) {
            std::sort(begin, end, *this);
            for (auto it = begin; it != end && need; ++it) {
                std::string piece = vocab[it->u].first + vocab[it->v].first;
                if (!tried.insert(piece).second) continue;
                dst.emplace_back(std::move(piece), it->count);
                --need;
            }
        };
        take(pairs.begin(), mid);
        if (need) take(mid, pairs.end());
    }

    void seed(const ByteCounts& counts, bool ensure_unicode, PieceCounts& dst) const {
        std::array<uint8_t, kNumBytes> kind{};
        if (ensure_unicode)
            for (size_t b = 0; b < kNumBytes; ++b) kind[b] = utf8_piece_kind(vocab[b].first);
        Pairs pairs;
        pairs.reserve(8192);
        for (uint32_t u = 0; u < kNumBytes; ++u)
            for (uint32_t v = 0; v < kNumBytes; ++v)
                if (!ensure_unicode || utf8_merge_ok(kind[u], kind[v]))
                    score(pairs, u, v, counts.pairs[u * kNumBytes + v]);
        append(pairs, kNumBytes, dst);
    }

    void score_map(const PackedPairMap& map, Pairs& part) const {
        map.for_each([&](uint64_t key, uint64_t count) {
            score(part, uint32_t(key >> 20), uint32_t(key & 0xFFFFFu), count);
        });
    }

    void cap_shard(Pairs& part, size_t cap) const {
        if (part.size() > cap) {
            std::nth_element(part.begin(), part.begin() + cap, part.end(), *this);
            part.resize(cap);
        }
    }

    PieceCounts finish_parts(std::vector<Pairs>& parts, size_t need) const {
        size_t size = 0;
        for (const auto& part : parts) size += part.size();
        Pairs pairs;
        pairs.reserve(size);
        for (auto& part : parts) {
            pairs.insert(pairs.end(), part.begin(), part.end());
            Pairs().swap(part);
        }
        PieceCounts result;
        append(pairs, need, result);
        return result;
    }

    PieceCounts select(ShardedPackedPairs& table, size_t need, int workers) const {
        // The global top k pairs are contained in the union of the top k of each shard.
        const size_t cap = std::max(need * 3 + 512, size_t(4096));
        std::vector<Pairs> parts(kNumShards);
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            auto& shard = table.shards[s].map;
            if (shard.empty()) return;
            auto& part = parts[s];
            part.reserve(std::min(shard.count, cap));
            score_map(shard, part);
            shard = {};
            cap_shard(part, cap);
        });
        return finish_parts(parts, need);
    }
};

// [5.3] Re-segment, count and propose one round of additions
constexpr double kGrowth = 1.5;
constexpr size_t kMaxPackedVocab = (1u << 20) - 1;

// Per-worker direct dense pair-count slabs (V*V uint32) are used for early rounds with small V,
// where direct indexing avoids hash-map probes and sharded flushes entirely. Scan savings scale
// with corpus size while ranking scans V^2 cells, so cap V^2 modestly on small corpora.
static constexpr size_t kDenseMinCells = size_t(16u) << 20;
static constexpr size_t kDenseMaxCells = size_t(48u) << 20;

struct Growth {
    struct Worker {
        PackedPairMap pairs;
        ShardedPackedPairs::FlushScratch scratch;
    };
    size_t max_len;
    uint64_t digit_limit;
    bool ensure_unicode, verbose;
    uint64_t bytes = 0;
    DoubleArrayTrie trie{};
    std::unordered_set<std::string> tried{};
    std::vector<Worker> local{};
    std::vector<BigVec<uint32_t>> dense{};
    bool use_dense = false;
    size_t dense_V = 0;

    template <bool Dense>
    void count_pairs(ByteSpan span, int tid, TrainingDecoder& decoder, uint64_t* tcnt,
                     const uint32_t* __restrict meta, ShardedPackedPairs& pair_table) {
        auto& loc = local[tid].pairs;
        auto& scratch = local[tid].scratch;
        uint32_t* __restrict cells = nullptr;
        size_t stride = 0;
        if constexpr (Dense) {
            cells = dense[tid].data();
            stride = dense_V;
        }
        const size_t pair_limit =
            digit_limit > 1 && is_ascii_digit(span.data[0]) ? size_t(std::min<uint64_t>(max_len, digit_limit)) : max_len;
        int32_t prev_tail = -1;
        uint32_t prev_meta = 0;
        PairRun run;
        size_t added_since_check = 0;
        auto add_pair = [&](uint32_t u, uint32_t mu, uint32_t v, uint32_t mv) {
            if (!run.take(u, v)) return;
            if (size_t(mu >> 3) + size_t(mv >> 3) > pair_limit) return;
            if (ensure_unicode && !utf8_merge_ok(uint8_t(mu & 7u), uint8_t(mv & 7u))) return;
            if constexpr (Dense) {
                ++cells[size_t(u) * stride + v];
            } else {
                if ((++added_since_check & 127) == 0 && loc.count + 512 > loc.grow_limit)
                    pair_table.flush_local(loc, scratch, tid);
                loc.add((uint64_t(u) << 20) | uint64_t(v), 1, false);
            }
        };
        decoder.decode(trie, span, [&](const Ids& ids) {
            const size_t m = ids.size();
            if (m > 0) {
                uint32_t first = uint32_t(ids[m - 1]);
                uint32_t mfirst = meta[first];
                tcnt[first] += 1;
                if (prev_tail >= 0) add_pair(uint32_t(prev_tail), prev_meta, first, mfirst);
                uint32_t prev = first, mprev = mfirst;
                for (size_t j = m - 1; j > 0; --j) {
                    uint32_t cur = uint32_t(ids[j - 1]);
                    uint32_t mcur = meta[cur];
                    tcnt[cur] += 1;
                    add_pair(prev, mprev, cur, mcur);
                    prev = cur;
                    mprev = mcur;
                }
                prev_tail = int32_t(prev);
                prev_meta = mprev;
            }
        });
        if constexpr (!Dense) {
            if (loc.count + 512 > loc.grow_limit) pair_table.flush_local(loc, scratch, tid);
        }
    }

    bool scan(const CorpusReader& corpus, PieceCounts& vocab, bool expand,
              ShardedPackedPairs& pairs, Progress& prog) {
        constexpr size_t capacity = 1u << 18;
        const size_t V = vocab.size();
        const size_t dense_cap = std::clamp<size_t>(size_t(bytes / 16), kDenseMinCells, kDenseMaxCells);
        use_dense = expand && V > 0 && V <= 65536 && bytes < (uint64_t(1) << 32) && V <= dense_cap / V;
        dense_V = use_dense ? V : 0;
        if (expand) {
            local.resize(corpus.workers);
            if (use_dense) {
                const size_t cells = V * V;
                dense.resize(corpus.workers);
                run_threads(corpus.workers, [&](int tid) {
                    dense[tid].resize(cells);
                    std::fill_n(dense[tid].data(), cells, uint32_t(0));
                });
            } else {
                if (!dense.empty()) { dense.clear(); dense.shrink_to_fit(); }
                for (auto& worker : local) {
                    if (worker.pairs.empty()) worker.pairs.init(capacity);
                    else worker.pairs.clear();
                }
            }
        } else {
            local.clear();
        }
        std::vector<uint32_t> meta;
        {
            AllowThreads gil;
            build_vocab_trie(vocab, trie, expand ? &meta : nullptr, ensure_unicode);
        }
        TokenCounts frequencies(corpus.workers, vocab.size());
        auto visit = [&](ByteSpan span, int tid, TrainingDecoder& decoder, BigVec<uint32_t>*) {
            auto* counts = frequencies.local[tid].data();
            if (expand) {
                if (use_dense) count_pairs<true>(span, tid, decoder, counts, meta.data(), pairs);
                else count_pairs<false>(span, tid, decoder, counts, meta.data(), pairs);
            } else {
                decoder.decode(trie, span, [&](const Ids& ids) {
                    for (int32_t w : ids) ++counts[w];
                });
            }
        };
        if (!corpus.scan(visit, nullptr, &prog)) return false;
        AllowThreads gil;
        if (expand && !use_dense) {
            run_threads(corpus.workers, [&](int tid) {
                auto& worker = local[tid];
                pairs.flush_local(worker.pairs, worker.scratch, tid);
            });
        }
        frequencies.reduce([&](size_t w, uint64_t count) { vocab[w].second = count; });
        return true;
    }

    // Reduce per-worker dense slabs into the same per-shard scored, capped ranking used by select().
    PieceCounts select_dense(size_t need, const MergeRanking& rk) {
        using Bucket = std::vector<std::pair<uint64_t, uint64_t>>;
        const size_t V = dense_V, nw = dense.size();
        const size_t cap = std::max(need * 3 + 512, size_t(4096));
        std::vector<uint64_t> vcnt(V);
        for (size_t i = 0; i < V; ++i) vcnt[i] = rk.vocab[i].second;
        std::vector<std::vector<Bucket>> buckets(nw, std::vector<Bucket>(kNumShards));
        std::vector<std::vector<uint64_t>> rows(nw, std::vector<uint64_t>(V));
        parallel_for(V, int(nw), [&](size_t u, int tid) {
            if (!vcnt[u]) return;
            auto& row = rows[tid];
            const size_t base = u * V;
            const uint32_t* r0 = dense[0].data() + base;
            for (size_t v = 0; v < V; ++v) row[v] = r0[v];
            for (size_t w = 1; w < nw; ++w) {
                const uint32_t* rw = dense[w].data() + base;
                for (size_t v = 0; v < V; ++v) row[v] += rw[v];
            }
            auto& mine = buckets[tid];
            for (size_t v = 0; v < V; ++v) {
                const uint64_t c = row[v];
                if (c < 2 || (u == v ? vcnt[u] < 2 : vcnt[v] == 0)) continue;
                const uint64_t key = (uint64_t(u) << 20) | uint64_t(v);
                mine[PackedPairMap::shard_of(key)].emplace_back(key, c);
            }
        });
        std::vector<MergeRanking::Pairs> parts(kNumShards);
        parallel_for(kNumShards, int(nw), [&](size_t s, int) {
            auto& part = parts[s];
            for (auto& tb : buckets) {
                for (const auto& [key, c] : tb[s])
                    rk.score(part, uint32_t(key >> 20), uint32_t(key & 0xFFFFFu), c);
                Bucket().swap(tb[s]);
            }
            rk.cap_shard(part, cap);
        });
        return rk.finish_parts(parts, need);
    }

    bool step(const CorpusReader& corpus, PieceCounts& vocab, int round, bool expand,
              PieceCounts& additions, double& compression) {
        const size_t size = vocab.size();
        const std::string stage = expand ? "Merge R" + std::to_string(round) : "Final Sync";
        ShardedPackedPairs pairs;
        {
            Progress prog(stage + " (V=" + std::to_string(size) + ")", verbose);
            if (!scan(corpus, vocab, expand, pairs, prog)) return false;
        }
        AllowThreads gil;
        uint64_t tokens = 0;
        double total = 0;
        size_t live = 0;
        for (auto& [piece, count] : vocab) {
            tokens += count;
            if (piece.size() == 1 && !count) count = 1;
            total += double(count);
            if (count) ++live;
        }
        compression = tokens ? double(bytes) / double(tokens) : 1.0;
        // Rank against the original IDs. Compact only after the last pair lookup.
        if (expand) {
            const size_t cap = std::min(kMaxPackedVocab, size_t(size * kGrowth));
            MergeRanking rk{vocab, total, tried};
            const size_t need = cap - live;
            additions = use_dense ? select_dense(need, rk) : rk.select(pairs, need, corpus.workers);
        }
        auto unused = [](const auto& entry) { return !entry.second; };
        vocab.erase(std::remove_if(vocab.begin(), vocab.end(), unused), vocab.end());
        return true;
    }
};

// [5.4] Return incomplete prefixes to the byte vocabulary
// Only the growth trajectory retains partial UTF-8 characters. The first 256
// entries are always the raw bytes in ID order, so refunds need no lookup table.
static void strip_incomplete_utf8(PieceCounts& vocab) {
    size_t next = kNumBytes;
    for (size_t i = kNumBytes; i < vocab.size(); ++i) {
        const auto& [piece, count] = vocab[i];
        if (utf8_piece_kind(piece) != 0) {
            for (uint8_t b : piece) vocab[b].second += count;
        } else {
            if (next != i) vocab[next] = std::move(vocab[i]);
            ++next;
        }
    }
    vocab.resize(next);
}

// ============================================================================
// [6] Constrained pruning
// ============================================================================

// [6.1] Rank deletions at a fixed token price
static inline int64_t q1e6(double x) {
    return std::llround(std::clamp(x * 1e6, -4e18, 4e18));
}

constexpr double kLooEps = 1e-4;

// Both scorers index costs by vocabulary ID. Positive loss favors keeping the piece;
// an infinite loss protects bytes and entries without an alternative segmentation.
struct DeletionCost {
    double loss = std::numeric_limits<double>::infinity();
    double extra_tokens = 0;

    int64_t key(double price) const {
        return q1e6(std::isinf(price) ? extra_tokens : loss + price * extra_tokens);
    }
};
using DeletionCosts = std::vector<DeletionCost>;

// A tier limits the final vocabulary and token count. Each round gets a share
// of the remaining gap: round up the deletion quota, keep token slack fractional.
struct PruneTarget {
    size_t pieces;
    double tokens = std::numeric_limits<double>::infinity();

    struct Budget { size_t need; double extra; };
    Budget share(size_t live, double used, size_t rounds) const {
        const size_t excess = live > pieces ? live - pieces : 0;
        return {(excess + rounds - 1) / rounds, std::max(0.0, tokens - used) / rounds};
    }
};

// At a fixed token price, take every beneficial deletion. If the vocabulary cap
// requires more, take the cheapest D. For D = 0 only negative initial costs matter.
struct PruneRanking {
    const PieceCounts& vocab;
    const DeletionCosts& costs;
    WordIds eligible;
    size_t required;

    PruneRanking(const PieceCounts& vocab, const DeletionCosts& costs, size_t need)
        : vocab(vocab), costs(costs) {
        for (size_t w = 0; w < costs.size(); ++w)
            if (std::isfinite(costs[w].loss) && (need || costs[w].key(0) < 0)) eligible.push_back(uint32_t(w));
        required = std::min(need, eligible.size());
    }

    WordIds select(double price) const {
        WordIds selected;
        if (std::isfinite(price)) {
            if (!required && !price) return eligible;
            for (uint32_t w : eligible)
                if (costs[w].key(price) < 0) selected.push_back(w);
        }
        if (selected.size() >= required) return selected;
        selected = eligible;
        auto cheaper = [&](uint32_t a, uint32_t b) {
            const auto ka = costs[a].key(price), kb = costs[b].key(price);
            if (ka != kb) return ka < kb;
            const auto& x = vocab[a].first;
            const auto& y = vocab[b].first;
            return x.size() != y.size() ? x.size() < y.size() : x < y;
        };
        std::nth_element(selected.begin(), selected.begin() + required, selected.end(), cheaper);
        selected.resize(required);
        return selected;
    }
};

// [6.2] Check joint token growth and search for a feasible price
// Mask the entire set before splitting any member: if abc -> ab|c and ab is also
// deleted, the replacement for abc must use only surviving pieces.
static double eval_nested_inc(DoubleArrayTrie& trie, const std::vector<int32_t>& word_node,
                              const PieceCounts& vocab, const WordIds& selected, int workers) {
    if (selected.empty()) return 0.0;
    std::vector<double> saved(selected.size());
    for (size_t j = 0; j < selected.size(); ++j)
        saved[j] = std::exchange(trie.fwd_score[word_node[selected[j]]], NEG_INF);

    const int threads = selected.size() < 256 ? 1 : std::min(workers, int(selected.size() / 128 + 1));
    std::vector<uint64_t> extra(threads);
    parallel_for(selected.size(), threads, [&](size_t j, int tid) {
        thread_local TrainingDecoder decoder;
        const auto& [piece, count] = vocab[selected[j]];
        const auto& ids = decoder.split(trie, piece);
        if (ids.size() > 1) extra[tid] += (ids.size() - 1) * count;
    });
    for (size_t j = 0; j < selected.size(); ++j)
        trie.fwd_score[word_node[selected[j]]] = saved[j];
    return double(std::accumulate(extra.begin(), extra.end(), uint64_t(0)));
}

// The linear token penalty orders candidates. Budget checks use the joint split
// estimate, so retain a tested set instead of reconstructing it from the final price.
static WordIds solve_prune(DoubleArrayTrie& trie, const std::vector<int32_t>& word_node,
                           const PieceCounts& vocab, const DeletionCosts& costs,
                           size_t need, double budget, int workers) {
    PruneRanking ranking(vocab, costs, need);
    auto increase = [&](const WordIds& words) {
        return eval_nested_inc(trie, word_node, vocab, words, workers);
    };
    auto unconstrained = ranking.select(0.0);
    if (!std::isfinite(budget) || increase(unconstrained) <= budget) return unconstrained;
    if (!ranking.required && budget <= 0.0) return {};

    // If the constraints conflict, prioritize vocabulary size.
    auto best = ranking.select(std::numeric_limits<double>::infinity());
    if (ranking.required && increase(best) >= budget) return best;

    auto fits = [&](double price) {
        auto selected = ranking.select(price);
        if (increase(selected) > budget) return false;
        best = std::move(selected);
        return true;
    };
    double lo = 0.0, hi = 1.0;
    while (hi < 1e12 && !fits(hi)) {
        lo = hi;
        hi *= 2.0;
    }
    for (int it = 0; it < 16; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (fits(mid)) hi = mid;
        else lo = mid;
    }
    return best;
}

// [6.3] Refresh scores on the surviving trie
// Pruning only removes entries: every surviving piece already has a path in the trie.
static int32_t piece_node(const DoubleArrayTrie& trie, std::string_view piece) {
    int32_t node = 0;
    for (uint8_t b : piece) node = trie.step<false>(node, b);
    return node;
}

static double refresh_scores(DoubleArrayTrie& trie, const PieceCounts& vocab,
                             const std::vector<int32_t>& nodes) {
    double total = 0;
    for (const auto& kv : vocab) total += double(kv.second);
    const double log_total = std::log(std::max(total, 1.0));
    for (size_t w = 0; w < vocab.size(); ++w) {
        const auto count = vocab[w].second;
        trie.fwd_score[nodes[w]] = count ? std::log(double(count)) - log_total : NEG_INF;
    }
    for (auto& first : trie.root)
        if (first.id >= 0) first.score = trie.fwd_score[first.node];
    return total;
}

// [6.4] Loss of one split: source term, new normalization, and incoming counts
struct UnigramLoss {
    const PieceCounts& vocab;
    double total, eps, normalizer, log_normalizer;

    UnigramLoss(const PieceCounts& vocab, double total, double eps)
        : vocab(vocab), total(total), eps(eps), normalizer(total + eps * double(vocab.size())),
          log_normalizer(std::log(normalizer)) {}

    DeletionCost evaluate(size_t w, const WordIds& split, double correction) const {
        // A repeated part receives all its copies together. Keep first-occurrence order
        // so that the floating-point sum is independent of the hash table or worker.
        thread_local std::vector<std::pair<uint32_t, size_t>> multiplicity;
        multiplicity.clear();
        for (uint32_t id : split) {
            auto it = std::find_if(multiplicity.begin(), multiplicity.end(),
                                   [id](const auto& entry) { return entry.first == id; });
            if (it == multiplicity.end()) multiplicity.emplace_back(id, 1);
            else ++it->second;
        }
        const double f = double(vocab[w].second);
        const double extra = (double(split.size()) - 1.0) * f;
        double loss = (f * std::log(f) + correction) - f * log_normalizer;
        loss += (total + extra) * std::log1p(extra / normalizer);
        for (const auto& [id, m] : multiplicity) {
            const double count = double(vocab[id].second) + eps;
            const double incoming = double(m) * f;
            loss -= count * std::log1p(incoming / count) + incoming * std::log((count + incoming) / normalizer);
        }
        return {loss, extra};
    }
};

// [6.5] Keep vocabulary IDs, trie terminals and frozen LOO corrections aligned
struct UnigramPruner {
    PieceCounts keep;
    std::vector<double> correction;
    DoubleArrayTrie trie;
    std::vector<int32_t> id_node;
    int workers;
    Progress* progress;

    UnigramPruner(PieceCounts pieces, int threads, Progress* progress, const std::vector<double>* phi)
        : keep(std::move(pieces)), workers(std::clamp(threads, 1, 64)), progress(progress) {
        const bool loo = phi && phi->size() == keep.size();
        bool present[kNumBytes] = {};
        if (loo) correction.resize(keep.size());
        for (size_t i = 0; i < keep.size(); ++i) {
            const auto& [piece, count] = keep[i];
            if (piece.size() == 1) present[uint8_t(piece[0])] = true;
            else if (loo && count) {
                const double f = double(count);
                correction[i] = std::min(0.0, (*phi)[i] - f * std::log(f));
            }
        }
        for (size_t b = 0; b < kNumBytes; ++b)
            if (!present[b]) keep.emplace_back(std::string(1, char(b)), 1);
        if (loo) correction.resize(keep.size());
    }

    template <class Retain>
    void compact(Retain retain, PieceCounts* removed = nullptr) {
        size_t next = 0;
        for (size_t i = 0; i < keep.size(); ++i) {
            if (!retain(i)) {
                if (removed) removed->push_back(std::move(keep[i]));
                continue;
            }
            if (next != i) {
                keep[next] = std::move(keep[i]);
                if (!correction.empty()) correction[next] = correction[i];
            }
            ++next;
        }
        keep.resize(next);
        if (!correction.empty()) correction.resize(next);
    }

    void reindex() {
        if (trie.empty()) {
            TrieEntries entries;
            entries.reserve(keep.size());
            for (size_t id = 0; id < keep.size(); ++id)
                entries.emplace_back(keep[id].first, TrieVal{0.0, int32_t(id), uint32_t(keep[id].first.size())});
            trie.build(std::move(entries));
        } else {
            for (int32_t node : id_node) {
                trie.val_vec[node].id = -1;
                trie.fwd_score[node] = NEG_INF;
            }
            for (auto& r : trie.root) r.has_long = 0;
        }
        id_node.resize(keep.size());
        trie.max_len = 1;
        for (size_t id = 0; id < keep.size(); ++id) {
            const auto& piece = keep[id].first;
            const int32_t node = piece_node(trie, piece);
            id_node[id] = node;
            trie.val_vec[node].id = int32_t(id);
            trie.max_len = std::max(trie.max_len, int32_t(piece.size()));
            if (piece.size() > 1) trie.root[uint8_t(piece[0])].has_long = 1;
        }
        for (auto& r : trie.root) r.id = r.node >= 0 ? trie.val_vec[r.node].id : -1;
        refresh_scores(trie, keep, id_node);
    }

    // [6.6] Reassign counts under the surviving vocabulary until every piece is used
    std::vector<uint64_t> recount(const PieceCounts& pieces, bool self) const {
        const bool dense = !self && pieces.size() >= keep.size() * size_t(workers);
        TokenCounts partial(dense ? workers : 0, keep.size());
        std::vector<PackedPairMap> sparse(dense ? 0 : workers);
        std::vector<uint64_t> counts(keep.size());
        parallel_for(pieces.size(), workers, [&](size_t i, int tid) {
            thread_local TrainingDecoder decoder;
            const auto& [piece, weight] = pieces[i];
            const auto& ids = decoder.split(trie, piece);
            if (dense) {
                for (int32_t id : ids) partial.local[tid][id] += weight;
            } else if (self && ids.size() == 1 && ids.front() == int32_t(i)) {
                // Only this worker writes counts[i] before the sparse reduction.
                counts[i] = weight;
            } else {
                auto& local = sparse[tid];
                if (local.empty()) local.init(4096);
                for (int32_t id : ids) local.add(uint64_t(id) + 1, weight, true);
            }
        });
        if (dense) partial.collect(counts);
        for (const auto& local : sparse)
            local.for_each([&](uint64_t key, uint64_t count) { counts[key - 1] += count; });
        return counts;
    }

    void redistribute(const PieceCounts& removed) {
        auto counts = recount(removed, false);
        for (size_t i = 0; i < keep.size(); ++i) keep[i].second += counts[i];
    }

    void drop_dead(const PieceCounts& removed = {}) {
        reindex();
        if (!removed.empty()) {
            redistribute(removed);
            refresh_scores(trie, keep, id_node);
        }
        for (;;) {
            const auto counts = recount(keep, true);
            compact([&](size_t i) {
                keep[i].second = counts[i];
                return counts[i] != 0;
            });
            if (keep.size() == counts.size()) return;
            reindex();
        }
    }

    // [6.7] Coarse frequency filtering and loss-based refinement
    static bool rank_less(const PieceCounts::value_type& a, const PieceCounts::value_type& b) {
        if (a.second != b.second) return a.second > b.second;
        if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
        return a.first < b.first;
    }

    void prepare(size_t max_len, size_t coarse_limit) {
        PieceCounts removed;
        compact([&](size_t i) {
            const auto& [piece, count] = keep[i];
            return piece.size() == 1 || (piece.size() <= max_len && count >= 2);
        }, &removed);
        if (!removed.empty()) {
            reindex();
            redistribute(removed);
        }
        // Only external frequency tables need this preliminary reduction. Training
        // snapshots enter refinement directly, preserving the order of their corrections.
        auto bytes_first = [](const auto& a, const auto& b) {
            const bool byte_a = a.first.size() == 1, byte_b = b.first.size() == 1;
            return byte_a != byte_b ? byte_a : rank_less(a, b);
        };
        while (keep.size() > coarse_limit) {
            const size_t step = std::max(coarse_limit, keep.size() / 2);
            std::nth_element(keep.begin(), keep.begin() + step, keep.end(), bytes_first);
            removed.clear();
            removed.reserve(keep.size() - step);
            for (size_t i = step; i < keep.size(); ++i) removed.push_back(std::move(keep[i]));
            keep.resize(step);
            reindex();
            redistribute(removed);
            if (progress) progress->step(keep.size());
        }
        removed.clear();
        drop_dead();
    }

    DeletionCosts deletion_costs(double total) const {
        const UnigramLoss loss(keep, total, correction.empty() ? 0.0 : kLooEps);
        DeletionCosts costs(keep.size());
        parallel_for(keep.size(), workers, [&](size_t w, int) {
            if (keep[w].first.size() <= 1) return;
            thread_local WordIds split;
            alt_viterbi_split(trie, keep[w].first, split);
            costs[w] = loss.evaluate(w, split, correction.empty() ? 0.0 : correction[w]);
        });
        return costs;
    }

    // Without corpus statistics, the external count-table API removes exactly the
    // requested number, using unrounded costs and frequency to resolve ties.
    WordIds select_exact(size_t need, const DeletionCosts& costs) const {
        WordIds ids(keep.size());
        std::iota(ids.begin(), ids.end(), 0);
        auto retain_first = [&](uint32_t a, uint32_t b) {
            if (costs[a].loss != costs[b].loss) return costs[a].loss > costs[b].loss;
            return rank_less(keep[a], keep[b]);
        };
        auto cut = ids.end() - need;
        std::nth_element(ids.begin(), cut, ids.end(), retain_first);
        return WordIds(cut, ids.end());
    }

    bool refine(PruneTarget target, size_t rounds = 1) {
        const double total = refresh_scores(trie, keep, id_node);
        const auto [need, budget] = target.share(keep.size(), total, rounds);
        const auto selected = correction.empty() && !std::isfinite(budget)
            ? select_exact(need, deletion_costs(total))
            : solve_prune(trie, id_node, keep, deletion_costs(total), need, budget, workers);
        if (selected.empty()) return false;
        std::vector<uint8_t> discard(keep.size());
        for (uint32_t w : selected) discard[w] = 1;
        PieceCounts removed;
        removed.reserve(selected.size());
        compact([&](size_t i) { return !discard[i]; }, &removed);
        drop_dead(removed);
        if (progress) progress->step(keep.size());
        return true;
    }

    // [6.8] Meet the cap first, then allow beneficial deletions under LOO.
    void prune_to(PruneTarget target) {
        while (keep.size() > target.pieces) {
            const size_t step = std::max(target.pieces, keep.size() / 2);
            if (!refine({step, target.tokens})) break;
        }
        if (correction.empty()) return;
        for (size_t left = 2; left > 0; --left)
            if (!refine({SIZE_MAX, target.tokens}, left)) break;
    }
};

static size_t piece_budget(int64_t size) {
    return size <= int64_t(kNumMetaTokens + kNumBytes) ? kNumBytes : size_t(size) - kNumMetaTokens;
}

// External count tables share a single shrinking vocabulary across the requested sizes.
static std::vector<PieceCounts> prune_counts(PieceCounts pieces, const std::vector<int64_t>& sizes,
                                             size_t max_len, int workers) {
    if (sizes.empty()) return {};
    UnigramPruner pruner(std::move(pieces), workers, nullptr, nullptr);
    const size_t largest = piece_budget(*std::max_element(sizes.begin(), sizes.end()));
    pruner.prepare(max_len, largest > SIZE_MAX / 4 ? SIZE_MAX : 4 * largest);
    std::vector<PieceCounts> results;
    results.reserve(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        pruner.prune_to({piece_budget(sizes[i])});
        results.push_back(i + 1 == sizes.size() ? std::move(pruner.keep) : pruner.keep);
    }
    return results;
}

// ============================================================================
// [7] Leave-one-out scoring
// ============================================================================

// [7.1] Collect within-document counts and evaluate the unigram loss
// H(w, c) counts documents in which w occurs exactly c times. All windows of a
// segment must be combined before recording c. Only the growth probe needs lengths.
struct UnigramLoo {
    struct Worker {
        BigVec<uint32_t> singles;
        PackedPairMap repeated;
        ShardedPackedPairs::FlushScratch scratch;
        std::vector<std::pair<uint32_t, uint64_t>> large;
        std::unordered_map<size_t, uint64_t> lengths;
    };
    std::vector<Worker> local;
    ShardedPackedPairs histogram;

    UnigramLoo(int workers, size_t vocab_size) : local(workers) {
        for (auto& row : local) {
            row.singles.assign(vocab_size, 0);
            row.repeated.init(1u << 16);
        }
    }

    void record(int tid, uint32_t w, uint64_t c) {
        auto& row = local[tid];
        if (c == 1) {
            ++row.singles[w];
        } else if (c < (1u << 20)) {
            auto& pairs = row.repeated;
            if (pairs.count + 512 > pairs.grow_limit) histogram.flush_local<true>(pairs, row.scratch, tid);
            pairs.add((uint64_t(w) << 20) | c, 1, false);
        } else {
            row.large.emplace_back(w, c);
        }
    }

    // Phi(w) = sum_c H(w, c) c log(C_w - c + eps). Round each repeated contribution
    // before summing so that thread assignment and hash iteration cannot affect the result.
    void finish(const std::vector<uint64_t>& counts, std::vector<double>& phi) {
        const int workers = int(local.size());
        run_threads(workers, [&](int tid) {
            auto& row = local[tid];
            histogram.flush_local<true>(row.repeated, row.scratch, tid);
            row.repeated = {};
            row.scratch = {};
        });
        std::vector<int64_t> repeated(counts.size(), 0);
        auto contribution = [&](uint32_t w, uint64_t c) {
            return q1e6(double(c) * std::log(double(counts[w] - c) + kLooEps));
        };
        // Sharding by word ID gives each worker exclusive access to its output cells.
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            auto& shard = histogram.shards[s].map;
            shard.for_each([&](uint64_t key, uint64_t docs) {
                repeated[key >> 20] += int64_t(docs) * contribution(uint32_t(key >> 20), key & 0xFFFFFu);
            });
            shard = {};
        });
        for (const auto& row : local)
            for (auto [w, c] : row.large) repeated[w] += contribution(w, c);
        phi.resize(counts.size());
        parallel_for(counts.size(), workers, [&](size_t w, int) {
            uint64_t singles = 0;
            for (const auto& row : local) singles += row.singles[w];
            phi[w] = double(repeated[w]) * 1e-6;
            if (singles) phi[w] += double(singles) * std::log(double(counts[w] - 1) + kLooEps);
        });
    }

    // The denominator excludes the same document as the numerator. Sum by length
    // in a fixed order, in nats, before comparing consecutive growth rounds.
    double loss(const std::vector<uint64_t>& counts, const std::vector<double>& phi) const {
        std::map<size_t, uint64_t> lengths;
        for (const auto& row : local)
            for (auto [len, docs] : row.lengths) lengths[len] += docs;
        const uint64_t total = std::accumulate(counts.begin(), counts.end(), uint64_t(0));
        double nll = -std::accumulate(phi.begin(), phi.end(), 0.0);
        for (auto [len, docs] : lengths)
            nll += double(docs * len) * std::log(double(total - len) + kLooEps * double(counts.size()));
        return nll;
    }
};

static bool unigram_loo(const CorpusReader& corpus, const PieceCounts& vocab,
                        std::vector<uint64_t>& counts, std::vector<double>& phi, double* nll = nullptr) {
    UnigramLoo loo(corpus.workers, vocab.size());
    {
        DoubleArrayTrie trie;
        {
            AllowThreads gil;
            build_vocab_trie(vocab, trie);
        }
        TokenCounts frequencies(corpus.workers, vocab.size());
        std::vector<Ids> documents(corpus.workers);
        // Generation-stamped per-document counts; LOO aggregation is integer-exact, so visit order is irrelevant.
        struct DocCounts {
            std::vector<uint64_t> seen, cnt;
            uint64_t gen = 0;
            std::vector<uint32_t> touched;
        };
        std::vector<DocCounts> docs(corpus.workers);
        for (auto& d : docs) {
            d.seen.assign(vocab.size(), 0);
            d.cnt.assign(vocab.size(), 0);
        }
        auto observe = [&](ByteSpan span, int tid, TrainingDecoder& decoder, BigVec<uint32_t>*) {
            auto& doc = documents[tid];
            doc.clear();
            decoder.decode(trie, span, [&](const Ids& ids) {
                doc.insert(doc.end(), ids.begin(), ids.end());
            });
            if (nll && !doc.empty()) ++loo.local[tid].lengths[doc.size()];
            auto& d = docs[tid];
            const uint64_t gen = ++d.gen;
            d.touched.clear();
            for (int32_t id : doc) {
                const uint32_t w = uint32_t(id);
                if (d.seen[w] != gen) {
                    d.seen[w] = gen;
                    d.cnt[w] = 1;
                    d.touched.push_back(w);
                } else {
                    ++d.cnt[w];
                }
            }
            auto& freq = frequencies.local[tid];
            for (uint32_t w : d.touched) {
                freq[w] += d.cnt[w];
                loo.record(tid, w, d.cnt[w]);
            }
        };
        if (!corpus.scan(observe)) return false;
        AllowThreads gil;
        frequencies.collect(counts);
    }
    AllowThreads gil;
    loo.finish(counts, phi);
    if (nll) *nll = loo.loss(counts, phi);
    return true;
}

// [7.2] Translate alternative splits and Any-Gram gains into deletion costs
struct SplitBatch {
    WordIds words, pieces, offsets{0};

    SplitBatch(const DoubleArrayTrie& trie, const PieceCounts& vocab, int workers) {
        std::vector<WordIds> splits(vocab.size());
        parallel_for(vocab.size(), workers, [&](size_t w, int) {
            const auto& [piece, count] = vocab[w];
            if (piece.size() > 1 && count) alt_viterbi_split(trie, piece, splits[w]);
        });
        words.reserve(vocab.size());
        pieces.reserve(vocab.size() * 3);
        offsets.reserve(vocab.size() + 1);
        for (size_t w = 0; w < splits.size(); ++w) {
            const auto& split = splits[w];
            if (split.size() < 2) continue;
            words.push_back(uint32_t(w));
            pieces.insert(pieces.end(), split.begin(), split.end());
            offsets.push_back(uint32_t(pieces.size()));
        }
    }
};

struct AnyGramConfig {
    using ProbeFn = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, double*);
    using SplitFn = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, int,
                                    const uint32_t*, const uint32_t*, const uint32_t*, size_t, double*);
    ProbeFn probe = nullptr;
    SplitFn splits = nullptr;
    int order = 0;  // 0 = inf, >= 2 = finite n-gram order
    int cache = 0;

    bool enabled() const { return probe && splits; }

    const char* deletions(const TokenStream& data, const SplitBatch& batch, int workers,
                          const std::vector<uint64_t>& counts, DeletionCosts& costs) const {
        const size_t n = batch.words.size();
        if (!n) return nullptr;
        std::vector<double> delta(n);
        if (auto err = splits(data.tokens.data(), data.lens.data(), data.lens.size(), uint32_t(costs.size()),
                              workers, order, cache, batch.words.data(), batch.pieces.data(), batch.offsets.data(),
                              n, delta.data())) return err;
        for (size_t i = 0; i < n; ++i) {
            const auto k = batch.offsets[i + 1] - batch.offsets[i];
            if (!std::isfinite(delta[i])) return "nonfinite split cost";
            const auto w = batch.words[i];
            costs[w] = {delta[i], double(k - 1) * double(counts[w])};
        }
        return nullptr;
    }
};

// [7.3] Probe growth and prune with a fixed vocabulary snapshot
static void apply_counts(PieceCounts& vocab, const std::vector<uint64_t>& counts) {
    for (size_t w = 0; w < vocab.size(); ++w) {
        const bool byte = vocab[w].first.size() == 1;
        vocab[w].second = byte ? std::max<uint64_t>(1, counts[w]) : counts[w];
    }
}

struct Pruner {
    const CorpusReader& corpus;
    const AnyGramConfig& ag;
    uint64_t corpus_bytes;
    size_t max_len;

    bool probe(const PieceCounts& vocab, double& loss) const {
        if (!ag.enabled()) {
            std::vector<uint64_t> counts;
            std::vector<double> phi;
            return unigram_loo(corpus, vocab, counts, phi, &loss);
        }
        loss = std::numeric_limits<double>::infinity();
        TokenStream stream;
        if (!encode_stream(corpus, vocab, &stream)) return false;
        if (stream.lens.empty()) return true;
        const char* err;
        {
            AllowThreads gil;
            err = ag.probe(stream.tokens.data(), stream.lens.data(), stream.lens.size(),
                           uint32_t(vocab.size()), corpus.workers, ag.order, &loss);
        }
        if (err || !std::isfinite(loss) || loss < 0.0) {
            PyErr_Format(PyExc_RuntimeError, "any-gram growth: %s", err ? err : "invalid LOO cost");
            return false;
        }
        return true;
    }

    void unigram_prune(PieceCounts& vocab, PruneTarget target, Progress* prog = nullptr,
                       const std::vector<double>* phi = nullptr) const {
        AllowThreads gil;
        UnigramPruner pruner(std::move(vocab), corpus.workers, prog, phi);
        pruner.prepare(max_len, SIZE_MAX);
        pruner.prune_to(target);
        vocab = std::move(pruner.keep);
    }

    // Re-encode between rounds: a split may change boundaries beyond the deleted piece.
    bool anygram_prune(PieceCounts& vocab, PruneTarget target) const {
        std::vector<uint64_t> counts;
        auto remove_unused = [&] {
            auto unused = [](const auto& piece) { return piece.second == 0; };
            vocab.erase(std::remove_if(vocab.begin(), vocab.end(), unused), vocab.end());
        };
        for (size_t remaining = 2; remaining > 0; --remaining) {
            TokenStream stream;
            DoubleArrayTrie trie;
            if (!encode_stream(corpus, vocab, &stream, &counts, &trie)) return false;
            if (stream.lens.empty()) return true;
            apply_counts(vocab, counts);
            const double tokens = double(stream.tokens.size());
            if (remaining == 1 && tokens >= target.tokens && vocab.size() <= target.pieces) break;

            std::vector<int32_t> nodes(vocab.size());
            DeletionCosts costs(vocab.size());
            const char* err;
            {
                AllowThreads gil;
                for (size_t w = 0; w < vocab.size(); ++w) nodes[w] = piece_node(trie, vocab[w].first);
                refresh_scores(trie, vocab, nodes);
                SplitBatch batch(trie, vocab, corpus.workers);
                err = ag.deletions(stream, batch, corpus.workers, counts, costs);
                stream = {};
            }
            if (err) {
                PyErr_Format(PyExc_RuntimeError, "any-gram pruning: %s", err);
                return false;
            }

            // Unused pieces cost no tokens to remove and already count toward the cap.
            const size_t live = std::count_if(vocab.begin(), vocab.end(), [](const auto& p) { return p.second > 0; });
            const auto [need, budget] = target.share(live, tokens, remaining);
            const auto selected = solve_prune(trie, nodes, vocab, costs, need, budget, corpus.workers);
            if (live == vocab.size() && selected.empty()) break;
            for (uint32_t w : selected) vocab[w].second = 0;
            remove_unused();
            counts.clear();
        }
        if (counts.empty()) {
            if (!encode_stream(corpus, vocab, nullptr, &counts)) return false;
            apply_counts(vocab, counts);
        }
        remove_unused();
        unigram_prune(vocab, {target.pieces});
        return true;
    }
};

// ============================================================================
// [8] Training schedule
// ============================================================================

// [8.1] One stopping rule per requested vocabulary
struct TrainingTier {
    size_t index, target;
    double compression;
    size_t threshold;
    bool probing;
    double previous_loss = std::numeric_limits<double>::infinity();

    TrainingTier(size_t index, int64_t size, double compression)
        : index(index), target(0), compression(compression), probing(size <= 0 && compression > 0) {
        if (size > 0) target = piece_budget(size);
        threshold = target > kNumBytes ? size_t(std::ceil(target * kGrowth)) : kNumBytes;
        if (probing) threshold = kMaxPackedVocab;
    }

    PruneTarget limits(uint64_t bytes) const {
        PruneTarget limits{target ? target : SIZE_MAX};
        if (compression > 1 && bytes) limits.tokens = double(bytes) / compression;
        return limits;
    }

    void observe(size_t size, double loss) {
        if (loss > previous_loss) {
            probing = false;
            threshold = std::min(kMaxPackedVocab, size_t(std::ceil(size * kGrowth * kGrowth)));
        }
        previous_loss = loss;
    }

    std::string label() const {
        std::string name = "Prune (";
        if (target) name += "K=" + std::to_string(target + kNumMetaTokens);
        if (compression > 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f", compression);
            if (target) name += ", ";
            name += "C>=";
            name += buf;
        }
        return name + ")";
    }
};

// [8.2] Seed the vocabulary and collect tiers due for export
struct TrainingPlan {
    bool ensure_unicode, verbose;
    std::vector<TrainingTier> pending;
    std::vector<PieceCounts> results;

    TrainingPlan(const std::vector<int64_t>& sizes, const std::vector<double>& compression,
                 bool ensure_unicode, bool verbose)
        : ensure_unicode(ensure_unicode), verbose(verbose), results(sizes.size()) {
        for (size_t i = 0; i < sizes.size(); ++i) pending.emplace_back(i, sizes[i], compression[i]);
    }

    size_t goal() const {
        size_t largest = 0;
        for (const auto& tier : pending) largest = std::max(largest, tier.threshold);
        return largest;
    }

    std::vector<TrainingTier> take_due(size_t size, bool saturated) {
        auto first = std::stable_partition(pending.begin(), pending.end(), [&](const auto& tier) {
            return !saturated && size < tier.threshold;
        });
        std::vector<TrainingTier> due(first, pending.end());
        pending.erase(first, pending.end());
        return due;
    }

    bool seed(const CorpusReader& corpus, Growth& growth, PieceCounts& vocab) {
        std::vector<ByteCounts> initial(corpus.workers);
        {
            Progress prog("Round 0 (256 bytes)", verbose);
            auto count = [&](const std::vector<std::string>& batch, int tid, size_t) {
                for (const auto& text : batch) initial[tid].add(text);
            };
            auto remember = [&](const std::vector<std::string>& batch) { corpus.cache.append_batch(batch); };
            if (feed_texts_pipeline(corpus.texts, corpus.isolate_digits, corpus.workers, count, &prog, remember))
                return false;
        }
        for (int t = 1; t < corpus.workers; ++t) initial[0].merge(initial[t]);
        vocab.reserve(2 * kNumBytes);
        double total = 0;
        for (size_t b = 0; b < kNumBytes; ++b) {
            const uint64_t count = initial[0].bytes[b];
            growth.bytes += count;
            vocab.emplace_back(std::string(1, char(b)), std::max<uint64_t>(1, count));
            total += double(vocab.back().second);
        }
        for (const auto& tier : take_due(kNumBytes, growth.max_len < 2 || !growth.bytes)) results[tier.index] = vocab;
        if (pending.empty()) return true;
        growth.tried.reserve(goal() * 2);
        MergeRanking{vocab, total, growth.tried}.seed(initial[0], ensure_unicode, vocab);
        return true;
    }

    // [8.3] Share the probe and export independent snapshots
    bool probe(const Pruner& pruner, const PieceCounts& vocab, size_t size, double compression) {
        bool measured = false;
        double loss = 0;
        for (auto& tier : pending) {
            if (!tier.probing || compression < tier.compression) continue;
            if (!measured) {
                PieceCounts snapshot = vocab;
                if (ensure_unicode) strip_incomplete_utf8(snapshot);
                if (!pruner.probe(snapshot, loss)) return false;
                measured = true;
            }
            tier.observe(size, loss);
        }
        return true;
    }

    bool export_from(const Pruner& pruner, PieceCounts snapshot, const std::vector<TrainingTier>& due) {
        if (ensure_unicode) strip_incomplete_utf8(snapshot);
        std::vector<double> phi;
        size_t byte_prior = 0;
        if (!pruner.ag.enabled()) {
            std::vector<uint64_t> counts;
            if (!unigram_loo(pruner.corpus, snapshot, counts, phi)) return false;
            // Unseen byte fallbacks contribute to unigram scores, not corpus length.
            byte_prior = std::count(counts.begin(), counts.begin() + kNumBytes, uint64_t(0));
            apply_counts(snapshot, counts);
        }
        for (size_t i = 0; i < due.size(); ++i) {
            const auto& tier = due[i];
            Progress prog(tier.label(), verbose);
            auto& result = results[tier.index];
            result = i + 1 == due.size() ? std::move(snapshot) : snapshot;
            auto target = tier.limits(pruner.corpus_bytes);
            target.tokens += byte_prior;
            if (pruner.ag.enabled()) {
                if (!pruner.anygram_prune(result, target)) return false;
            } else {
                pruner.unigram_prune(result, target, &prog, &phi);
            }
            prog.result = result.size();
        }
        return true;
    }

    // [8.4] Training loop: measure, probe, export, then grow
    bool train(PyObject* texts, uint64_t isolate_digits, int workers, size_t cache_limit, size_t max_len,
               const AnyGramConfig& ag) {
        CorpusCache cache(cache_limit);
        const CorpusReader corpus{cache, texts, isolate_digits, workers};
        Growth growth{max_len, isolate_digits, ensure_unicode, verbose};
        PieceCounts vocab;
        if (!seed(corpus, growth, vocab)) return false;
        if (pending.empty()) return true;
        cache.prepare();
        const Pruner pruner{corpus, ag, growth.bytes, max_len};

        for (int round = 1; ; ++round) {
            // A tier sees the vocabulary that produced this round's counts, before additions.
            const size_t size = vocab.size();
            PieceCounts additions;
            double compression;
            if (!growth.step(corpus, vocab, round, size < goal(), additions, compression)) return false;
            if (!additions.empty() && !probe(pruner, vocab, size, compression)) return false;
            auto due = take_due(size, additions.empty());
            if (pending.empty()) {
                growth = {};
                return export_from(pruner, std::move(vocab), due);
            }
            if (!due.empty() && !export_from(pruner, vocab, due)) return false;
            vocab.reserve(vocab.size() + additions.size());
            for (auto& piece : additions) vocab.push_back(std::move(piece));
        }
    }
};

// ============================================================================
// [9] CPython interface
// ============================================================================

// [9.1] Argument parsing and Python result builders
#ifdef _PyCFunction_CAST
#define BP_CFUNC_CAST(fn) _PyCFunction_CAST(fn)
#else
#define BP_CFUNC_CAST(fn) reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(fn))
#endif

static PyObject* translate_exception() {
    if (PyErr_Occurred()) return nullptr;
    try {
        throw;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "unknown native exception");
    }
    return nullptr;
}

struct Call {
    PyObject* const* args;
    Py_ssize_t nargs;
    PyObject* kwnames;
};

struct Arg {
    const char* name;
    void* dst;
    char type;
    bool kw_only = false;
};

template <typename T, typename F>
static bool set_number(PyObject* obj, void* dst, F&& conv) {
    T v = conv(obj);
    if (PyErr_Occurred()) return false;
    *static_cast<T*>(dst) = v;
    return true;
}

static bool convert_arg(PyObject* obj, void* dst, char type) {
    if (!obj) return true;
    switch (type) {
    case 'b': {
        if (obj == Py_False || obj == Py_True) {
            *static_cast<bool*>(dst) = obj == Py_True;
            return true;
        }
        int v = PyObject_IsTrue(obj);
        if (v < 0) return false;
        *static_cast<bool*>(dst) = v != 0;
        return true;
    }
    case 'i': return set_number<int64_t>(obj, dst, PyLong_AsLongLong);
    case 'd': return set_number<double>(obj, dst, PyFloat_AsDouble);
    case 'u': return set_number<uint64_t>(obj, dst, PyLong_AsUnsignedLongLong);
    default: *static_cast<PyObject**>(dst) = obj; return true;
    }
}

static bool parse_args(const Call& c, std::initializer_list<Arg> specs, Py_ssize_t pos = 1) {
    for (const auto& spec : specs) {
        if (spec.dst && !spec.kw_only && pos < c.nargs && !convert_arg(c.args[pos], spec.dst, spec.type))
            return false;
        if (spec.dst && !spec.kw_only) ++pos;
    }
    const Py_ssize_t nk = c.kwnames ? PyTuple_GET_SIZE(c.kwnames) : 0;
    for (Py_ssize_t i = 0; i < nk; ++i) {
        const char* key = PyUnicode_AsUTF8(PyTuple_GET_ITEM(c.kwnames, i));
        if (!key) return false;
        const Arg* match = nullptr;
        for (const auto& spec : specs) {
            if (spec.dst && std::strcmp(key, spec.name) == 0) {
                match = &spec;
                break;
            }
        }
        if (!match) return failf(PyExc_TypeError, "unexpected keyword argument '%s'", key);
        if (!convert_arg(c.args[c.nargs + i], match->dst, match->type)) return false;
    }
    return true;
}

static bool need_args(Py_ssize_t nargs, const char* msg) {
    return nargs > 0 || fail(msg, PyExc_TypeError);
}

template <typename T, typename F>
static PyObject* vec_to_list(const T* data, size_t n, F&& make_item) {
    PyRef lst(PyList_New(n));
    if (!lst) return nullptr;
    for (size_t i = 0; i < n; ++i) {
        PyObject* item = make_item(data[i]);
        if (!item) return nullptr;
        PyList_SET_ITEM(lst.p, i, item);
    }
    return lst.release();
}

template <typename T, typename F>
static PyObject* vec_to_list(const std::vector<T>& vec, F&& make_item) {
    return vec_to_list(vec.data(), vec.size(), make_item);
}

static PyObject* pack_pair(PyObject* a, PyObject* b) {
    PyRef ra(a), rb(b);
    return (a && b) ? PyTuple_Pack(2, a, b) : nullptr;
}

template <typename F>
static PyObject* map_sequence(PyObject* obj, const char* err, F&& fn) {
    PyRef seq(PySequence_Fast(obj, err));
    if (!seq) return nullptr;
    return vec_to_list(PySequence_Fast_ITEMS(seq.p), size_t(PySequence_Fast_GET_SIZE(seq.p)), fn);
}

static PyObject* offsets_to_pylist(const Offsets& offsets) {
    return vec_to_list(offsets, [](const auto& p) -> PyObject* {
        PyRef tup(PyTuple_New(2)), s(PyLong_FromLongLong(p.first)), e(PyLong_FromLongLong(p.second));
        if (!tup || !s || !e) return nullptr;
        PyTuple_SET_ITEM(tup.p, 0, s.release());
        PyTuple_SET_ITEM(tup.p, 1, e.release());
        return tup.release();
    });
}

// [9.2] Tokenizer lifetime and construction
struct PyTokenizer {
    PyObject_HEAD
    TokenizerCore* core;
};

static PyObject* PyTokenizer_new(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<PyTokenizer*>(type->tp_alloc(type, 0));
    if (self) self->core = nullptr;
    return reinterpret_cast<PyObject*>(self);
}

static void PyTokenizer_dealloc(PyTokenizer* self) {
    delete self->core;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int PyTokenizer_init(PyTokenizer* self, PyObject* args, PyObject* kwds) {
    PyObject* items;
    static const char* kwlist[] = {"items", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O", const_cast<char**>(kwlist), &items)) return -1;
    auto core = std::make_unique<TokenizerCore>();
    if (!core->init(items)) return -1;
    delete self->core;
    self->core = core.release();
    return 0;
}

// [9.3] Encoding options, special-token policy and offsets
static bool fill_special_mask(const TokenizerCore* core, PyObject* obj, std::vector<uint8_t>& mask,
                              bool all_sets_mask, const char* arg_name) {
    size_t ns = core->added_tokens.size();
    if (obj == Py_None) return true;
    if (PyUnicode_Check(obj)) {
        const char* s = PyUnicode_AsUTF8(obj);
        if (!s) return false;
        if (std::strcmp(s, "all") == 0) {
            if (all_sets_mask) mask.assign(ns, 1);
            return true;
        }
        return failf(PyExc_TypeError, "%s must be 'all', a collection of special token strings, or None", arg_name);
    }
    PyRef it(PyObject_GetIter(obj));
    if (!it) return false;
    mask.assign(ns, 0);
    while (PyRef item = PyRef(PyIter_Next(it.p))) {
        if (!PyUnicode_Check(item.p)) return failf(PyExc_TypeError, "%s items must be str", arg_name);
        Py_ssize_t slen;
        const char* s = PyUnicode_AsUTF8AndSize(item.p, &slen);
        if (!s) return false;
        auto found = core->added_str2idx.find(std::string_view(s, size_t(slen)));
        if (found != core->added_str2idx.end()) mask[found->second] = 1;
    }
    return !PyErr_Occurred();
}

struct ParsedEncodeArgs {
    EncodeParams params;
    bool iter = false;
    int64_t num_threads = -1;
    std::vector<uint8_t> allowed_mask, disallowed_mask;

    bool parse(const TokenizerCore* core, bool is_batch, bool is_tokenize, const Call& c) {
        if (!c.kwnames) {
            Py_ssize_t pos = 1;
            auto next = [&]() { return pos < c.nargs ? c.args[pos++] : nullptr; };
            if (!is_tokenize && (!convert_arg(next(), &params.add_bos, 'b') ||
                                 !convert_arg(next(), &params.add_eos, 'b'))) return false;
            if (!convert_arg(next(), &params.alpha, 'd')) return false;
            if (!std::isfinite(params.alpha)) return fail("alpha must be finite");
            return is_batch ? convert_arg(next(), &num_threads, 'i') : convert_arg(next(), &iter, 'b');
        }
        PyObject *maxlen = nullptr, *allow = nullptr, *ban = nullptr;
        if (!parse_args(c, {
                {"add_bos", is_tokenize ? nullptr : &params.add_bos, 'b'},
                {"add_eos", is_tokenize ? nullptr : &params.add_eos, 'b'},
                {"alpha", &params.alpha, 'd'},
                is_batch ? Arg{"num_threads", &num_threads, 'i'} : Arg{"iter", &iter, 'b'},
                {"return_offsets", &params.want_offsets, 'b', true},
                {"char_offsets", &params.char_offsets, 'b', true},
                {"split_special_tokens", &params.split_special, 'b', true},
                {"max_length", &maxlen, 'O', true},
                {"allowed_special", &allow, 'O', true},
                {"disallowed_special", &ban, 'O', true},
            })) return false;
        if (!std::isfinite(params.alpha)) return fail("alpha must be finite");

        if (maxlen && maxlen != Py_None) {
            long ml = PyLong_AsLong(maxlen);
            if (ml == -1 && PyErr_Occurred()) return false;
            if (ml < 0) return fail("max_length must be non-negative or None");
            params.max_length = ml;
        }
        if (allow && !fill_special_mask(core, allow, allowed_mask, false, "allowed_special")) return false;
        if (allow && allow != Py_None && !PyUnicode_Check(allow)) {
            params.split_special = std::none_of(allowed_mask.begin(), allowed_mask.end(),
                                                [](uint8_t x) { return x != 0; });
        }
        if (ban && !fill_special_mask(core, ban, disallowed_mask, true, "disallowed_special")) return false;
        params.allowed_mask = allowed_mask.empty() ? nullptr : allowed_mask.data();
        params.disallowed_mask = disallowed_mask.empty() ? nullptr : disallowed_mask.data();
        return true;
    }
};

static PyObject* make_encode_error(const TokenizerCore* core, const EncodeError& err, int64_t batch_idx = -1) {
    std::string msg;
    if (err.status == kDisallowedSpecial) {
        const PieceSlot& s = core->pieces[err.token_id];
        std::string token(s.ptr, s.len);
        msg = "encountered disallowed special token '" + token + "'";
        if (batch_idx >= 0) msg += " at batch index " + std::to_string(batch_idx);
        msg += " (byte offset " + std::to_string(err.byte_pos) + "). "
               "Pass allowed_special={'" + token + "'} (or 'all') to allow it, "
               "or disallowed_special=() to encode as plain text.";
    } else {
        if (batch_idx >= 0) msg = "batch index " + std::to_string(batch_idx) + ": ";
        msg += "text cannot be segmented with this vocabulary (missing single-byte tokens?)";
    }
    return py_err(PyExc_ValueError, msg.c_str());
}

static void to_char_offsets(const char* data, size_t len, Offsets& offs) {
    size_t i = 0;
    int64_t lead = -1;
    auto cp_at = [&](size_t b) {
        while (i <= b && i < len) {
            if ((static_cast<uint8_t>(data[i]) & 0xC0) != 0x80) ++lead;
            ++i;
        }
        return lead;
    };
    for (auto& [s, e] : offs) {
        if (e > s && s >= 0 && size_t(e) <= len) {
            int64_t cs = cp_at(size_t(s));
            int64_t ce = cp_at(size_t(e) - 1) + 1;
            s = cs;
            e = ce;
        } else {
            s = e = 0;
        }
    }
}

// [9.4] Single, batch and flat encoding
struct EncodedText {
    Ids ids;
    Offsets offsets;
    EncodeError error;

    bool encode(const TokenizerCore& core, const Utf8Text& text, const EncodeParams& params, uint64_t seed) {
        error.status = core.encode_text(text.data, text.len, params, seed, ids, offsets, &error);
        if (error.status != kOk) return false;
        if (params.want_offsets && params.char_offsets && text.need_char_map)
            to_char_offsets(text.data, text.len, offsets);
        return true;
    }
};

static size_t encode_rows(const TokenizerCore& core, const std::vector<Utf8Text>& texts,
                          const EncodeParams& params, int threads, EncodedText* rows) {
    const uint64_t seed = core.next_seed();
    std::atomic<size_t> first_error{texts.size()};
    AllowThreads gil;
    parallel_for(texts.size(), threads, [&](size_t i, int) {
        // A later failure can cancel only the suffix. Earlier rows still determine the error.
        size_t limit = first_error.load(std::memory_order_relaxed);
        if (i >= limit) return;
        if (rows[i].encode(core, texts[i], params, TokenizerCore::derive_seed(seed, i))) return;
        while (i < limit && !first_error.compare_exchange_weak(limit, i, std::memory_order_relaxed)) {}
    });
    return first_error.load(std::memory_order_relaxed);
}

static PyObject* pack_flat(const EncodedText* rows, size_t n, int threads) {
    PyRef off_buf(PyByteArray_FromStringAndSize(nullptr, (n + 1) * sizeof(int64_t)));
    if (!off_buf) return nullptr;
    auto* offsets = reinterpret_cast<int64_t*>(PyByteArray_AS_STRING(off_buf.p));
    offsets[0] = 0;
    for (size_t i = 0; i < n; ++i) offsets[i + 1] = offsets[i] + int64_t(rows[i].ids.size());
    const Py_ssize_t bytes = offsets[n] * static_cast<Py_ssize_t>(sizeof(int32_t));
    PyRef buf(PyByteArray_FromStringAndSize(nullptr, bytes));
    if (!buf) return nullptr;
    auto* dst = reinterpret_cast<int32_t*>(PyByteArray_AS_STRING(buf.p));
    {
        AllowThreads gil;
        const int copies = int(std::min<Py_ssize_t>(threads, 1 + bytes / (1 << 20)));
        parallel_for(n, copies, [&](size_t i, int) {
            const auto& ids = rows[i].ids;
            if (!ids.empty()) std::memcpy(dst + offsets[i], ids.data(), ids.size() * sizeof(int32_t));
        });
    }
    return pack_pair(buf.release(), off_buf.release());
}

enum EncodeMode { kTokenize = 1, kBatch = 2, kFlat = 4 };

template <int Mode>
static PyObject* py_encode(PyTokenizer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) try {
    constexpr bool is_tokenize = (Mode & kTokenize) != 0;
    constexpr bool is_batch = (Mode & kBatch) != 0;
    constexpr bool is_flat = (Mode & kFlat) != 0;
    if (!need_args(nargs, is_batch ? "missing 'texts'" : "missing 'text'")) return nullptr;
    TokenizerCore* core = self->core;
    ParsedEncodeArgs pa;
    if (!pa.parse(core, is_batch, is_tokenize, {args, nargs, kwnames})) return nullptr;
    auto to_py = [&](const EncodedText& row) {
        return vec_to_list(row.ids, [&](int32_t id) {
            return is_tokenize ? core->get_py_piece(id) : core->get_py_id(id);
        });
    };
    if constexpr (!is_batch) {
        Utf8Text text;
        if (!text.init(args[0])) return nullptr;
        if (pa.params.char_offsets && !text.nfc_same) Py_RETURN_NOTIMPLEMENTED;
        thread_local EncodedText row;
        if (!row.encode(*core, text, pa.params, core->next_seed())) return make_encode_error(core, row.error);
        PyRef result(to_py(row));
        if (!result) return nullptr;
        if (pa.params.want_offsets) return pack_pair(result.release(), offsets_to_pylist(row.offsets));
        if (pa.iter) return PyObject_GetIter(result.p);
        return result.release();
    } else {
        PyRef seq(PySequence_Fast(args[0], "texts must be a sequence"));
        if (!seq) return nullptr;
        const size_t n = size_t(PySequence_Fast_GET_SIZE(seq.p));
        std::vector<Utf8Text> texts(n);
        size_t total_bytes = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!texts[i].init(PySequence_Fast_GET_ITEM(seq.p, i))) return nullptr;
            if (pa.params.char_offsets && !texts[i].nfc_same) Py_RETURN_NOTIMPLEMENTED;
            total_bytes += texts[i].len;
        }
        Py_CLEAR(seq.p);

        const size_t limit = default_threads();
        const size_t requested = pa.num_threads <= 0 ? limit : std::min<uint64_t>(limit, pa.num_threads);
        const int threads = int(std::min({requested, n, total_bytes / 16384 + 1}));
        thread_local std::vector<EncodedText> rows;
        if (rows.size() < n) rows.resize(n);
        const size_t failed = encode_rows(*core, texts, pa.params, threads, rows.data());
        if (failed < n) return make_encode_error(core, rows[failed].error, int64_t(failed));
        if constexpr (is_flat) return pack_flat(rows.data(), n, threads);

        PyRef out(vec_to_list(rows.data(), n, to_py));
        if (!out || !pa.params.want_offsets) return out.release();
        auto to_offsets = [](const EncodedText& row) { return offsets_to_pylist(row.offsets); };
        return pack_pair(out.release(), vec_to_list(rows.data(), n, to_offsets));
    }
} catch (...) {
    return translate_exception();
}

// [9.5] Decoding and vocabulary access
static bool native_id_buffer(const Py_buffer& view) {
    if (view.ndim != 1 || !view.format) return false;
    const char* fmt = view.format;
    if (*fmt == '@' || *fmt == '=') ++fmt;
    if (!fmt[0] || fmt[1]) return false;
    const bool native_long = (*fmt == 'l' || *fmt == 'L') && size_t(view.itemsize) == sizeof(long);
    return (view.itemsize == 4 && (*fmt == 'i' || *fmt == 'I' || native_long)) ||
           (view.itemsize == 8 && (*fmt == 'q' || *fmt == 'Q' || native_long));
}

static PyObject* decode_ids_impl(const TokenizerCore* core, PyObject* ids_obj, bool skip_special,
                                 const char* errors, std::string& buf) {
    auto decode = [&](size_t n, auto read) -> PyObject* {
        buf.clear();
        if (buf.capacity() < n * 3) buf.reserve(n * 3);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t id = static_cast<uint64_t>(read(i));
            if (id >= core->pieces.size()) {
                if (PyErr_Occurred()) return nullptr;
                return py_err(PyExc_IndexError, "token id out of range");
            }
            if (!skip_special || (id >= kNumMetaTokens && !core->is_special_id[id]))
                buf.append(core->pieces[id].ptr, core->pieces[id].len);
        }
        return PyUnicode_DecodeUTF8(buf.data(), buf.size(), errors);
    };
    if (!PyList_Check(ids_obj) && !PyTuple_Check(ids_obj)) {
        Py_buffer v{};
        if (PyObject_GetBuffer(ids_obj, &v, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0) {
            PyErr_Clear();
        } else if (!native_id_buffer(v)) {
            PyBuffer_Release(&v);
        } else {
            const auto* raw = static_cast<const char*>(v.buf);
            auto typed = [&](auto tag) {
                return decode(size_t(v.len / v.itemsize), [&](size_t i) {
                    decltype(tag) id;
                    std::memcpy(&id, raw + i * sizeof(id), sizeof(id));
                    return id;
                });
            };
            PyObject* out = v.itemsize == 4 ? typed(uint32_t{}) : typed(uint64_t{});
            PyBuffer_Release(&v);
            return out;
        }
    }
    PyRef seq(PySequence_Fast(ids_obj, "ids must be an iterable of token ids"));
    if (!seq) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    PyObject* const* items = PySequence_Fast_ITEMS(seq.p);
    return decode(size_t(n), [&](size_t i) { return PyLong_AsLong(items[i]); });
}

template <bool IsBatch>
static PyObject* PyTokenizer_decode(PyTokenizer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (!need_args(nargs, IsBatch ? "decode_batch() missing 'batch'" : "decode() missing 'ids'")) return nullptr;
    bool skip_special = true;
    PyObject* err = nullptr;
    if (!parse_args({args, nargs, kwnames}, {{"skip_special_tokens", &skip_special, 'b'}, {"errors", &err, 'O'}}))
        return nullptr;
    const char* errors = err ? PyUnicode_AsUTF8(err) : "ignore";
    if (!errors) return nullptr;
    std::string buf;
    auto decode = [&](PyObject* ids) { return decode_ids_impl(self->core, ids, skip_special, errors, buf); };
    if constexpr (!IsBatch) return decode(args[0]);
    return map_sequence(args[0], "batch must be a sequence of id sequences", decode);
}

static int32_t lookup_piece(TokenizerCore* core, PyObject* p) {
    if (PyUnicode_Check(p)) {
        Py_ssize_t slen;
        const char* s = PyUnicode_AsUTF8AndSize(p, &slen);
        if (!s) return -1;
        std::string_view sv(s, slen);
        for (size_t i = 0; i < kNumMetaTokens; ++i) {
            if (sv == kMetaPieces[i]) return int32_t(i);
        }
        auto it = core->added_str2idx.find(std::string_view(s, size_t(slen)));
        if (it != core->added_str2idx.end()) return core->added_tokens[it->second].id;
    } else if (PyBytes_Check(p)) {
        core->ensure_piece2id();
        auto it = core->piece2id.find(std::string_view(PyBytes_AS_STRING(p), PyBytes_GET_SIZE(p)));
        if (it != core->piece2id.end()) return it->second;
    }
    PyErr_SetObject(PyExc_KeyError, p);
    return -1;
}

static PyObject* PyTokenizer_piece_to_id(PyTokenizer* self, PyObject* p) {
    int32_t id = lookup_piece(self->core, p);
    return id < 0 ? nullptr : PyLong_FromLong(id);
}

static PyObject* PyTokenizer_id_to_piece(PyTokenizer* self, PyObject* id_obj) {
    long id = PyLong_AsLong(id_obj);
    if (id == -1 && PyErr_Occurred()) return nullptr;
    if (id < 0 || size_t(id) >= self->core->pieces.size()) {
        PyErr_SetObject(PyExc_KeyError, id_obj);
        return nullptr;
    }
    return self->core->get_py_piece(int32_t(id));
}

static PyObject* PyTokenizer_piece_score(PyTokenizer* self, PyObject* p) {
    if (!PyBytes_Check(p)) return py_err(PyExc_TypeError, "piece must be bytes");
    int32_t id = lookup_piece(self->core, p);
    return id < 0 ? nullptr : PyFloat_FromDouble(self->core->scores[id]);
}

static PyObject* PyTokenizer_piece_count(PyTokenizer* self, PyObject* p) {
    if (!PyBytes_Check(p)) return py_err(PyExc_TypeError, "piece must be bytes");
    int32_t id = lookup_piece(self->core, p);
    return id < 0 ? nullptr : PyLong_FromUnsignedLongLong(self->core->counts[id]);
}

static PyObject* PyTokenizer_pieces_to_ids(PyTokenizer* self, PyObject* pieces_obj) {
    return map_sequence(pieces_obj, "pieces must be a sequence",
                        [&](PyObject* p) { return PyTokenizer_piece_to_id(self, p); });
}

static PyObject* PyTokenizer_ids_to_pieces(PyTokenizer* self, PyObject* ids_obj) {
    return map_sequence(ids_obj, "ids must be a sequence",
                        [&](PyObject* id) { return PyTokenizer_id_to_piece(self, id); });
}

static PyObject* PyTokenizer_set_seed(PyTokenizer* self, PyObject* seed_obj) {
    if (!self->core) return py_err(PyExc_RuntimeError, "tokenizer core is not initialized");
    unsigned long long s = seed_obj == Py_None ? 0 : PyLong_AsUnsignedLongLongMask(seed_obj);
    if (s == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return nullptr;
    self->core->rng_state.store(seed_obj == Py_None ? clock_seed() : mix64(s), std::memory_order_relaxed);
    Py_RETURN_NONE;
}

static PyObject* PyTokenizer_get_added_tokens(PyTokenizer* self, PyObject*) {
    return vec_to_list(self->core->added_tokens, [](const AddedToken& st) {
        return Py_BuildValue("(s#iOOOO)", st.content.data(), static_cast<Py_ssize_t>(st.content.size()),
                             st.id, st.lstrip ? Py_True : Py_False, st.rstrip ? Py_True : Py_False,
                             st.atomic ? Py_True : Py_False, st.special ? Py_True : Py_False);
    });
}

static PyObject* PyTokenizer_set_added_tokens(PyTokenizer* self, PyObject* specs) {
    if (!self->core->set_added_tokens(specs)) return nullptr;
    Py_RETURN_NONE;
}

static PyObject* PyTokenizer_is_special_token_id(PyTokenizer* self, PyObject* id_obj) {
    long id = PyLong_AsLong(id_obj);
    if (id == -1 && PyErr_Occurred()) return nullptr;
    return PyBool_FromLong(self->core->is_special(int32_t(id)) ? 1 : 0);
}

static PyObject* PyTokenizer_to_bytes(PyTokenizer* self, PyObject*) {
    return self->core->serialize();
}

static PyObject* PyTokenizer_load_buffer(PyTokenizer* self, PyObject* buf_obj) {
    auto core = std::make_unique<TokenizerCore>();
    auto& view = core->model_buffer;
    if (PyObject_GetBuffer(buf_obj, &view, PyBUF_CONTIG_RO) < 0) return nullptr;
    if (!core->load_binary(static_cast<const uint8_t*>(view.buf), size_t(view.len))) return nullptr;
    delete self->core;
    self->core = core.release();
    Py_RETURN_NONE;
}

static PyObject* PyTokenizer_get_vocab_size(PyTokenizer* self, void*) {
    return PyLong_FromSize_t(self->core->pieces.size());
}

// [9.6] Training options and entry points
static bool parse_int64_list(PyObject* obj, std::vector<int64_t>& out) {
    PyRef seq(PySequence_Fast(obj, "max_vocab_sizes must be a sequence"));
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    out.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long long v = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq.p, i));
        if (v == -1 && PyErr_Occurred()) return false;
        out[i] = v;
    }
    return true;
}

static bool parse_double_list(PyObject* obj, std::vector<double>& out) {
    PyRef seq(PySequence_Fast(obj, "min_compressions must be a sequence"));
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    out.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq.p, i));
        if (v == -1.0 && PyErr_Occurred()) return false;
        if (!std::isfinite(v) || v < 0.0) return fail("min_compressions entries must be finite and >= 0");
        out[i] = v;
    }
    return true;
}

static PyObject* pack_piece_lists(const std::vector<PieceCounts>& lists) {
    return vec_to_list(lists, [](const PieceCounts& v) {
        return vec_to_list(v, [](const auto& kv) {
            return Py_BuildValue("(y#K)", kv.first.data(), static_cast<Py_ssize_t>(kv.first.size()), kv.second);
        });
    });
}

static PyObject* py_train(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) try {
    if (nargs < 2) return py_err(PyExc_TypeError, "train(texts, max_vocab_sizes, ...) required");
    PyObject* texts = args[0];
    uint64_t max_len = 36, cache_mb = 4096, isolate_digits = 0;
    int64_t workers = 1;
    bool ensure_unicode = true, verbose = false;
    PyObject* ag_obj = nullptr;
    PyObject* mc_obj = nullptr;
    if (!parse_args({args, nargs, kwnames},
                    {{"max_piece_length", &max_len, 'u'}, {"isolate_digits", &isolate_digits, 'u'},
                     {"ensure_unicode", &ensure_unicode, 'b'}, {"workers", &workers, 'i'},
                     {"cache_mb", &cache_mb, 'u'}, {"verbose", &verbose, 'b'},
                     {"anygram_config", &ag_obj, 'O'}, {"min_compressions", &mc_obj, 'O'}}, 2)) return nullptr;
    AnyGramConfig ag;
    if (ag_obj && ag_obj != Py_None) {
        unsigned long long sp = 0, dp = 0;
        if (!PyArg_ParseTuple(ag_obj, "KKip:anygram_config", &sp, &dp, &ag.order, &ag.cache))
            return nullptr;
        if (ag.order < 0 || ag.order == 1)
            return py_err(PyExc_ValueError, "anygram_config order must be 0 ('inf') or >= 2");
        ag.probe = reinterpret_cast<AnyGramConfig::ProbeFn>(uintptr_t(sp));
        ag.splits = reinterpret_cast<AnyGramConfig::SplitFn>(uintptr_t(dp));
        if (!ag.enabled())
            return py_err(PyExc_ValueError, "anygram_config function pointers must be non-null");
    }
    {
        PyRef it(PyObject_GetIter(texts));
        if (!it) return nullptr;
        if (it.p == texts)
            return py_err(PyExc_TypeError, "texts must be a re-iterable collection (not a one-shot generator)");
    }
    std::vector<int64_t> sizes;
    if (!parse_int64_list(args[1], sizes)) return nullptr;
    if (sizes.empty()) return PyList_New(0);
    std::vector<double> min_comps(sizes.size(), 0.0);
    if (mc_obj && mc_obj != Py_None) {
        if (!parse_double_list(mc_obj, min_comps)) return nullptr;
        if (min_comps.size() != sizes.size())
            return py_err(PyExc_ValueError, "min_compressions length must match max_vocab_sizes");
    }

    TrainingPlan plan(sizes, min_comps, ensure_unicode, verbose);
    if (plan.goal() > kMaxPackedVocab)
        return py_err(PyExc_ValueError, "target vocab size exceeds 2^20 packed limit");
    const int n_workers = int(std::clamp<int64_t>(workers, 1, 64));
    if (!plan.train(texts, isolate_digits, n_workers, size_t(cache_mb) << 20, size_t(max_len), ag))
        return nullptr;
    return pack_piece_lists(plan.results);
} catch (...) {
    return translate_exception();
}

static bool parse_piece_counts(PyObject* obj, PieceCounts& out) {
    auto parse_pair = [&](PyObject* k, PyObject* v) {
        PyRef kb(PyBytes_Check(k) ? k : PyUnicode_AsUTF8String(k));
        if (!kb) return false;
        if (kb.p == k) Py_INCREF(kb.p);
        unsigned long long c = PyLong_AsUnsignedLongLong(v);
        if (c == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return false;
        out.emplace_back(std::string(PyBytes_AS_STRING(kb.p), PyBytes_GET_SIZE(kb.p)), c);
        return true;
    };
    if (PyDict_Check(obj)) {
        PyObject *k, *v;
        for (Py_ssize_t pos = 0; PyDict_Next(obj, &pos, &k, &v);) {
            if (!parse_pair(k, v)) return false;
        }
        return true;
    }
    PyRef seq(PySequence_Fast(obj, "pieces must be dict or sequence of (bytes, count)"));
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* tup = PySequence_Fast_GET_ITEM(seq.p, i);
        if (!PyTuple_Check(tup)) return fail("expected (bytes, count) tuples", PyExc_TypeError);
        Py_buffer k{};
        unsigned long long c = 0;
        if (!PyArg_ParseTuple(tup, "y*K:pieces", &k, &c)) return false;
        out.emplace_back(std::string(static_cast<char*>(k.buf), k.len), c);
        PyBuffer_Release(&k);
    }
    return true;
}

static PyObject* py_unigram_prune(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) try {
    if (nargs < 1) return py_err(PyExc_TypeError, "unigram_prune(pieces, max_vocab_sizes=None, ...) required");
    PyObject* sizes_obj = nullptr;
    uint64_t max_len = UINT64_MAX;
    int64_t workers = 1;
    if (!parse_args({args, nargs, kwnames}, {{"max_vocab_sizes", &sizes_obj, 'O'},
                                            {"max_piece_length", &max_len, 'u'},
                                            {"workers", &workers, 'i'}}, 1)) return nullptr;
    const bool drop_only = !sizes_obj || sizes_obj == Py_None;
    const size_t eff_max_len = (max_len == UINT64_MAX) ? (drop_only ? SIZE_MAX : size_t(36)) : size_t(max_len);
    PieceCounts pieces;
    std::vector<int64_t> sizes;
    if (!parse_piece_counts(args[0], pieces)) return nullptr;
    if (drop_only) sizes.push_back(std::numeric_limits<int64_t>::max());
    else if (!parse_int64_list(sizes_obj, sizes)) return nullptr;
    auto finals = [&]() {
        AllowThreads gil;
        return prune_counts(std::move(pieces), sizes, eff_max_len, int(std::clamp<int64_t>(workers, 1, 64)));
    }();
    if (drop_only) {
        return vec_to_list(finals[0], [](const auto& kv) {
            return Py_BuildValue("(y#K)", kv.first.data(), static_cast<Py_ssize_t>(kv.first.size()), kv.second);
        });
    }
    return pack_piece_lists(finals);
} catch (...) {
    return translate_exception();
}

static PyObject* py_utf8_valid_prefix_len(PyObject*, PyObject* bytes_obj) {
    if (!PyBytes_Check(bytes_obj)) return py_err(PyExc_TypeError, "expected bytes");
    const auto* p = reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(bytes_obj));
    Py_ssize_t n = PyBytes_GET_SIZE(bytes_obj);
    if (n > 0 && p[n - 1] >= 0x80) {
        for (Py_ssize_t k = 1; k <= 3 && k <= n; ++k) {
            uint8_t b = p[n - k];
            if (is_utf8_continuation(b)) continue;
            Py_ssize_t need = (b >= 0xC2 && b <= 0xDF) ? 2 : (b >= 0xE0 && b <= 0xEF) ? 3 :
                              (b >= 0xF0 && b <= 0xF4) ? 4 : 0;
            if (need && k < need) return PyLong_FromSsize_t(n - k);
            break;
        }
    }
    return PyLong_FromSsize_t(n);
}

// [9.7] Type and module registration
static PyMethodDef PyTokenizer_methods[] = {
    {"encode", BP_CFUNC_CAST((py_encode<0>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"tokenize", BP_CFUNC_CAST((py_encode<kTokenize>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"encode_batch", BP_CFUNC_CAST((py_encode<kBatch>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"tokenize_batch", BP_CFUNC_CAST((py_encode<kBatch | kTokenize>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"encode_batch_flat", BP_CFUNC_CAST((py_encode<kBatch | kFlat>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"decode", BP_CFUNC_CAST((PyTokenizer_decode<false>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"decode_batch", BP_CFUNC_CAST((PyTokenizer_decode<true>)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"piece_to_id", BP_CFUNC_CAST(PyTokenizer_piece_to_id), METH_O, nullptr},
    {"id_to_piece", BP_CFUNC_CAST(PyTokenizer_id_to_piece), METH_O, nullptr},
    {"pieces_to_ids", BP_CFUNC_CAST(PyTokenizer_pieces_to_ids), METH_O, nullptr},
    {"ids_to_pieces", BP_CFUNC_CAST(PyTokenizer_ids_to_pieces), METH_O, nullptr},
    {"piece_score", BP_CFUNC_CAST(PyTokenizer_piece_score), METH_O, nullptr},
    {"piece_count", BP_CFUNC_CAST(PyTokenizer_piece_count), METH_O, nullptr},
    {"set_seed", BP_CFUNC_CAST(PyTokenizer_set_seed), METH_O, nullptr},
    {"_set_added_tokens", BP_CFUNC_CAST(PyTokenizer_set_added_tokens), METH_O, nullptr},
    {"get_added_tokens", BP_CFUNC_CAST(PyTokenizer_get_added_tokens), METH_NOARGS, nullptr},
    {"is_special_token_id", BP_CFUNC_CAST(PyTokenizer_is_special_token_id), METH_O, nullptr},
    {"to_bytes", BP_CFUNC_CAST(PyTokenizer_to_bytes), METH_NOARGS, nullptr},
    {"_load_buffer", BP_CFUNC_CAST(PyTokenizer_load_buffer), METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyGetSetDef PyTokenizer_getset[] = {
    {"vocab_size", reinterpret_cast<getter>(PyTokenizer_get_vocab_size), nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

static PyTypeObject PyTokenizerType = []() {
    PyTypeObject t{PyVarObject_HEAD_INIT(nullptr, 0)};
    t.tp_name = "bytepiece._core.CoreTokenizer";
    t.tp_basicsize = sizeof(PyTokenizer);
    t.tp_dealloc = reinterpret_cast<destructor>(PyTokenizer_dealloc);
    t.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
    t.tp_methods = PyTokenizer_methods;
    t.tp_getset = PyTokenizer_getset;
    t.tp_init = reinterpret_cast<initproc>(PyTokenizer_init);
    t.tp_new = PyTokenizer_new;
    return t;
}();

static PyMethodDef module_methods[] = {
    {"train", BP_CFUNC_CAST(py_train), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"unigram_prune", BP_CFUNC_CAST(py_unigram_prune), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"utf8_valid_prefix_len", BP_CFUNC_CAST(py_utf8_valid_prefix_len), METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT, "bytepiece._core", "High-performance C++ engine for BytePiece", -1, module_methods
};

}  // namespace bp

PyMODINIT_FUNC PyInit__core(void) {
    bp::PyRef unicodedata(PyImport_ImportModule("unicodedata"));
    if (!unicodedata) return nullptr;
    bp::g_nfc_func = PyObject_GetAttrString(unicodedata.p, "normalize");
    bp::g_nfc_name = PyUnicode_FromString("NFC");
    if (!bp::g_nfc_func || !bp::g_nfc_name) return nullptr;
    bp::PyRef m(PyModule_Create(&bp::core_module));
    if (!m || PyType_Ready(&bp::PyTokenizerType) < 0) return nullptr;
    Py_INCREF(&bp::PyTokenizerType);
    if (PyModule_AddObject(m.p, "CoreTokenizer", reinterpret_cast<PyObject*>(&bp::PyTokenizerType)) < 0) {
        Py_DECREF(&bp::PyTokenizerType);
        return nullptr;
    }
    return m.release();
}
