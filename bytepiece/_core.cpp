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
#include <stdexcept>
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

// Branchless selection of {node, len} without cmov chains: identical to win ? {node, len} : old.
static inline BestBack select_back(BestBack old, int32_t node, int32_t len, bool win) {
    uint64_t o, c;
    const BestBack cand{node, len};
    std::memcpy(&o, &old, sizeof(o));
    std::memcpy(&c, &cand, sizeof(c));
    const uint64_t m = uint64_t(0) - uint64_t(win);
    const uint64_t r = o ^ ((o ^ c) & m);
    BestBack out;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

// [2.3] Forward scores and the bounded horizon
struct Segmentation {
    std::vector<double> ring;
    std::vector<double> linear;
    std::vector<int32_t> best_node;
    std::vector<uint8_t> best_len;
    std::vector<BestBack> best_back;
    std::vector<uint32_t> best_pack;
    bool compact = false;
    bool packed = false;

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

    // Training-window buffers (does not touch best_node). Compact windows (large n) keep a
    // bounded ring; smaller windows use a flat score array indexed directly by endpoint.
    double* prepare_train(int32_t n, int32_t max_len, bool compact_mode, bool pack_mode) {
        compact = compact_mode && max_len <= 255;
        packed = !compact && pack_mode && max_len <= 255;
        const size_t count = size_t(n) + 1;
        if (compact) {
            if (best_len.size() < count) best_len.resize(count);
        } else if (packed) {
            if (best_pack.size() < count) best_pack.resize(count);
        } else {
            if (best_back.size() < count) best_back.resize(count);
        }
        if (compact) {
            size_t r = 1;
            while (r <= size_t(max_len)) r <<= 1;
            if (ring.size() < r) ring.resize(r);
            std::fill_n(ring.begin(), r, NEG_INF);
            ring[0] = 0.0;
            return ring.data();
        }
        if (linear.size() < count) linear.resize(count);
        std::fill_n(linear.data(), count, NEG_INF);
        linear[0] = 0.0;
        return linear.data();
    }

    size_t ring_mask(int32_t max_len) const {
        size_t r = 1;
        while (r <= size_t(max_len)) r <<= 1;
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
// When Packed, records (node << 8) | len in a 32-bit array (requires trie.size < 2^24).
template <bool Compact, bool Packed = false>
static bool forward_scores_train(const DoubleArrayTrie& trie, const uint8_t* __restrict text, int32_t n,
                                 Segmentation& seg) {
    const int32_t max_len = trie.max_len;
    double* __restrict ring = seg.prepare_train(n, max_len, Compact, Packed);
    const size_t mask = Compact ? seg.ring_mask(max_len) : 0;
    BestBack* __restrict best = (!Compact && !Packed) ? seg.best_back.data() : nullptr;
    uint32_t* __restrict pack = Packed ? seg.best_pack.data() : nullptr;
    uint8_t* __restrict best_len = Compact ? seg.best_len.data() : nullptr;
    const double* __restrict fwd_score = trie.fwd_score.get();
    const int32_t* __restrict check = trie.check;
    const int32_t* __restrict base = trie.base;
    const TrainRoot* __restrict train_root = trie.train_root;
    const int32_t main_n = n > max_len ? n - max_len : 0;
    auto slot_of = [&](int32_t e) -> size_t {
        if constexpr (Compact) return size_t(e) & mask;
        return size_t(e);
    };
    for (int32_t s = 0; s < n; ++s) {
        const size_t cur = slot_of(s);
        const double prefix = ring[cur];
        if constexpr (Compact) ring[cur] = NEG_INF;
        if (prefix == NEG_INF) continue;
        const int32_t end = s < main_n ? s + max_len : n;
        auto relax = [&](int32_t e, int32_t node, double score) {
            double* slot = ring + slot_of(e);
            const double path = prefix + score;
            const double cur_best = *slot;
            const bool win = path > cur_best;
            if constexpr (Packed) {
                const uint32_t m = 0u - uint32_t(win);
                const uint32_t rec = (uint32_t(node) << 8) | uint32_t(e - s);
                const uint32_t old = pack[e];
                pack[e] = old ^ ((old ^ rec) & m);
                *slot = win ? path : cur_best;
                return;
            }
            *slot = win ? path : cur_best;
            if constexpr (Compact) {
                const uint8_t m = uint8_t(0u - uint32_t(win));
                const uint8_t l = uint8_t(e - s);
                const uint8_t old = best_len[e];
                best_len[e] = old ^ ((old ^ l) & m);
            } else {
                best[e] = select_back(best[e], node, e - s, win);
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
    return ring[slot_of(n)] != NEG_INF;
}

// Dispatch to packed 32-bit backtrace records when node indices fit (falls back to BestBack).
static bool forward_scores_train_adaptive(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                                          Segmentation& seg) {
    if (trie.max_len <= 255 && trie.size < (size_t(1) << 24))
        return forward_scores_train<false, true>(trie, text, n, seg);
    return forward_scores_train<false, false>(trie, text, n, seg);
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

// Byte buffer with uninitialized storage (BigAlloc-backed) so large appends skip zero-filling.
struct OwnedBytes {
    uint8_t* ptr = nullptr;
    size_t len = 0, cap = 0;

    OwnedBytes() = default;
    OwnedBytes(const OwnedBytes&) = delete;
    OwnedBytes& operator=(const OwnedBytes&) = delete;
    OwnedBytes(OwnedBytes&& o) noexcept : ptr(o.ptr), len(o.len), cap(o.cap) {
        o.ptr = nullptr;
        o.len = o.cap = 0;
    }
    OwnedBytes& operator=(OwnedBytes&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            len = o.len;
            cap = o.cap;
            o.ptr = nullptr;
            o.len = o.cap = 0;
        }
        return *this;
    }
    ~OwnedBytes() { reset(); }

    void reset() {
        if (ptr) BigAlloc<uint8_t>{}.deallocate(ptr, cap);
        ptr = nullptr;
        len = cap = 0;
    }
    void swap(OwnedBytes& o) noexcept {
        std::swap(ptr, o.ptr);
        std::swap(len, o.len);
        std::swap(cap, o.cap);
    }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
    size_t size() const { return len; }
    bool empty() const { return len == 0; }

    void reserve(size_t want) {
        if (want <= cap) return;
        const size_t ncap = std::max(want, std::max<size_t>(cap * 2, 4096));
        BigAlloc<uint8_t> alloc;
        uint8_t* np = alloc.allocate(ncap);
        if (len) std::memcpy(np, ptr, len);
        if (ptr) alloc.deallocate(ptr, cap);
        ptr = np;
        cap = ncap;
    }
    // Returns a writable pointer with `extra` spare bytes reserved at data() + size().
    uint8_t* ensure(size_t extra) {
        reserve(len + extra);
        return ptr + len;
    }
    void append(const void* src, size_t n) {
        if (!n) return;
        std::memcpy(ensure(n), src, n);
        len += n;
    }
};

// Conservative NFC identity check for UCD 15.0.0 (disabled on any other UCD version).
// A string of "clean starters" (CCC == 0, NFC(c) == c, and the first element of NFD(c) has CCC == 0)
// with no adjacent primary canonical composition pair (L = previous char, first element of NFD(c) =
// current char's first NFD element) is already NFC: NFD leaves every segment canonically ordered,
// each segment recomposes to its single starter, and no cross-boundary composition can fire.
struct CpRange { uint32_t lo, hi; };
struct CpPair { uint32_t a, b; };

// UCD 15.0.0: 256 ranges (non-clean starters), 41 starter+starter composition pairs, 2061 NFD-first entries.
static constexpr CpRange kNfcNotCleanRanges[] = {
    {0x300, 0x34E}, {0x350, 0x36F}, {0x374, 0x374}, {0x37E, 0x37E},
    {0x387, 0x387}, {0x483, 0x487}, {0x591, 0x5BD}, {0x5BF, 0x5BF},
    {0x5C1, 0x5C2}, {0x5C4, 0x5C5}, {0x5C7, 0x5C7}, {0x610, 0x61A},
    {0x64B, 0x65F}, {0x670, 0x670}, {0x6D6, 0x6DC}, {0x6DF, 0x6E4},
    {0x6E7, 0x6E8}, {0x6EA, 0x6ED}, {0x711, 0x711}, {0x730, 0x74A},
    {0x7EB, 0x7F3}, {0x7FD, 0x7FD}, {0x816, 0x819}, {0x81B, 0x823},
    {0x825, 0x827}, {0x829, 0x82D}, {0x859, 0x85B}, {0x898, 0x89F},
    {0x8CA, 0x8E1}, {0x8E3, 0x8FF}, {0x93C, 0x93C}, {0x94D, 0x94D},
    {0x951, 0x954}, {0x958, 0x95F}, {0x9BC, 0x9BC}, {0x9CD, 0x9CD},
    {0x9DC, 0x9DD}, {0x9DF, 0x9DF}, {0x9FE, 0x9FE}, {0xA33, 0xA33},
    {0xA36, 0xA36}, {0xA3C, 0xA3C}, {0xA4D, 0xA4D}, {0xA59, 0xA5B},
    {0xA5E, 0xA5E}, {0xABC, 0xABC}, {0xACD, 0xACD}, {0xB3C, 0xB3C},
    {0xB4D, 0xB4D}, {0xB5C, 0xB5D}, {0xBCD, 0xBCD}, {0xC3C, 0xC3C},
    {0xC4D, 0xC4D}, {0xC55, 0xC56}, {0xCBC, 0xCBC}, {0xCCD, 0xCCD},
    {0xD3B, 0xD3C}, {0xD4D, 0xD4D}, {0xDCA, 0xDCA}, {0xE38, 0xE3A},
    {0xE48, 0xE4B}, {0xEB8, 0xEBA}, {0xEC8, 0xECB}, {0xF18, 0xF19},
    {0xF35, 0xF35}, {0xF37, 0xF37}, {0xF39, 0xF39}, {0xF43, 0xF43},
    {0xF4D, 0xF4D}, {0xF52, 0xF52}, {0xF57, 0xF57}, {0xF5C, 0xF5C},
    {0xF69, 0xF69}, {0xF71, 0xF76}, {0xF78, 0xF78}, {0xF7A, 0xF7D},
    {0xF80, 0xF84}, {0xF86, 0xF87}, {0xF93, 0xF93}, {0xF9D, 0xF9D},
    {0xFA2, 0xFA2}, {0xFA7, 0xFA7}, {0xFAC, 0xFAC}, {0xFB9, 0xFB9},
    {0xFC6, 0xFC6}, {0x1037, 0x1037}, {0x1039, 0x103A}, {0x108D, 0x108D},
    {0x135D, 0x135F}, {0x1714, 0x1715}, {0x1734, 0x1734}, {0x17D2, 0x17D2},
    {0x17DD, 0x17DD}, {0x18A9, 0x18A9}, {0x1939, 0x193B}, {0x1A17, 0x1A18},
    {0x1A60, 0x1A60}, {0x1A75, 0x1A7C}, {0x1A7F, 0x1A7F}, {0x1AB0, 0x1ABD},
    {0x1ABF, 0x1ACE}, {0x1B34, 0x1B34}, {0x1B44, 0x1B44}, {0x1B6B, 0x1B73},
    {0x1BAA, 0x1BAB}, {0x1BE6, 0x1BE6}, {0x1BF2, 0x1BF3}, {0x1C37, 0x1C37},
    {0x1CD0, 0x1CD2}, {0x1CD4, 0x1CE0}, {0x1CE2, 0x1CE8}, {0x1CED, 0x1CED},
    {0x1CF4, 0x1CF4}, {0x1CF8, 0x1CF9}, {0x1DC0, 0x1DFF}, {0x1F71, 0x1F71},
    {0x1F73, 0x1F73}, {0x1F75, 0x1F75}, {0x1F77, 0x1F77}, {0x1F79, 0x1F79},
    {0x1F7B, 0x1F7B}, {0x1F7D, 0x1F7D}, {0x1FBB, 0x1FBB}, {0x1FBE, 0x1FBE},
    {0x1FC9, 0x1FC9}, {0x1FCB, 0x1FCB}, {0x1FD3, 0x1FD3}, {0x1FDB, 0x1FDB},
    {0x1FE3, 0x1FE3}, {0x1FEB, 0x1FEB}, {0x1FEE, 0x1FEF}, {0x1FF9, 0x1FF9},
    {0x1FFB, 0x1FFB}, {0x1FFD, 0x1FFD}, {0x2000, 0x2001}, {0x20D0, 0x20DC},
    {0x20E1, 0x20E1}, {0x20E5, 0x20F0}, {0x2126, 0x2126}, {0x212A, 0x212B},
    {0x2329, 0x232A}, {0x2ADC, 0x2ADC}, {0x2CEF, 0x2CF1}, {0x2D7F, 0x2D7F},
    {0x2DE0, 0x2DFF}, {0x302A, 0x302F}, {0x3099, 0x309A}, {0xA66F, 0xA66F},
    {0xA674, 0xA67D}, {0xA69E, 0xA69F}, {0xA6F0, 0xA6F1}, {0xA806, 0xA806},
    {0xA82C, 0xA82C}, {0xA8C4, 0xA8C4}, {0xA8E0, 0xA8F1}, {0xA92B, 0xA92D},
    {0xA953, 0xA953}, {0xA9B3, 0xA9B3}, {0xA9C0, 0xA9C0}, {0xAAB0, 0xAAB0},
    {0xAAB2, 0xAAB4}, {0xAAB7, 0xAAB8}, {0xAABE, 0xAABF}, {0xAAC1, 0xAAC1},
    {0xAAF6, 0xAAF6}, {0xABED, 0xABED}, {0xD800, 0xDFFF}, {0xF900, 0xFA0D},
    {0xFA10, 0xFA10}, {0xFA12, 0xFA12}, {0xFA15, 0xFA1E}, {0xFA20, 0xFA20},
    {0xFA22, 0xFA22}, {0xFA25, 0xFA26}, {0xFA2A, 0xFA6D}, {0xFA70, 0xFAD9},
    {0xFB1D, 0xFB1F}, {0xFB2A, 0xFB36}, {0xFB38, 0xFB3C}, {0xFB3E, 0xFB3E},
    {0xFB40, 0xFB41}, {0xFB43, 0xFB44}, {0xFB46, 0xFB4E}, {0xFE20, 0xFE2F},
    {0x101FD, 0x101FD}, {0x102E0, 0x102E0}, {0x10376, 0x1037A}, {0x10A0D, 0x10A0D},
    {0x10A0F, 0x10A0F}, {0x10A38, 0x10A3A}, {0x10A3F, 0x10A3F}, {0x10AE5, 0x10AE6},
    {0x10D24, 0x10D27}, {0x10EAB, 0x10EAC}, {0x10EFD, 0x10EFF}, {0x10F46, 0x10F50},
    {0x10F82, 0x10F85}, {0x11046, 0x11046}, {0x11070, 0x11070}, {0x1107F, 0x1107F},
    {0x110B9, 0x110BA}, {0x11100, 0x11102}, {0x11133, 0x11134}, {0x11173, 0x11173},
    {0x111C0, 0x111C0}, {0x111CA, 0x111CA}, {0x11235, 0x11236}, {0x112E9, 0x112EA},
    {0x1133B, 0x1133C}, {0x1134D, 0x1134D}, {0x11366, 0x1136C}, {0x11370, 0x11374},
    {0x11442, 0x11442}, {0x11446, 0x11446}, {0x1145E, 0x1145E}, {0x114C2, 0x114C3},
    {0x115BF, 0x115C0}, {0x1163F, 0x1163F}, {0x116B6, 0x116B7}, {0x1172B, 0x1172B},
    {0x11839, 0x1183A}, {0x1193D, 0x1193E}, {0x11943, 0x11943}, {0x119E0, 0x119E0},
    {0x11A34, 0x11A34}, {0x11A47, 0x11A47}, {0x11A99, 0x11A99}, {0x11C3F, 0x11C3F},
    {0x11D42, 0x11D42}, {0x11D44, 0x11D45}, {0x11D97, 0x11D97}, {0x11F41, 0x11F42},
    {0x16AF0, 0x16AF4}, {0x16B30, 0x16B36}, {0x16FF0, 0x16FF1}, {0x1BC9E, 0x1BC9E},
    {0x1D15E, 0x1D169}, {0x1D16D, 0x1D172}, {0x1D17B, 0x1D182}, {0x1D185, 0x1D18B},
    {0x1D1AA, 0x1D1AD}, {0x1D1BB, 0x1D1C0}, {0x1D242, 0x1D244}, {0x1E000, 0x1E006},
    {0x1E008, 0x1E018}, {0x1E01B, 0x1E021}, {0x1E023, 0x1E024}, {0x1E026, 0x1E02A},
    {0x1E08F, 0x1E08F}, {0x1E130, 0x1E136}, {0x1E2AE, 0x1E2AE}, {0x1E2EC, 0x1E2EF},
    {0x1E4EC, 0x1E4EF}, {0x1E8D0, 0x1E8D6}, {0x1E944, 0x1E94A}, {0x2F800, 0x2FA1D},
};
static constexpr CpPair kNfcSsPairs[] = {
    {0x9C7, 0x9BE}, {0x9C7, 0x9D7}, {0xB47, 0xB3E}, {0xB47, 0xB56},
    {0xB47, 0xB57}, {0xB92, 0xBD7}, {0xBC6, 0xBBE}, {0xBC6, 0xBD7},
    {0xBC7, 0xBBE}, {0xCBF, 0xCD5}, {0xCC6, 0xCC2}, {0xCC6, 0xCD5},
    {0xCC6, 0xCD6}, {0xCCA, 0xCD5}, {0xD46, 0xD3E}, {0xD46, 0xD57},
    {0xD47, 0xD3E}, {0xDD9, 0xDCF}, {0xDD9, 0xDDF}, {0x1025, 0x102E},
    {0x1B05, 0x1B35}, {0x1B07, 0x1B35}, {0x1B09, 0x1B35}, {0x1B0B, 0x1B35},
    {0x1B0D, 0x1B35}, {0x1B11, 0x1B35}, {0x1B3A, 0x1B35}, {0x1B3C, 0x1B35},
    {0x1B3E, 0x1B35}, {0x1B3F, 0x1B35}, {0x1B42, 0x1B35}, {0x11131, 0x11127},
    {0x11132, 0x11127}, {0x11347, 0x1133E}, {0x11347, 0x11357}, {0x114B9, 0x114B0},
    {0x114B9, 0x114BA}, {0x114B9, 0x114BD}, {0x115B8, 0x115AF}, {0x115B9, 0x115AF},
    {0x11935, 0x11930},
};
static constexpr CpPair kNfcFirstNfd[] = {
    {0xC0, 0x41}, {0xC1, 0x41}, {0xC2, 0x41}, {0xC3, 0x41}, {0xC4, 0x41}, {0xC5, 0x41},
    {0xC7, 0x43}, {0xC8, 0x45}, {0xC9, 0x45}, {0xCA, 0x45}, {0xCB, 0x45}, {0xCC, 0x49},
    {0xCD, 0x49}, {0xCE, 0x49}, {0xCF, 0x49}, {0xD1, 0x4E}, {0xD2, 0x4F}, {0xD3, 0x4F},
    {0xD4, 0x4F}, {0xD5, 0x4F}, {0xD6, 0x4F}, {0xD9, 0x55}, {0xDA, 0x55}, {0xDB, 0x55},
    {0xDC, 0x55}, {0xDD, 0x59}, {0xE0, 0x61}, {0xE1, 0x61}, {0xE2, 0x61}, {0xE3, 0x61},
    {0xE4, 0x61}, {0xE5, 0x61}, {0xE7, 0x63}, {0xE8, 0x65}, {0xE9, 0x65}, {0xEA, 0x65},
    {0xEB, 0x65}, {0xEC, 0x69}, {0xED, 0x69}, {0xEE, 0x69}, {0xEF, 0x69}, {0xF1, 0x6E},
    {0xF2, 0x6F}, {0xF3, 0x6F}, {0xF4, 0x6F}, {0xF5, 0x6F}, {0xF6, 0x6F}, {0xF9, 0x75},
    {0xFA, 0x75}, {0xFB, 0x75}, {0xFC, 0x75}, {0xFD, 0x79}, {0xFF, 0x79}, {0x100, 0x41},
    {0x101, 0x61}, {0x102, 0x41}, {0x103, 0x61}, {0x104, 0x41}, {0x105, 0x61}, {0x106, 0x43},
    {0x107, 0x63}, {0x108, 0x43}, {0x109, 0x63}, {0x10A, 0x43}, {0x10B, 0x63}, {0x10C, 0x43},
    {0x10D, 0x63}, {0x10E, 0x44}, {0x10F, 0x64}, {0x112, 0x45}, {0x113, 0x65}, {0x114, 0x45},
    {0x115, 0x65}, {0x116, 0x45}, {0x117, 0x65}, {0x118, 0x45}, {0x119, 0x65}, {0x11A, 0x45},
    {0x11B, 0x65}, {0x11C, 0x47}, {0x11D, 0x67}, {0x11E, 0x47}, {0x11F, 0x67}, {0x120, 0x47},
    {0x121, 0x67}, {0x122, 0x47}, {0x123, 0x67}, {0x124, 0x48}, {0x125, 0x68}, {0x128, 0x49},
    {0x129, 0x69}, {0x12A, 0x49}, {0x12B, 0x69}, {0x12C, 0x49}, {0x12D, 0x69}, {0x12E, 0x49},
    {0x12F, 0x69}, {0x130, 0x49}, {0x134, 0x4A}, {0x135, 0x6A}, {0x136, 0x4B}, {0x137, 0x6B},
    {0x139, 0x4C}, {0x13A, 0x6C}, {0x13B, 0x4C}, {0x13C, 0x6C}, {0x13D, 0x4C}, {0x13E, 0x6C},
    {0x143, 0x4E}, {0x144, 0x6E}, {0x145, 0x4E}, {0x146, 0x6E}, {0x147, 0x4E}, {0x148, 0x6E},
    {0x14C, 0x4F}, {0x14D, 0x6F}, {0x14E, 0x4F}, {0x14F, 0x6F}, {0x150, 0x4F}, {0x151, 0x6F},
    {0x154, 0x52}, {0x155, 0x72}, {0x156, 0x52}, {0x157, 0x72}, {0x158, 0x52}, {0x159, 0x72},
    {0x15A, 0x53}, {0x15B, 0x73}, {0x15C, 0x53}, {0x15D, 0x73}, {0x15E, 0x53}, {0x15F, 0x73},
    {0x160, 0x53}, {0x161, 0x73}, {0x162, 0x54}, {0x163, 0x74}, {0x164, 0x54}, {0x165, 0x74},
    {0x168, 0x55}, {0x169, 0x75}, {0x16A, 0x55}, {0x16B, 0x75}, {0x16C, 0x55}, {0x16D, 0x75},
    {0x16E, 0x55}, {0x16F, 0x75}, {0x170, 0x55}, {0x171, 0x75}, {0x172, 0x55}, {0x173, 0x75},
    {0x174, 0x57}, {0x175, 0x77}, {0x176, 0x59}, {0x177, 0x79}, {0x178, 0x59}, {0x179, 0x5A},
    {0x17A, 0x7A}, {0x17B, 0x5A}, {0x17C, 0x7A}, {0x17D, 0x5A}, {0x17E, 0x7A}, {0x1A0, 0x4F},
    {0x1A1, 0x6F}, {0x1AF, 0x55}, {0x1B0, 0x75}, {0x1CD, 0x41}, {0x1CE, 0x61}, {0x1CF, 0x49},
    {0x1D0, 0x69}, {0x1D1, 0x4F}, {0x1D2, 0x6F}, {0x1D3, 0x55}, {0x1D4, 0x75}, {0x1D5, 0x55},
    {0x1D6, 0x75}, {0x1D7, 0x55}, {0x1D8, 0x75}, {0x1D9, 0x55}, {0x1DA, 0x75}, {0x1DB, 0x55},
    {0x1DC, 0x75}, {0x1DE, 0x41}, {0x1DF, 0x61}, {0x1E0, 0x41}, {0x1E1, 0x61}, {0x1E2, 0xC6},
    {0x1E3, 0xE6}, {0x1E6, 0x47}, {0x1E7, 0x67}, {0x1E8, 0x4B}, {0x1E9, 0x6B}, {0x1EA, 0x4F},
    {0x1EB, 0x6F}, {0x1EC, 0x4F}, {0x1ED, 0x6F}, {0x1EE, 0x1B7}, {0x1EF, 0x292}, {0x1F0, 0x6A},
    {0x1F4, 0x47}, {0x1F5, 0x67}, {0x1F8, 0x4E}, {0x1F9, 0x6E}, {0x1FA, 0x41}, {0x1FB, 0x61},
    {0x1FC, 0xC6}, {0x1FD, 0xE6}, {0x1FE, 0xD8}, {0x1FF, 0xF8}, {0x200, 0x41}, {0x201, 0x61},
    {0x202, 0x41}, {0x203, 0x61}, {0x204, 0x45}, {0x205, 0x65}, {0x206, 0x45}, {0x207, 0x65},
    {0x208, 0x49}, {0x209, 0x69}, {0x20A, 0x49}, {0x20B, 0x69}, {0x20C, 0x4F}, {0x20D, 0x6F},
    {0x20E, 0x4F}, {0x20F, 0x6F}, {0x210, 0x52}, {0x211, 0x72}, {0x212, 0x52}, {0x213, 0x72},
    {0x214, 0x55}, {0x215, 0x75}, {0x216, 0x55}, {0x217, 0x75}, {0x218, 0x53}, {0x219, 0x73},
    {0x21A, 0x54}, {0x21B, 0x74}, {0x21E, 0x48}, {0x21F, 0x68}, {0x226, 0x41}, {0x227, 0x61},
    {0x228, 0x45}, {0x229, 0x65}, {0x22A, 0x4F}, {0x22B, 0x6F}, {0x22C, 0x4F}, {0x22D, 0x6F},
    {0x22E, 0x4F}, {0x22F, 0x6F}, {0x230, 0x4F}, {0x231, 0x6F}, {0x232, 0x59}, {0x233, 0x79},
    {0x340, 0x300}, {0x341, 0x301}, {0x343, 0x313}, {0x344, 0x308}, {0x374, 0x2B9}, {0x37E, 0x3B},
    {0x385, 0xA8}, {0x386, 0x391}, {0x387, 0xB7}, {0x388, 0x395}, {0x389, 0x397}, {0x38A, 0x399},
    {0x38C, 0x39F}, {0x38E, 0x3A5}, {0x38F, 0x3A9}, {0x390, 0x3B9}, {0x3AA, 0x399}, {0x3AB, 0x3A5},
    {0x3AC, 0x3B1}, {0x3AD, 0x3B5}, {0x3AE, 0x3B7}, {0x3AF, 0x3B9}, {0x3B0, 0x3C5}, {0x3CA, 0x3B9},
    {0x3CB, 0x3C5}, {0x3CC, 0x3BF}, {0x3CD, 0x3C5}, {0x3CE, 0x3C9}, {0x3D3, 0x3D2}, {0x3D4, 0x3D2},
    {0x400, 0x415}, {0x401, 0x415}, {0x403, 0x413}, {0x407, 0x406}, {0x40C, 0x41A}, {0x40D, 0x418},
    {0x40E, 0x423}, {0x419, 0x418}, {0x439, 0x438}, {0x450, 0x435}, {0x451, 0x435}, {0x453, 0x433},
    {0x457, 0x456}, {0x45C, 0x43A}, {0x45D, 0x438}, {0x45E, 0x443}, {0x476, 0x474}, {0x477, 0x475},
    {0x4C1, 0x416}, {0x4C2, 0x436}, {0x4D0, 0x410}, {0x4D1, 0x430}, {0x4D2, 0x410}, {0x4D3, 0x430},
    {0x4D6, 0x415}, {0x4D7, 0x435}, {0x4DA, 0x4D8}, {0x4DB, 0x4D9}, {0x4DC, 0x416}, {0x4DD, 0x436},
    {0x4DE, 0x417}, {0x4DF, 0x437}, {0x4E2, 0x418}, {0x4E3, 0x438}, {0x4E4, 0x418}, {0x4E5, 0x438},
    {0x4E6, 0x41E}, {0x4E7, 0x43E}, {0x4EA, 0x4E8}, {0x4EB, 0x4E9}, {0x4EC, 0x42D}, {0x4ED, 0x44D},
    {0x4EE, 0x423}, {0x4EF, 0x443}, {0x4F0, 0x423}, {0x4F1, 0x443}, {0x4F2, 0x423}, {0x4F3, 0x443},
    {0x4F4, 0x427}, {0x4F5, 0x447}, {0x4F8, 0x42B}, {0x4F9, 0x44B}, {0x622, 0x627}, {0x623, 0x627},
    {0x624, 0x648}, {0x625, 0x627}, {0x626, 0x64A}, {0x6C0, 0x6D5}, {0x6C2, 0x6C1}, {0x6D3, 0x6D2},
    {0x929, 0x928}, {0x931, 0x930}, {0x934, 0x933}, {0x958, 0x915}, {0x959, 0x916}, {0x95A, 0x917},
    {0x95B, 0x91C}, {0x95C, 0x921}, {0x95D, 0x922}, {0x95E, 0x92B}, {0x95F, 0x92F}, {0x9CB, 0x9C7},
    {0x9CC, 0x9C7}, {0x9DC, 0x9A1}, {0x9DD, 0x9A2}, {0x9DF, 0x9AF}, {0xA33, 0xA32}, {0xA36, 0xA38},
    {0xA59, 0xA16}, {0xA5A, 0xA17}, {0xA5B, 0xA1C}, {0xA5E, 0xA2B}, {0xB48, 0xB47}, {0xB4B, 0xB47},
    {0xB4C, 0xB47}, {0xB5C, 0xB21}, {0xB5D, 0xB22}, {0xB94, 0xB92}, {0xBCA, 0xBC6}, {0xBCB, 0xBC7},
    {0xBCC, 0xBC6}, {0xC48, 0xC46}, {0xCC0, 0xCBF}, {0xCC7, 0xCC6}, {0xCC8, 0xCC6}, {0xCCA, 0xCC6},
    {0xCCB, 0xCC6}, {0xD4A, 0xD46}, {0xD4B, 0xD47}, {0xD4C, 0xD46}, {0xDDA, 0xDD9}, {0xDDC, 0xDD9},
    {0xDDD, 0xDD9}, {0xDDE, 0xDD9}, {0xF43, 0xF42}, {0xF4D, 0xF4C}, {0xF52, 0xF51}, {0xF57, 0xF56},
    {0xF5C, 0xF5B}, {0xF69, 0xF40}, {0xF73, 0xF71}, {0xF75, 0xF71}, {0xF76, 0xFB2}, {0xF78, 0xFB3},
    {0xF81, 0xF71}, {0xF93, 0xF92}, {0xF9D, 0xF9C}, {0xFA2, 0xFA1}, {0xFA7, 0xFA6}, {0xFAC, 0xFAB},
    {0xFB9, 0xF90}, {0x1026, 0x1025}, {0x1B06, 0x1B05}, {0x1B08, 0x1B07}, {0x1B0A, 0x1B09}, {0x1B0C, 0x1B0B},
    {0x1B0E, 0x1B0D}, {0x1B12, 0x1B11}, {0x1B3B, 0x1B3A}, {0x1B3D, 0x1B3C}, {0x1B40, 0x1B3E}, {0x1B41, 0x1B3F},
    {0x1B43, 0x1B42}, {0x1E00, 0x41}, {0x1E01, 0x61}, {0x1E02, 0x42}, {0x1E03, 0x62}, {0x1E04, 0x42},
    {0x1E05, 0x62}, {0x1E06, 0x42}, {0x1E07, 0x62}, {0x1E08, 0x43}, {0x1E09, 0x63}, {0x1E0A, 0x44},
    {0x1E0B, 0x64}, {0x1E0C, 0x44}, {0x1E0D, 0x64}, {0x1E0E, 0x44}, {0x1E0F, 0x64}, {0x1E10, 0x44},
    {0x1E11, 0x64}, {0x1E12, 0x44}, {0x1E13, 0x64}, {0x1E14, 0x45}, {0x1E15, 0x65}, {0x1E16, 0x45},
    {0x1E17, 0x65}, {0x1E18, 0x45}, {0x1E19, 0x65}, {0x1E1A, 0x45}, {0x1E1B, 0x65}, {0x1E1C, 0x45},
    {0x1E1D, 0x65}, {0x1E1E, 0x46}, {0x1E1F, 0x66}, {0x1E20, 0x47}, {0x1E21, 0x67}, {0x1E22, 0x48},
    {0x1E23, 0x68}, {0x1E24, 0x48}, {0x1E25, 0x68}, {0x1E26, 0x48}, {0x1E27, 0x68}, {0x1E28, 0x48},
    {0x1E29, 0x68}, {0x1E2A, 0x48}, {0x1E2B, 0x68}, {0x1E2C, 0x49}, {0x1E2D, 0x69}, {0x1E2E, 0x49},
    {0x1E2F, 0x69}, {0x1E30, 0x4B}, {0x1E31, 0x6B}, {0x1E32, 0x4B}, {0x1E33, 0x6B}, {0x1E34, 0x4B},
    {0x1E35, 0x6B}, {0x1E36, 0x4C}, {0x1E37, 0x6C}, {0x1E38, 0x4C}, {0x1E39, 0x6C}, {0x1E3A, 0x4C},
    {0x1E3B, 0x6C}, {0x1E3C, 0x4C}, {0x1E3D, 0x6C}, {0x1E3E, 0x4D}, {0x1E3F, 0x6D}, {0x1E40, 0x4D},
    {0x1E41, 0x6D}, {0x1E42, 0x4D}, {0x1E43, 0x6D}, {0x1E44, 0x4E}, {0x1E45, 0x6E}, {0x1E46, 0x4E},
    {0x1E47, 0x6E}, {0x1E48, 0x4E}, {0x1E49, 0x6E}, {0x1E4A, 0x4E}, {0x1E4B, 0x6E}, {0x1E4C, 0x4F},
    {0x1E4D, 0x6F}, {0x1E4E, 0x4F}, {0x1E4F, 0x6F}, {0x1E50, 0x4F}, {0x1E51, 0x6F}, {0x1E52, 0x4F},
    {0x1E53, 0x6F}, {0x1E54, 0x50}, {0x1E55, 0x70}, {0x1E56, 0x50}, {0x1E57, 0x70}, {0x1E58, 0x52},
    {0x1E59, 0x72}, {0x1E5A, 0x52}, {0x1E5B, 0x72}, {0x1E5C, 0x52}, {0x1E5D, 0x72}, {0x1E5E, 0x52},
    {0x1E5F, 0x72}, {0x1E60, 0x53}, {0x1E61, 0x73}, {0x1E62, 0x53}, {0x1E63, 0x73}, {0x1E64, 0x53},
    {0x1E65, 0x73}, {0x1E66, 0x53}, {0x1E67, 0x73}, {0x1E68, 0x53}, {0x1E69, 0x73}, {0x1E6A, 0x54},
    {0x1E6B, 0x74}, {0x1E6C, 0x54}, {0x1E6D, 0x74}, {0x1E6E, 0x54}, {0x1E6F, 0x74}, {0x1E70, 0x54},
    {0x1E71, 0x74}, {0x1E72, 0x55}, {0x1E73, 0x75}, {0x1E74, 0x55}, {0x1E75, 0x75}, {0x1E76, 0x55},
    {0x1E77, 0x75}, {0x1E78, 0x55}, {0x1E79, 0x75}, {0x1E7A, 0x55}, {0x1E7B, 0x75}, {0x1E7C, 0x56},
    {0x1E7D, 0x76}, {0x1E7E, 0x56}, {0x1E7F, 0x76}, {0x1E80, 0x57}, {0x1E81, 0x77}, {0x1E82, 0x57},
    {0x1E83, 0x77}, {0x1E84, 0x57}, {0x1E85, 0x77}, {0x1E86, 0x57}, {0x1E87, 0x77}, {0x1E88, 0x57},
    {0x1E89, 0x77}, {0x1E8A, 0x58}, {0x1E8B, 0x78}, {0x1E8C, 0x58}, {0x1E8D, 0x78}, {0x1E8E, 0x59},
    {0x1E8F, 0x79}, {0x1E90, 0x5A}, {0x1E91, 0x7A}, {0x1E92, 0x5A}, {0x1E93, 0x7A}, {0x1E94, 0x5A},
    {0x1E95, 0x7A}, {0x1E96, 0x68}, {0x1E97, 0x74}, {0x1E98, 0x77}, {0x1E99, 0x79}, {0x1E9B, 0x17F},
    {0x1EA0, 0x41}, {0x1EA1, 0x61}, {0x1EA2, 0x41}, {0x1EA3, 0x61}, {0x1EA4, 0x41}, {0x1EA5, 0x61},
    {0x1EA6, 0x41}, {0x1EA7, 0x61}, {0x1EA8, 0x41}, {0x1EA9, 0x61}, {0x1EAA, 0x41}, {0x1EAB, 0x61},
    {0x1EAC, 0x41}, {0x1EAD, 0x61}, {0x1EAE, 0x41}, {0x1EAF, 0x61}, {0x1EB0, 0x41}, {0x1EB1, 0x61},
    {0x1EB2, 0x41}, {0x1EB3, 0x61}, {0x1EB4, 0x41}, {0x1EB5, 0x61}, {0x1EB6, 0x41}, {0x1EB7, 0x61},
    {0x1EB8, 0x45}, {0x1EB9, 0x65}, {0x1EBA, 0x45}, {0x1EBB, 0x65}, {0x1EBC, 0x45}, {0x1EBD, 0x65},
    {0x1EBE, 0x45}, {0x1EBF, 0x65}, {0x1EC0, 0x45}, {0x1EC1, 0x65}, {0x1EC2, 0x45}, {0x1EC3, 0x65},
    {0x1EC4, 0x45}, {0x1EC5, 0x65}, {0x1EC6, 0x45}, {0x1EC7, 0x65}, {0x1EC8, 0x49}, {0x1EC9, 0x69},
    {0x1ECA, 0x49}, {0x1ECB, 0x69}, {0x1ECC, 0x4F}, {0x1ECD, 0x6F}, {0x1ECE, 0x4F}, {0x1ECF, 0x6F},
    {0x1ED0, 0x4F}, {0x1ED1, 0x6F}, {0x1ED2, 0x4F}, {0x1ED3, 0x6F}, {0x1ED4, 0x4F}, {0x1ED5, 0x6F},
    {0x1ED6, 0x4F}, {0x1ED7, 0x6F}, {0x1ED8, 0x4F}, {0x1ED9, 0x6F}, {0x1EDA, 0x4F}, {0x1EDB, 0x6F},
    {0x1EDC, 0x4F}, {0x1EDD, 0x6F}, {0x1EDE, 0x4F}, {0x1EDF, 0x6F}, {0x1EE0, 0x4F}, {0x1EE1, 0x6F},
    {0x1EE2, 0x4F}, {0x1EE3, 0x6F}, {0x1EE4, 0x55}, {0x1EE5, 0x75}, {0x1EE6, 0x55}, {0x1EE7, 0x75},
    {0x1EE8, 0x55}, {0x1EE9, 0x75}, {0x1EEA, 0x55}, {0x1EEB, 0x75}, {0x1EEC, 0x55}, {0x1EED, 0x75},
    {0x1EEE, 0x55}, {0x1EEF, 0x75}, {0x1EF0, 0x55}, {0x1EF1, 0x75}, {0x1EF2, 0x59}, {0x1EF3, 0x79},
    {0x1EF4, 0x59}, {0x1EF5, 0x79}, {0x1EF6, 0x59}, {0x1EF7, 0x79}, {0x1EF8, 0x59}, {0x1EF9, 0x79},
    {0x1F00, 0x3B1}, {0x1F01, 0x3B1}, {0x1F02, 0x3B1}, {0x1F03, 0x3B1}, {0x1F04, 0x3B1}, {0x1F05, 0x3B1},
    {0x1F06, 0x3B1}, {0x1F07, 0x3B1}, {0x1F08, 0x391}, {0x1F09, 0x391}, {0x1F0A, 0x391}, {0x1F0B, 0x391},
    {0x1F0C, 0x391}, {0x1F0D, 0x391}, {0x1F0E, 0x391}, {0x1F0F, 0x391}, {0x1F10, 0x3B5}, {0x1F11, 0x3B5},
    {0x1F12, 0x3B5}, {0x1F13, 0x3B5}, {0x1F14, 0x3B5}, {0x1F15, 0x3B5}, {0x1F18, 0x395}, {0x1F19, 0x395},
    {0x1F1A, 0x395}, {0x1F1B, 0x395}, {0x1F1C, 0x395}, {0x1F1D, 0x395}, {0x1F20, 0x3B7}, {0x1F21, 0x3B7},
    {0x1F22, 0x3B7}, {0x1F23, 0x3B7}, {0x1F24, 0x3B7}, {0x1F25, 0x3B7}, {0x1F26, 0x3B7}, {0x1F27, 0x3B7},
    {0x1F28, 0x397}, {0x1F29, 0x397}, {0x1F2A, 0x397}, {0x1F2B, 0x397}, {0x1F2C, 0x397}, {0x1F2D, 0x397},
    {0x1F2E, 0x397}, {0x1F2F, 0x397}, {0x1F30, 0x3B9}, {0x1F31, 0x3B9}, {0x1F32, 0x3B9}, {0x1F33, 0x3B9},
    {0x1F34, 0x3B9}, {0x1F35, 0x3B9}, {0x1F36, 0x3B9}, {0x1F37, 0x3B9}, {0x1F38, 0x399}, {0x1F39, 0x399},
    {0x1F3A, 0x399}, {0x1F3B, 0x399}, {0x1F3C, 0x399}, {0x1F3D, 0x399}, {0x1F3E, 0x399}, {0x1F3F, 0x399},
    {0x1F40, 0x3BF}, {0x1F41, 0x3BF}, {0x1F42, 0x3BF}, {0x1F43, 0x3BF}, {0x1F44, 0x3BF}, {0x1F45, 0x3BF},
    {0x1F48, 0x39F}, {0x1F49, 0x39F}, {0x1F4A, 0x39F}, {0x1F4B, 0x39F}, {0x1F4C, 0x39F}, {0x1F4D, 0x39F},
    {0x1F50, 0x3C5}, {0x1F51, 0x3C5}, {0x1F52, 0x3C5}, {0x1F53, 0x3C5}, {0x1F54, 0x3C5}, {0x1F55, 0x3C5},
    {0x1F56, 0x3C5}, {0x1F57, 0x3C5}, {0x1F59, 0x3A5}, {0x1F5B, 0x3A5}, {0x1F5D, 0x3A5}, {0x1F5F, 0x3A5},
    {0x1F60, 0x3C9}, {0x1F61, 0x3C9}, {0x1F62, 0x3C9}, {0x1F63, 0x3C9}, {0x1F64, 0x3C9}, {0x1F65, 0x3C9},
    {0x1F66, 0x3C9}, {0x1F67, 0x3C9}, {0x1F68, 0x3A9}, {0x1F69, 0x3A9}, {0x1F6A, 0x3A9}, {0x1F6B, 0x3A9},
    {0x1F6C, 0x3A9}, {0x1F6D, 0x3A9}, {0x1F6E, 0x3A9}, {0x1F6F, 0x3A9}, {0x1F70, 0x3B1}, {0x1F71, 0x3B1},
    {0x1F72, 0x3B5}, {0x1F73, 0x3B5}, {0x1F74, 0x3B7}, {0x1F75, 0x3B7}, {0x1F76, 0x3B9}, {0x1F77, 0x3B9},
    {0x1F78, 0x3BF}, {0x1F79, 0x3BF}, {0x1F7A, 0x3C5}, {0x1F7B, 0x3C5}, {0x1F7C, 0x3C9}, {0x1F7D, 0x3C9},
    {0x1F80, 0x3B1}, {0x1F81, 0x3B1}, {0x1F82, 0x3B1}, {0x1F83, 0x3B1}, {0x1F84, 0x3B1}, {0x1F85, 0x3B1},
    {0x1F86, 0x3B1}, {0x1F87, 0x3B1}, {0x1F88, 0x391}, {0x1F89, 0x391}, {0x1F8A, 0x391}, {0x1F8B, 0x391},
    {0x1F8C, 0x391}, {0x1F8D, 0x391}, {0x1F8E, 0x391}, {0x1F8F, 0x391}, {0x1F90, 0x3B7}, {0x1F91, 0x3B7},
    {0x1F92, 0x3B7}, {0x1F93, 0x3B7}, {0x1F94, 0x3B7}, {0x1F95, 0x3B7}, {0x1F96, 0x3B7}, {0x1F97, 0x3B7},
    {0x1F98, 0x397}, {0x1F99, 0x397}, {0x1F9A, 0x397}, {0x1F9B, 0x397}, {0x1F9C, 0x397}, {0x1F9D, 0x397},
    {0x1F9E, 0x397}, {0x1F9F, 0x397}, {0x1FA0, 0x3C9}, {0x1FA1, 0x3C9}, {0x1FA2, 0x3C9}, {0x1FA3, 0x3C9},
    {0x1FA4, 0x3C9}, {0x1FA5, 0x3C9}, {0x1FA6, 0x3C9}, {0x1FA7, 0x3C9}, {0x1FA8, 0x3A9}, {0x1FA9, 0x3A9},
    {0x1FAA, 0x3A9}, {0x1FAB, 0x3A9}, {0x1FAC, 0x3A9}, {0x1FAD, 0x3A9}, {0x1FAE, 0x3A9}, {0x1FAF, 0x3A9},
    {0x1FB0, 0x3B1}, {0x1FB1, 0x3B1}, {0x1FB2, 0x3B1}, {0x1FB3, 0x3B1}, {0x1FB4, 0x3B1}, {0x1FB6, 0x3B1},
    {0x1FB7, 0x3B1}, {0x1FB8, 0x391}, {0x1FB9, 0x391}, {0x1FBA, 0x391}, {0x1FBB, 0x391}, {0x1FBC, 0x391},
    {0x1FBE, 0x3B9}, {0x1FC1, 0xA8}, {0x1FC2, 0x3B7}, {0x1FC3, 0x3B7}, {0x1FC4, 0x3B7}, {0x1FC6, 0x3B7},
    {0x1FC7, 0x3B7}, {0x1FC8, 0x395}, {0x1FC9, 0x395}, {0x1FCA, 0x397}, {0x1FCB, 0x397}, {0x1FCC, 0x397},
    {0x1FCD, 0x1FBF}, {0x1FCE, 0x1FBF}, {0x1FCF, 0x1FBF}, {0x1FD0, 0x3B9}, {0x1FD1, 0x3B9}, {0x1FD2, 0x3B9},
    {0x1FD3, 0x3B9}, {0x1FD6, 0x3B9}, {0x1FD7, 0x3B9}, {0x1FD8, 0x399}, {0x1FD9, 0x399}, {0x1FDA, 0x399},
    {0x1FDB, 0x399}, {0x1FDD, 0x1FFE}, {0x1FDE, 0x1FFE}, {0x1FDF, 0x1FFE}, {0x1FE0, 0x3C5}, {0x1FE1, 0x3C5},
    {0x1FE2, 0x3C5}, {0x1FE3, 0x3C5}, {0x1FE4, 0x3C1}, {0x1FE5, 0x3C1}, {0x1FE6, 0x3C5}, {0x1FE7, 0x3C5},
    {0x1FE8, 0x3A5}, {0x1FE9, 0x3A5}, {0x1FEA, 0x3A5}, {0x1FEB, 0x3A5}, {0x1FEC, 0x3A1}, {0x1FED, 0xA8},
    {0x1FEE, 0xA8}, {0x1FEF, 0x60}, {0x1FF2, 0x3C9}, {0x1FF3, 0x3C9}, {0x1FF4, 0x3C9}, {0x1FF6, 0x3C9},
    {0x1FF7, 0x3C9}, {0x1FF8, 0x39F}, {0x1FF9, 0x39F}, {0x1FFA, 0x3A9}, {0x1FFB, 0x3A9}, {0x1FFC, 0x3A9},
    {0x1FFD, 0xB4}, {0x2000, 0x2002}, {0x2001, 0x2003}, {0x2126, 0x3A9}, {0x212A, 0x4B}, {0x212B, 0x41},
    {0x219A, 0x2190}, {0x219B, 0x2192}, {0x21AE, 0x2194}, {0x21CD, 0x21D0}, {0x21CE, 0x21D4}, {0x21CF, 0x21D2},
    {0x2204, 0x2203}, {0x2209, 0x2208}, {0x220C, 0x220B}, {0x2224, 0x2223}, {0x2226, 0x2225}, {0x2241, 0x223C},
    {0x2244, 0x2243}, {0x2247, 0x2245}, {0x2249, 0x2248}, {0x2260, 0x3D}, {0x2262, 0x2261}, {0x226D, 0x224D},
    {0x226E, 0x3C}, {0x226F, 0x3E}, {0x2270, 0x2264}, {0x2271, 0x2265}, {0x2274, 0x2272}, {0x2275, 0x2273},
    {0x2278, 0x2276}, {0x2279, 0x2277}, {0x2280, 0x227A}, {0x2281, 0x227B}, {0x2284, 0x2282}, {0x2285, 0x2283},
    {0x2288, 0x2286}, {0x2289, 0x2287}, {0x22AC, 0x22A2}, {0x22AD, 0x22A8}, {0x22AE, 0x22A9}, {0x22AF, 0x22AB},
    {0x22E0, 0x227C}, {0x22E1, 0x227D}, {0x22E2, 0x2291}, {0x22E3, 0x2292}, {0x22EA, 0x22B2}, {0x22EB, 0x22B3},
    {0x22EC, 0x22B4}, {0x22ED, 0x22B5}, {0x2329, 0x3008}, {0x232A, 0x3009}, {0x2ADC, 0x2ADD}, {0x304C, 0x304B},
    {0x304E, 0x304D}, {0x3050, 0x304F}, {0x3052, 0x3051}, {0x3054, 0x3053}, {0x3056, 0x3055}, {0x3058, 0x3057},
    {0x305A, 0x3059}, {0x305C, 0x305B}, {0x305E, 0x305D}, {0x3060, 0x305F}, {0x3062, 0x3061}, {0x3065, 0x3064},
    {0x3067, 0x3066}, {0x3069, 0x3068}, {0x3070, 0x306F}, {0x3071, 0x306F}, {0x3073, 0x3072}, {0x3074, 0x3072},
    {0x3076, 0x3075}, {0x3077, 0x3075}, {0x3079, 0x3078}, {0x307A, 0x3078}, {0x307C, 0x307B}, {0x307D, 0x307B},
    {0x3094, 0x3046}, {0x309E, 0x309D}, {0x30AC, 0x30AB}, {0x30AE, 0x30AD}, {0x30B0, 0x30AF}, {0x30B2, 0x30B1},
    {0x30B4, 0x30B3}, {0x30B6, 0x30B5}, {0x30B8, 0x30B7}, {0x30BA, 0x30B9}, {0x30BC, 0x30BB}, {0x30BE, 0x30BD},
    {0x30C0, 0x30BF}, {0x30C2, 0x30C1}, {0x30C5, 0x30C4}, {0x30C7, 0x30C6}, {0x30C9, 0x30C8}, {0x30D0, 0x30CF},
    {0x30D1, 0x30CF}, {0x30D3, 0x30D2}, {0x30D4, 0x30D2}, {0x30D6, 0x30D5}, {0x30D7, 0x30D5}, {0x30D9, 0x30D8},
    {0x30DA, 0x30D8}, {0x30DC, 0x30DB}, {0x30DD, 0x30DB}, {0x30F4, 0x30A6}, {0x30F7, 0x30EF}, {0x30F8, 0x30F0},
    {0x30F9, 0x30F1}, {0x30FA, 0x30F2}, {0x30FE, 0x30FD}, {0xF900, 0x8C48}, {0xF901, 0x66F4}, {0xF902, 0x8ECA},
    {0xF903, 0x8CC8}, {0xF904, 0x6ED1}, {0xF905, 0x4E32}, {0xF906, 0x53E5}, {0xF907, 0x9F9C}, {0xF908, 0x9F9C},
    {0xF909, 0x5951}, {0xF90A, 0x91D1}, {0xF90B, 0x5587}, {0xF90C, 0x5948}, {0xF90D, 0x61F6}, {0xF90E, 0x7669},
    {0xF90F, 0x7F85}, {0xF910, 0x863F}, {0xF911, 0x87BA}, {0xF912, 0x88F8}, {0xF913, 0x908F}, {0xF914, 0x6A02},
    {0xF915, 0x6D1B}, {0xF916, 0x70D9}, {0xF917, 0x73DE}, {0xF918, 0x843D}, {0xF919, 0x916A}, {0xF91A, 0x99F1},
    {0xF91B, 0x4E82}, {0xF91C, 0x5375}, {0xF91D, 0x6B04}, {0xF91E, 0x721B}, {0xF91F, 0x862D}, {0xF920, 0x9E1E},
    {0xF921, 0x5D50}, {0xF922, 0x6FEB}, {0xF923, 0x85CD}, {0xF924, 0x8964}, {0xF925, 0x62C9}, {0xF926, 0x81D8},
    {0xF927, 0x881F}, {0xF928, 0x5ECA}, {0xF929, 0x6717}, {0xF92A, 0x6D6A}, {0xF92B, 0x72FC}, {0xF92C, 0x90CE},
    {0xF92D, 0x4F86}, {0xF92E, 0x51B7}, {0xF92F, 0x52DE}, {0xF930, 0x64C4}, {0xF931, 0x6AD3}, {0xF932, 0x7210},
    {0xF933, 0x76E7}, {0xF934, 0x8001}, {0xF935, 0x8606}, {0xF936, 0x865C}, {0xF937, 0x8DEF}, {0xF938, 0x9732},
    {0xF939, 0x9B6F}, {0xF93A, 0x9DFA}, {0xF93B, 0x788C}, {0xF93C, 0x797F}, {0xF93D, 0x7DA0}, {0xF93E, 0x83C9},
    {0xF93F, 0x9304}, {0xF940, 0x9E7F}, {0xF941, 0x8AD6}, {0xF942, 0x58DF}, {0xF943, 0x5F04}, {0xF944, 0x7C60},
    {0xF945, 0x807E}, {0xF946, 0x7262}, {0xF947, 0x78CA}, {0xF948, 0x8CC2}, {0xF949, 0x96F7}, {0xF94A, 0x58D8},
    {0xF94B, 0x5C62}, {0xF94C, 0x6A13}, {0xF94D, 0x6DDA}, {0xF94E, 0x6F0F}, {0xF94F, 0x7D2F}, {0xF950, 0x7E37},
    {0xF951, 0x964B}, {0xF952, 0x52D2}, {0xF953, 0x808B}, {0xF954, 0x51DC}, {0xF955, 0x51CC}, {0xF956, 0x7A1C},
    {0xF957, 0x7DBE}, {0xF958, 0x83F1}, {0xF959, 0x9675}, {0xF95A, 0x8B80}, {0xF95B, 0x62CF}, {0xF95C, 0x6A02},
    {0xF95D, 0x8AFE}, {0xF95E, 0x4E39}, {0xF95F, 0x5BE7}, {0xF960, 0x6012}, {0xF961, 0x7387}, {0xF962, 0x7570},
    {0xF963, 0x5317}, {0xF964, 0x78FB}, {0xF965, 0x4FBF}, {0xF966, 0x5FA9}, {0xF967, 0x4E0D}, {0xF968, 0x6CCC},
    {0xF969, 0x6578}, {0xF96A, 0x7D22}, {0xF96B, 0x53C3}, {0xF96C, 0x585E}, {0xF96D, 0x7701}, {0xF96E, 0x8449},
    {0xF96F, 0x8AAA}, {0xF970, 0x6BBA}, {0xF971, 0x8FB0}, {0xF972, 0x6C88}, {0xF973, 0x62FE}, {0xF974, 0x82E5},
    {0xF975, 0x63A0}, {0xF976, 0x7565}, {0xF977, 0x4EAE}, {0xF978, 0x5169}, {0xF979, 0x51C9}, {0xF97A, 0x6881},
    {0xF97B, 0x7CE7}, {0xF97C, 0x826F}, {0xF97D, 0x8AD2}, {0xF97E, 0x91CF}, {0xF97F, 0x52F5}, {0xF980, 0x5442},
    {0xF981, 0x5973}, {0xF982, 0x5EEC}, {0xF983, 0x65C5}, {0xF984, 0x6FFE}, {0xF985, 0x792A}, {0xF986, 0x95AD},
    {0xF987, 0x9A6A}, {0xF988, 0x9E97}, {0xF989, 0x9ECE}, {0xF98A, 0x529B}, {0xF98B, 0x66C6}, {0xF98C, 0x6B77},
    {0xF98D, 0x8F62}, {0xF98E, 0x5E74}, {0xF98F, 0x6190}, {0xF990, 0x6200}, {0xF991, 0x649A}, {0xF992, 0x6F23},
    {0xF993, 0x7149}, {0xF994, 0x7489}, {0xF995, 0x79CA}, {0xF996, 0x7DF4}, {0xF997, 0x806F}, {0xF998, 0x8F26},
    {0xF999, 0x84EE}, {0xF99A, 0x9023}, {0xF99B, 0x934A}, {0xF99C, 0x5217}, {0xF99D, 0x52A3}, {0xF99E, 0x54BD},
    {0xF99F, 0x70C8}, {0xF9A0, 0x88C2}, {0xF9A1, 0x8AAA}, {0xF9A2, 0x5EC9}, {0xF9A3, 0x5FF5}, {0xF9A4, 0x637B},
    {0xF9A5, 0x6BAE}, {0xF9A6, 0x7C3E}, {0xF9A7, 0x7375}, {0xF9A8, 0x4EE4}, {0xF9A9, 0x56F9}, {0xF9AA, 0x5BE7},
    {0xF9AB, 0x5DBA}, {0xF9AC, 0x601C}, {0xF9AD, 0x73B2}, {0xF9AE, 0x7469}, {0xF9AF, 0x7F9A}, {0xF9B0, 0x8046},
    {0xF9B1, 0x9234}, {0xF9B2, 0x96F6}, {0xF9B3, 0x9748}, {0xF9B4, 0x9818}, {0xF9B5, 0x4F8B}, {0xF9B6, 0x79AE},
    {0xF9B7, 0x91B4}, {0xF9B8, 0x96B8}, {0xF9B9, 0x60E1}, {0xF9BA, 0x4E86}, {0xF9BB, 0x50DA}, {0xF9BC, 0x5BEE},
    {0xF9BD, 0x5C3F}, {0xF9BE, 0x6599}, {0xF9BF, 0x6A02}, {0xF9C0, 0x71CE}, {0xF9C1, 0x7642}, {0xF9C2, 0x84FC},
    {0xF9C3, 0x907C}, {0xF9C4, 0x9F8D}, {0xF9C5, 0x6688}, {0xF9C6, 0x962E}, {0xF9C7, 0x5289}, {0xF9C8, 0x677B},
    {0xF9C9, 0x67F3}, {0xF9CA, 0x6D41}, {0xF9CB, 0x6E9C}, {0xF9CC, 0x7409}, {0xF9CD, 0x7559}, {0xF9CE, 0x786B},
    {0xF9CF, 0x7D10}, {0xF9D0, 0x985E}, {0xF9D1, 0x516D}, {0xF9D2, 0x622E}, {0xF9D3, 0x9678}, {0xF9D4, 0x502B},
    {0xF9D5, 0x5D19}, {0xF9D6, 0x6DEA}, {0xF9D7, 0x8F2A}, {0xF9D8, 0x5F8B}, {0xF9D9, 0x6144}, {0xF9DA, 0x6817},
    {0xF9DB, 0x7387}, {0xF9DC, 0x9686}, {0xF9DD, 0x5229}, {0xF9DE, 0x540F}, {0xF9DF, 0x5C65}, {0xF9E0, 0x6613},
    {0xF9E1, 0x674E}, {0xF9E2, 0x68A8}, {0xF9E3, 0x6CE5}, {0xF9E4, 0x7406}, {0xF9E5, 0x75E2}, {0xF9E6, 0x7F79},
    {0xF9E7, 0x88CF}, {0xF9E8, 0x88E1}, {0xF9E9, 0x91CC}, {0xF9EA, 0x96E2}, {0xF9EB, 0x533F}, {0xF9EC, 0x6EBA},
    {0xF9ED, 0x541D}, {0xF9EE, 0x71D0}, {0xF9EF, 0x7498}, {0xF9F0, 0x85FA}, {0xF9F1, 0x96A3}, {0xF9F2, 0x9C57},
    {0xF9F3, 0x9E9F}, {0xF9F4, 0x6797}, {0xF9F5, 0x6DCB}, {0xF9F6, 0x81E8}, {0xF9F7, 0x7ACB}, {0xF9F8, 0x7B20},
    {0xF9F9, 0x7C92}, {0xF9FA, 0x72C0}, {0xF9FB, 0x7099}, {0xF9FC, 0x8B58}, {0xF9FD, 0x4EC0}, {0xF9FE, 0x8336},
    {0xF9FF, 0x523A}, {0xFA00, 0x5207}, {0xFA01, 0x5EA6}, {0xFA02, 0x62D3}, {0xFA03, 0x7CD6}, {0xFA04, 0x5B85},
    {0xFA05, 0x6D1E}, {0xFA06, 0x66B4}, {0xFA07, 0x8F3B}, {0xFA08, 0x884C}, {0xFA09, 0x964D}, {0xFA0A, 0x898B},
    {0xFA0B, 0x5ED3}, {0xFA0C, 0x5140}, {0xFA0D, 0x55C0}, {0xFA10, 0x585A}, {0xFA12, 0x6674}, {0xFA15, 0x51DE},
    {0xFA16, 0x732A}, {0xFA17, 0x76CA}, {0xFA18, 0x793C}, {0xFA19, 0x795E}, {0xFA1A, 0x7965}, {0xFA1B, 0x798F},
    {0xFA1C, 0x9756}, {0xFA1D, 0x7CBE}, {0xFA1E, 0x7FBD}, {0xFA20, 0x8612}, {0xFA22, 0x8AF8}, {0xFA25, 0x9038},
    {0xFA26, 0x90FD}, {0xFA2A, 0x98EF}, {0xFA2B, 0x98FC}, {0xFA2C, 0x9928}, {0xFA2D, 0x9DB4}, {0xFA2E, 0x90DE},
    {0xFA2F, 0x96B7}, {0xFA30, 0x4FAE}, {0xFA31, 0x50E7}, {0xFA32, 0x514D}, {0xFA33, 0x52C9}, {0xFA34, 0x52E4},
    {0xFA35, 0x5351}, {0xFA36, 0x559D}, {0xFA37, 0x5606}, {0xFA38, 0x5668}, {0xFA39, 0x5840}, {0xFA3A, 0x58A8},
    {0xFA3B, 0x5C64}, {0xFA3C, 0x5C6E}, {0xFA3D, 0x6094}, {0xFA3E, 0x6168}, {0xFA3F, 0x618E}, {0xFA40, 0x61F2},
    {0xFA41, 0x654F}, {0xFA42, 0x65E2}, {0xFA43, 0x6691}, {0xFA44, 0x6885}, {0xFA45, 0x6D77}, {0xFA46, 0x6E1A},
    {0xFA47, 0x6F22}, {0xFA48, 0x716E}, {0xFA49, 0x722B}, {0xFA4A, 0x7422}, {0xFA4B, 0x7891}, {0xFA4C, 0x793E},
    {0xFA4D, 0x7949}, {0xFA4E, 0x7948}, {0xFA4F, 0x7950}, {0xFA50, 0x7956}, {0xFA51, 0x795D}, {0xFA52, 0x798D},
    {0xFA53, 0x798E}, {0xFA54, 0x7A40}, {0xFA55, 0x7A81}, {0xFA56, 0x7BC0}, {0xFA57, 0x7DF4}, {0xFA58, 0x7E09},
    {0xFA59, 0x7E41}, {0xFA5A, 0x7F72}, {0xFA5B, 0x8005}, {0xFA5C, 0x81ED}, {0xFA5D, 0x8279}, {0xFA5E, 0x8279},
    {0xFA5F, 0x8457}, {0xFA60, 0x8910}, {0xFA61, 0x8996}, {0xFA62, 0x8B01}, {0xFA63, 0x8B39}, {0xFA64, 0x8CD3},
    {0xFA65, 0x8D08}, {0xFA66, 0x8FB6}, {0xFA67, 0x9038}, {0xFA68, 0x96E3}, {0xFA69, 0x97FF}, {0xFA6A, 0x983B},
    {0xFA6B, 0x6075}, {0xFA6C, 0x242EE}, {0xFA6D, 0x8218}, {0xFA70, 0x4E26}, {0xFA71, 0x51B5}, {0xFA72, 0x5168},
    {0xFA73, 0x4F80}, {0xFA74, 0x5145}, {0xFA75, 0x5180}, {0xFA76, 0x52C7}, {0xFA77, 0x52FA}, {0xFA78, 0x559D},
    {0xFA79, 0x5555}, {0xFA7A, 0x5599}, {0xFA7B, 0x55E2}, {0xFA7C, 0x585A}, {0xFA7D, 0x58B3}, {0xFA7E, 0x5944},
    {0xFA7F, 0x5954}, {0xFA80, 0x5A62}, {0xFA81, 0x5B28}, {0xFA82, 0x5ED2}, {0xFA83, 0x5ED9}, {0xFA84, 0x5F69},
    {0xFA85, 0x5FAD}, {0xFA86, 0x60D8}, {0xFA87, 0x614E}, {0xFA88, 0x6108}, {0xFA89, 0x618E}, {0xFA8A, 0x6160},
    {0xFA8B, 0x61F2}, {0xFA8C, 0x6234}, {0xFA8D, 0x63C4}, {0xFA8E, 0x641C}, {0xFA8F, 0x6452}, {0xFA90, 0x6556},
    {0xFA91, 0x6674}, {0xFA92, 0x6717}, {0xFA93, 0x671B}, {0xFA94, 0x6756}, {0xFA95, 0x6B79}, {0xFA96, 0x6BBA},
    {0xFA97, 0x6D41}, {0xFA98, 0x6EDB}, {0xFA99, 0x6ECB}, {0xFA9A, 0x6F22}, {0xFA9B, 0x701E}, {0xFA9C, 0x716E},
    {0xFA9D, 0x77A7}, {0xFA9E, 0x7235}, {0xFA9F, 0x72AF}, {0xFAA0, 0x732A}, {0xFAA1, 0x7471}, {0xFAA2, 0x7506},
    {0xFAA3, 0x753B}, {0xFAA4, 0x761D}, {0xFAA5, 0x761F}, {0xFAA6, 0x76CA}, {0xFAA7, 0x76DB}, {0xFAA8, 0x76F4},
    {0xFAA9, 0x774A}, {0xFAAA, 0x7740}, {0xFAAB, 0x78CC}, {0xFAAC, 0x7AB1}, {0xFAAD, 0x7BC0}, {0xFAAE, 0x7C7B},
    {0xFAAF, 0x7D5B}, {0xFAB0, 0x7DF4}, {0xFAB1, 0x7F3E}, {0xFAB2, 0x8005}, {0xFAB3, 0x8352}, {0xFAB4, 0x83EF},
    {0xFAB5, 0x8779}, {0xFAB6, 0x8941}, {0xFAB7, 0x8986}, {0xFAB8, 0x8996}, {0xFAB9, 0x8ABF}, {0xFABA, 0x8AF8},
    {0xFABB, 0x8ACB}, {0xFABC, 0x8B01}, {0xFABD, 0x8AFE}, {0xFABE, 0x8AED}, {0xFABF, 0x8B39}, {0xFAC0, 0x8B8A},
    {0xFAC1, 0x8D08}, {0xFAC2, 0x8F38}, {0xFAC3, 0x9072}, {0xFAC4, 0x9199}, {0xFAC5, 0x9276}, {0xFAC6, 0x967C},
    {0xFAC7, 0x96E3}, {0xFAC8, 0x9756}, {0xFAC9, 0x97DB}, {0xFACA, 0x97FF}, {0xFACB, 0x980B}, {0xFACC, 0x983B},
    {0xFACD, 0x9B12}, {0xFACE, 0x9F9C}, {0xFACF, 0x2284A}, {0xFAD0, 0x22844}, {0xFAD1, 0x233D5}, {0xFAD2, 0x3B9D},
    {0xFAD3, 0x4018}, {0xFAD4, 0x4039}, {0xFAD5, 0x25249}, {0xFAD6, 0x25CD0}, {0xFAD7, 0x27ED3}, {0xFAD8, 0x9F43},
    {0xFAD9, 0x9F8E}, {0xFB1D, 0x5D9}, {0xFB1F, 0x5F2}, {0xFB2A, 0x5E9}, {0xFB2B, 0x5E9}, {0xFB2C, 0x5E9},
    {0xFB2D, 0x5E9}, {0xFB2E, 0x5D0}, {0xFB2F, 0x5D0}, {0xFB30, 0x5D0}, {0xFB31, 0x5D1}, {0xFB32, 0x5D2},
    {0xFB33, 0x5D3}, {0xFB34, 0x5D4}, {0xFB35, 0x5D5}, {0xFB36, 0x5D6}, {0xFB38, 0x5D8}, {0xFB39, 0x5D9},
    {0xFB3A, 0x5DA}, {0xFB3B, 0x5DB}, {0xFB3C, 0x5DC}, {0xFB3E, 0x5DE}, {0xFB40, 0x5E0}, {0xFB41, 0x5E1},
    {0xFB43, 0x5E3}, {0xFB44, 0x5E4}, {0xFB46, 0x5E6}, {0xFB47, 0x5E7}, {0xFB48, 0x5E8}, {0xFB49, 0x5E9},
    {0xFB4A, 0x5EA}, {0xFB4B, 0x5D5}, {0xFB4C, 0x5D1}, {0xFB4D, 0x5DB}, {0xFB4E, 0x5E4}, {0x1109A, 0x11099},
    {0x1109C, 0x1109B}, {0x110AB, 0x110A5}, {0x1112E, 0x11131}, {0x1112F, 0x11132}, {0x1134B, 0x11347}, {0x1134C, 0x11347},
    {0x114BB, 0x114B9}, {0x114BC, 0x114B9}, {0x114BE, 0x114B9}, {0x115BA, 0x115B8}, {0x115BB, 0x115B9}, {0x11938, 0x11935},
    {0x1D15E, 0x1D157}, {0x1D15F, 0x1D158}, {0x1D160, 0x1D158}, {0x1D161, 0x1D158}, {0x1D162, 0x1D158}, {0x1D163, 0x1D158},
    {0x1D164, 0x1D158}, {0x1D1BB, 0x1D1B9}, {0x1D1BC, 0x1D1BA}, {0x1D1BD, 0x1D1B9}, {0x1D1BE, 0x1D1BA}, {0x1D1BF, 0x1D1B9},
    {0x1D1C0, 0x1D1BA}, {0x2F800, 0x4E3D}, {0x2F801, 0x4E38}, {0x2F802, 0x4E41}, {0x2F803, 0x20122}, {0x2F804, 0x4F60},
    {0x2F805, 0x4FAE}, {0x2F806, 0x4FBB}, {0x2F807, 0x5002}, {0x2F808, 0x507A}, {0x2F809, 0x5099}, {0x2F80A, 0x50E7},
    {0x2F80B, 0x50CF}, {0x2F80C, 0x349E}, {0x2F80D, 0x2063A}, {0x2F80E, 0x514D}, {0x2F80F, 0x5154}, {0x2F810, 0x5164},
    {0x2F811, 0x5177}, {0x2F812, 0x2051C}, {0x2F813, 0x34B9}, {0x2F814, 0x5167}, {0x2F815, 0x518D}, {0x2F816, 0x2054B},
    {0x2F817, 0x5197}, {0x2F818, 0x51A4}, {0x2F819, 0x4ECC}, {0x2F81A, 0x51AC}, {0x2F81B, 0x51B5}, {0x2F81C, 0x291DF},
    {0x2F81D, 0x51F5}, {0x2F81E, 0x5203}, {0x2F81F, 0x34DF}, {0x2F820, 0x523B}, {0x2F821, 0x5246}, {0x2F822, 0x5272},
    {0x2F823, 0x5277}, {0x2F824, 0x3515}, {0x2F825, 0x52C7}, {0x2F826, 0x52C9}, {0x2F827, 0x52E4}, {0x2F828, 0x52FA},
    {0x2F829, 0x5305}, {0x2F82A, 0x5306}, {0x2F82B, 0x5317}, {0x2F82C, 0x5349}, {0x2F82D, 0x5351}, {0x2F82E, 0x535A},
    {0x2F82F, 0x5373}, {0x2F830, 0x537D}, {0x2F831, 0x537F}, {0x2F832, 0x537F}, {0x2F833, 0x537F}, {0x2F834, 0x20A2C},
    {0x2F835, 0x7070}, {0x2F836, 0x53CA}, {0x2F837, 0x53DF}, {0x2F838, 0x20B63}, {0x2F839, 0x53EB}, {0x2F83A, 0x53F1},
    {0x2F83B, 0x5406}, {0x2F83C, 0x549E}, {0x2F83D, 0x5438}, {0x2F83E, 0x5448}, {0x2F83F, 0x5468}, {0x2F840, 0x54A2},
    {0x2F841, 0x54F6}, {0x2F842, 0x5510}, {0x2F843, 0x5553}, {0x2F844, 0x5563}, {0x2F845, 0x5584}, {0x2F846, 0x5584},
    {0x2F847, 0x5599}, {0x2F848, 0x55AB}, {0x2F849, 0x55B3}, {0x2F84A, 0x55C2}, {0x2F84B, 0x5716}, {0x2F84C, 0x5606},
    {0x2F84D, 0x5717}, {0x2F84E, 0x5651}, {0x2F84F, 0x5674}, {0x2F850, 0x5207}, {0x2F851, 0x58EE}, {0x2F852, 0x57CE},
    {0x2F853, 0x57F4}, {0x2F854, 0x580D}, {0x2F855, 0x578B}, {0x2F856, 0x5832}, {0x2F857, 0x5831}, {0x2F858, 0x58AC},
    {0x2F859, 0x214E4}, {0x2F85A, 0x58F2}, {0x2F85B, 0x58F7}, {0x2F85C, 0x5906}, {0x2F85D, 0x591A}, {0x2F85E, 0x5922},
    {0x2F85F, 0x5962}, {0x2F860, 0x216A8}, {0x2F861, 0x216EA}, {0x2F862, 0x59EC}, {0x2F863, 0x5A1B}, {0x2F864, 0x5A27},
    {0x2F865, 0x59D8}, {0x2F866, 0x5A66}, {0x2F867, 0x36EE}, {0x2F868, 0x36FC}, {0x2F869, 0x5B08}, {0x2F86A, 0x5B3E},
    {0x2F86B, 0x5B3E}, {0x2F86C, 0x219C8}, {0x2F86D, 0x5BC3}, {0x2F86E, 0x5BD8}, {0x2F86F, 0x5BE7}, {0x2F870, 0x5BF3},
    {0x2F871, 0x21B18}, {0x2F872, 0x5BFF}, {0x2F873, 0x5C06}, {0x2F874, 0x5F53}, {0x2F875, 0x5C22}, {0x2F876, 0x3781},
    {0x2F877, 0x5C60}, {0x2F878, 0x5C6E}, {0x2F879, 0x5CC0}, {0x2F87A, 0x5C8D}, {0x2F87B, 0x21DE4}, {0x2F87C, 0x5D43},
    {0x2F87D, 0x21DE6}, {0x2F87E, 0x5D6E}, {0x2F87F, 0x5D6B}, {0x2F880, 0x5D7C}, {0x2F881, 0x5DE1}, {0x2F882, 0x5DE2},
    {0x2F883, 0x382F}, {0x2F884, 0x5DFD}, {0x2F885, 0x5E28}, {0x2F886, 0x5E3D}, {0x2F887, 0x5E69}, {0x2F888, 0x3862},
    {0x2F889, 0x22183}, {0x2F88A, 0x387C}, {0x2F88B, 0x5EB0}, {0x2F88C, 0x5EB3}, {0x2F88D, 0x5EB6}, {0x2F88E, 0x5ECA},
    {0x2F88F, 0x2A392}, {0x2F890, 0x5EFE}, {0x2F891, 0x22331}, {0x2F892, 0x22331}, {0x2F893, 0x8201}, {0x2F894, 0x5F22},
    {0x2F895, 0x5F22}, {0x2F896, 0x38C7}, {0x2F897, 0x232B8}, {0x2F898, 0x261DA}, {0x2F899, 0x5F62}, {0x2F89A, 0x5F6B},
    {0x2F89B, 0x38E3}, {0x2F89C, 0x5F9A}, {0x2F89D, 0x5FCD}, {0x2F89E, 0x5FD7}, {0x2F89F, 0x5FF9}, {0x2F8A0, 0x6081},
    {0x2F8A1, 0x393A}, {0x2F8A2, 0x391C}, {0x2F8A3, 0x6094}, {0x2F8A4, 0x226D4}, {0x2F8A5, 0x60C7}, {0x2F8A6, 0x6148},
    {0x2F8A7, 0x614C}, {0x2F8A8, 0x614E}, {0x2F8A9, 0x614C}, {0x2F8AA, 0x617A}, {0x2F8AB, 0x618E}, {0x2F8AC, 0x61B2},
    {0x2F8AD, 0x61A4}, {0x2F8AE, 0x61AF}, {0x2F8AF, 0x61DE}, {0x2F8B0, 0x61F2}, {0x2F8B1, 0x61F6}, {0x2F8B2, 0x6210},
    {0x2F8B3, 0x621B}, {0x2F8B4, 0x625D}, {0x2F8B5, 0x62B1}, {0x2F8B6, 0x62D4}, {0x2F8B7, 0x6350}, {0x2F8B8, 0x22B0C},
    {0x2F8B9, 0x633D}, {0x2F8BA, 0x62FC}, {0x2F8BB, 0x6368}, {0x2F8BC, 0x6383}, {0x2F8BD, 0x63E4}, {0x2F8BE, 0x22BF1},
    {0x2F8BF, 0x6422}, {0x2F8C0, 0x63C5}, {0x2F8C1, 0x63A9}, {0x2F8C2, 0x3A2E}, {0x2F8C3, 0x6469}, {0x2F8C4, 0x647E},
    {0x2F8C5, 0x649D}, {0x2F8C6, 0x6477}, {0x2F8C7, 0x3A6C}, {0x2F8C8, 0x654F}, {0x2F8C9, 0x656C}, {0x2F8CA, 0x2300A},
    {0x2F8CB, 0x65E3}, {0x2F8CC, 0x66F8}, {0x2F8CD, 0x6649}, {0x2F8CE, 0x3B19}, {0x2F8CF, 0x6691}, {0x2F8D0, 0x3B08},
    {0x2F8D1, 0x3AE4}, {0x2F8D2, 0x5192}, {0x2F8D3, 0x5195}, {0x2F8D4, 0x6700}, {0x2F8D5, 0x669C}, {0x2F8D6, 0x80AD},
    {0x2F8D7, 0x43D9}, {0x2F8D8, 0x6717}, {0x2F8D9, 0x671B}, {0x2F8DA, 0x6721}, {0x2F8DB, 0x675E}, {0x2F8DC, 0x6753},
    {0x2F8DD, 0x233C3}, {0x2F8DE, 0x3B49}, {0x2F8DF, 0x67FA}, {0x2F8E0, 0x6785}, {0x2F8E1, 0x6852}, {0x2F8E2, 0x6885},
    {0x2F8E3, 0x2346D}, {0x2F8E4, 0x688E}, {0x2F8E5, 0x681F}, {0x2F8E6, 0x6914}, {0x2F8E7, 0x3B9D}, {0x2F8E8, 0x6942},
    {0x2F8E9, 0x69A3}, {0x2F8EA, 0x69EA}, {0x2F8EB, 0x6AA8}, {0x2F8EC, 0x236A3}, {0x2F8ED, 0x6ADB}, {0x2F8EE, 0x3C18},
    {0x2F8EF, 0x6B21}, {0x2F8F0, 0x238A7}, {0x2F8F1, 0x6B54}, {0x2F8F2, 0x3C4E}, {0x2F8F3, 0x6B72}, {0x2F8F4, 0x6B9F},
    {0x2F8F5, 0x6BBA}, {0x2F8F6, 0x6BBB}, {0x2F8F7, 0x23A8D}, {0x2F8F8, 0x21D0B}, {0x2F8F9, 0x23AFA}, {0x2F8FA, 0x6C4E},
    {0x2F8FB, 0x23CBC}, {0x2F8FC, 0x6CBF}, {0x2F8FD, 0x6CCD}, {0x2F8FE, 0x6C67}, {0x2F8FF, 0x6D16}, {0x2F900, 0x6D3E},
    {0x2F901, 0x6D77}, {0x2F902, 0x6D41}, {0x2F903, 0x6D69}, {0x2F904, 0x6D78}, {0x2F905, 0x6D85}, {0x2F906, 0x23D1E},
    {0x2F907, 0x6D34}, {0x2F908, 0x6E2F}, {0x2F909, 0x6E6E}, {0x2F90A, 0x3D33}, {0x2F90B, 0x6ECB}, {0x2F90C, 0x6EC7},
    {0x2F90D, 0x23ED1}, {0x2F90E, 0x6DF9}, {0x2F90F, 0x6F6E}, {0x2F910, 0x23F5E}, {0x2F911, 0x23F8E}, {0x2F912, 0x6FC6},
    {0x2F913, 0x7039}, {0x2F914, 0x701E}, {0x2F915, 0x701B}, {0x2F916, 0x3D96}, {0x2F917, 0x704A}, {0x2F918, 0x707D},
    {0x2F919, 0x7077}, {0x2F91A, 0x70AD}, {0x2F91B, 0x20525}, {0x2F91C, 0x7145}, {0x2F91D, 0x24263}, {0x2F91E, 0x719C},
    {0x2F91F, 0x243AB}, {0x2F920, 0x7228}, {0x2F921, 0x7235}, {0x2F922, 0x7250}, {0x2F923, 0x24608}, {0x2F924, 0x7280},
    {0x2F925, 0x7295}, {0x2F926, 0x24735}, {0x2F927, 0x24814}, {0x2F928, 0x737A}, {0x2F929, 0x738B}, {0x2F92A, 0x3EAC},
    {0x2F92B, 0x73A5}, {0x2F92C, 0x3EB8}, {0x2F92D, 0x3EB8}, {0x2F92E, 0x7447}, {0x2F92F, 0x745C}, {0x2F930, 0x7471},
    {0x2F931, 0x7485}, {0x2F932, 0x74CA}, {0x2F933, 0x3F1B}, {0x2F934, 0x7524}, {0x2F935, 0x24C36}, {0x2F936, 0x753E},
    {0x2F937, 0x24C92}, {0x2F938, 0x7570}, {0x2F939, 0x2219F}, {0x2F93A, 0x7610}, {0x2F93B, 0x24FA1}, {0x2F93C, 0x24FB8},
    {0x2F93D, 0x25044}, {0x2F93E, 0x3FFC}, {0x2F93F, 0x4008}, {0x2F940, 0x76F4}, {0x2F941, 0x250F3}, {0x2F942, 0x250F2},
    {0x2F943, 0x25119}, {0x2F944, 0x25133}, {0x2F945, 0x771E}, {0x2F946, 0x771F}, {0x2F947, 0x771F}, {0x2F948, 0x774A},
    {0x2F949, 0x4039}, {0x2F94A, 0x778B}, {0x2F94B, 0x4046}, {0x2F94C, 0x4096}, {0x2F94D, 0x2541D}, {0x2F94E, 0x784E},
    {0x2F94F, 0x788C}, {0x2F950, 0x78CC}, {0x2F951, 0x40E3}, {0x2F952, 0x25626}, {0x2F953, 0x7956}, {0x2F954, 0x2569A},
    {0x2F955, 0x256C5}, {0x2F956, 0x798F}, {0x2F957, 0x79EB}, {0x2F958, 0x412F}, {0x2F959, 0x7A40}, {0x2F95A, 0x7A4A},
    {0x2F95B, 0x7A4F}, {0x2F95C, 0x2597C}, {0x2F95D, 0x25AA7}, {0x2F95E, 0x25AA7}, {0x2F95F, 0x7AEE}, {0x2F960, 0x4202},
    {0x2F961, 0x25BAB}, {0x2F962, 0x7BC6}, {0x2F963, 0x7BC9}, {0x2F964, 0x4227}, {0x2F965, 0x25C80}, {0x2F966, 0x7CD2},
    {0x2F967, 0x42A0}, {0x2F968, 0x7CE8}, {0x2F969, 0x7CE3}, {0x2F96A, 0x7D00}, {0x2F96B, 0x25F86}, {0x2F96C, 0x7D63},
    {0x2F96D, 0x4301}, {0x2F96E, 0x7DC7}, {0x2F96F, 0x7E02}, {0x2F970, 0x7E45}, {0x2F971, 0x4334}, {0x2F972, 0x26228},
    {0x2F973, 0x26247}, {0x2F974, 0x4359}, {0x2F975, 0x262D9}, {0x2F976, 0x7F7A}, {0x2F977, 0x2633E}, {0x2F978, 0x7F95},
    {0x2F979, 0x7FFA}, {0x2F97A, 0x8005}, {0x2F97B, 0x264DA}, {0x2F97C, 0x26523}, {0x2F97D, 0x8060}, {0x2F97E, 0x265A8},
    {0x2F97F, 0x8070}, {0x2F980, 0x2335F}, {0x2F981, 0x43D5}, {0x2F982, 0x80B2}, {0x2F983, 0x8103}, {0x2F984, 0x440B},
    {0x2F985, 0x813E}, {0x2F986, 0x5AB5}, {0x2F987, 0x267A7}, {0x2F988, 0x267B5}, {0x2F989, 0x23393}, {0x2F98A, 0x2339C},
    {0x2F98B, 0x8201}, {0x2F98C, 0x8204}, {0x2F98D, 0x8F9E}, {0x2F98E, 0x446B}, {0x2F98F, 0x8291}, {0x2F990, 0x828B},
    {0x2F991, 0x829D}, {0x2F992, 0x52B3}, {0x2F993, 0x82B1}, {0x2F994, 0x82B3}, {0x2F995, 0x82BD}, {0x2F996, 0x82E6},
    {0x2F997, 0x26B3C}, {0x2F998, 0x82E5}, {0x2F999, 0x831D}, {0x2F99A, 0x8363}, {0x2F99B, 0x83AD}, {0x2F99C, 0x8323},
    {0x2F99D, 0x83BD}, {0x2F99E, 0x83E7}, {0x2F99F, 0x8457}, {0x2F9A0, 0x8353}, {0x2F9A1, 0x83CA}, {0x2F9A2, 0x83CC},
    {0x2F9A3, 0x83DC}, {0x2F9A4, 0x26C36}, {0x2F9A5, 0x26D6B}, {0x2F9A6, 0x26CD5}, {0x2F9A7, 0x452B}, {0x2F9A8, 0x84F1},
    {0x2F9A9, 0x84F3}, {0x2F9AA, 0x8516}, {0x2F9AB, 0x273CA}, {0x2F9AC, 0x8564}, {0x2F9AD, 0x26F2C}, {0x2F9AE, 0x455D},
    {0x2F9AF, 0x4561}, {0x2F9B0, 0x26FB1}, {0x2F9B1, 0x270D2}, {0x2F9B2, 0x456B}, {0x2F9B3, 0x8650}, {0x2F9B4, 0x865C},
    {0x2F9B5, 0x8667}, {0x2F9B6, 0x8669}, {0x2F9B7, 0x86A9}, {0x2F9B8, 0x8688}, {0x2F9B9, 0x870E}, {0x2F9BA, 0x86E2},
    {0x2F9BB, 0x8779}, {0x2F9BC, 0x8728}, {0x2F9BD, 0x876B}, {0x2F9BE, 0x8786}, {0x2F9BF, 0x45D7}, {0x2F9C0, 0x87E1},
    {0x2F9C1, 0x8801}, {0x2F9C2, 0x45F9}, {0x2F9C3, 0x8860}, {0x2F9C4, 0x8863}, {0x2F9C5, 0x27667}, {0x2F9C6, 0x88D7},
    {0x2F9C7, 0x88DE}, {0x2F9C8, 0x4635}, {0x2F9C9, 0x88FA}, {0x2F9CA, 0x34BB}, {0x2F9CB, 0x278AE}, {0x2F9CC, 0x27966},
    {0x2F9CD, 0x46BE}, {0x2F9CE, 0x46C7}, {0x2F9CF, 0x8AA0}, {0x2F9D0, 0x8AED}, {0x2F9D1, 0x8B8A}, {0x2F9D2, 0x8C55},
    {0x2F9D3, 0x27CA8}, {0x2F9D4, 0x8CAB}, {0x2F9D5, 0x8CC1}, {0x2F9D6, 0x8D1B}, {0x2F9D7, 0x8D77}, {0x2F9D8, 0x27F2F},
    {0x2F9D9, 0x20804}, {0x2F9DA, 0x8DCB}, {0x2F9DB, 0x8DBC}, {0x2F9DC, 0x8DF0}, {0x2F9DD, 0x208DE}, {0x2F9DE, 0x8ED4},
    {0x2F9DF, 0x8F38}, {0x2F9E0, 0x285D2}, {0x2F9E1, 0x285ED}, {0x2F9E2, 0x9094}, {0x2F9E3, 0x90F1}, {0x2F9E4, 0x9111},
    {0x2F9E5, 0x2872E}, {0x2F9E6, 0x911B}, {0x2F9E7, 0x9238}, {0x2F9E8, 0x92D7}, {0x2F9E9, 0x92D8}, {0x2F9EA, 0x927C},
    {0x2F9EB, 0x93F9}, {0x2F9EC, 0x9415}, {0x2F9ED, 0x28BFA}, {0x2F9EE, 0x958B}, {0x2F9EF, 0x4995}, {0x2F9F0, 0x95B7},
    {0x2F9F1, 0x28D77}, {0x2F9F2, 0x49E6}, {0x2F9F3, 0x96C3}, {0x2F9F4, 0x5DB2}, {0x2F9F5, 0x9723}, {0x2F9F6, 0x29145},
    {0x2F9F7, 0x2921A}, {0x2F9F8, 0x4A6E}, {0x2F9F9, 0x4A76}, {0x2F9FA, 0x97E0}, {0x2F9FB, 0x2940A}, {0x2F9FC, 0x4AB2},
    {0x2F9FD, 0x29496}, {0x2F9FE, 0x980B}, {0x2F9FF, 0x980B}, {0x2FA00, 0x9829}, {0x2FA01, 0x295B6}, {0x2FA02, 0x98E2},
    {0x2FA03, 0x4B33}, {0x2FA04, 0x9929}, {0x2FA05, 0x99A7}, {0x2FA06, 0x99C2}, {0x2FA07, 0x99FE}, {0x2FA08, 0x4BCE},
    {0x2FA09, 0x29B30}, {0x2FA0A, 0x9B12}, {0x2FA0B, 0x9C40}, {0x2FA0C, 0x9CFD}, {0x2FA0D, 0x4CCE}, {0x2FA0E, 0x4CED},
    {0x2FA0F, 0x9D67}, {0x2FA10, 0x2A0CE}, {0x2FA11, 0x4CF8}, {0x2FA12, 0x2A105}, {0x2FA13, 0x2A20E}, {0x2FA14, 0x2A291},
    {0x2FA15, 0x9EBB}, {0x2FA16, 0x4D56}, {0x2FA17, 0x9EF9}, {0x2FA18, 0x9EFE}, {0x2FA19, 0x9F05}, {0x2FA1A, 0x9F0F},
    {0x2FA1B, 0x9F16}, {0x2FA1C, 0x9F3B}, {0x2FA1D, 0x2A600},
};

static bool g_nfc_fast = false;
static std::array<uint64_t, 1024> g_nfc_not_clean{};
static std::array<uint64_t, 1024> g_nfc_risky_first{};
static size_t g_nfc_hi_begin = 0;

static inline void bmp_set(std::array<uint64_t, 1024>& bm, uint32_t cp) {
    bm[cp >> 6] |= uint64_t(1) << (cp & 63);
}
static inline bool bmp_get(const std::array<uint64_t, 1024>& bm, uint32_t cp) {
    return (bm[cp >> 6] >> (cp & 63)) & uint64_t(1);
}

static inline bool hangul_L(uint32_t c) { return (c >= 0x1100 && c <= 0x1112) || (c >= 0xA960 && c <= 0xA97C); }
static inline bool hangul_V(uint32_t c) { return (c >= 0x1161 && c <= 0x1175) || (c >= 0xD7B0 && c <= 0xD7C6); }
static inline bool hangul_T(uint32_t c) { return (c >= 0x11A8 && c <= 0x11C2) || (c >= 0xD7CB && c <= 0xD7FB); }
static inline bool hangul_syllable(uint32_t c) { return c >= 0xAC00 && c <= 0xD7A3; }
static inline bool hangul_LV(uint32_t c) { return hangul_syllable(c) && ((c - 0xAC00) % 28) == 0; }

static inline bool nfc_clean_cp(uint32_t cp) {
    if (cp < 0x80) return true;
    if (cp < 0x10000) return !bmp_get(g_nfc_not_clean, cp);
    if (cp > 0x10FFFF) return false;
    const auto* b = kNfcNotCleanRanges + g_nfc_hi_begin;
    const auto* e = kNfcNotCleanRanges + std::size(kNfcNotCleanRanges);
    const CpRange* it = std::lower_bound(b, e, cp, [](const CpRange& r, uint32_t c) { return r.hi < c; });
    return it == e || cp < it->lo;
}

static inline uint32_t nfc_first_nfd(uint32_t cp) {
    if (hangul_syllable(cp)) return 0x1100 + (cp - 0xAC00) / (21 * 28);
    const auto* b = std::begin(kNfcFirstNfd);
    const auto* e = std::end(kNfcFirstNfd);
    const CpPair* it = std::lower_bound(b, e, cp, [](const CpPair& p, uint32_t c) { return p.a < c; });
    return (it != e && it->a == cp) ? it->b : cp;
}

static inline bool nfc_ss_pair(uint32_t a, uint32_t b) {
    if (a < kNfcSsPairs[0].a) return false;
    const auto* lo = std::begin(kNfcSsPairs);
    const auto* hi = std::end(kNfcSsPairs);
    const CpPair key{a, b};
    const CpPair* it = std::lower_bound(lo, hi, key, [](const CpPair& x, const CpPair& y) {
        return x.a < y.a || (x.a == y.a && x.b < y.b);
    });
    return it != hi && it->a == a && it->b == b;
}

static inline bool nfc_risky_first(uint32_t cp) {
    if (cp < kNfcSsPairs[0].a) return false;
    if (cp < 0x10000) return bmp_get(g_nfc_risky_first, cp);
    // Hangul jamo/syllables are BMP; non-BMP firsts come only from the sorted pair table.
    for (const CpPair& p : kNfcSsPairs) {
        if (p.a == cp) return true;
        if (p.a > cp) break;
    }
    return false;
}

static inline bool nfc_composes_across(uint32_t prev, uint32_t cur) {
    const uint32_t fn = nfc_first_nfd(cur);
    if (hangul_L(prev) ? hangul_V(fn) : (hangul_LV(prev) && hangul_T(fn))) return true;
    return nfc_ss_pair(prev, fn);
}

// Requires the GIL and the imported unicodedata module; leaves the fast path disabled otherwise.
static void init_nfc_fast(PyObject* unicodedata) {
    PyRef ver(PyObject_GetAttrString(unicodedata, "unidata_version"));
    if (!ver) { PyErr_Clear(); return; }
    if (!PyUnicode_Check(ver.p)) return;
    const int cmp = PyUnicode_CompareWithASCIIString(ver.p, "15.0.0");
    if (cmp < 0 && PyErr_Occurred()) { PyErr_Clear(); return; }
    if (cmp != 0) return;
    g_nfc_not_clean.fill(0);
    g_nfc_risky_first.fill(0);
    g_nfc_hi_begin = std::size(kNfcNotCleanRanges);
    for (size_t i = 0; i < std::size(kNfcNotCleanRanges); ++i) {
        const CpRange& r = kNfcNotCleanRanges[i];
        if (r.lo >= 0x10000) { g_nfc_hi_begin = i; break; }
        for (uint32_t c = std::max<uint32_t>(r.lo, 0x80); c <= std::min<uint32_t>(r.hi, 0xFFFF); ++c)
            bmp_set(g_nfc_not_clean, c);
    }
    for (const CpPair& p : kNfcSsPairs)
        if (p.a < 0x10000) bmp_set(g_nfc_risky_first, p.a);
    for (uint32_t c = 0x1100; c <= 0x1112; ++c) bmp_set(g_nfc_risky_first, c);
    for (uint32_t c = 0xA960; c <= 0xA97C; ++c) bmp_set(g_nfc_risky_first, c);
    for (uint32_t c = 0xAC00; c <= 0xD7A3; c += 28) bmp_set(g_nfc_risky_first, c);
    g_nfc_fast = true;
}

static inline uint8_t* put_utf8(uint8_t* dst, uint32_t cp) {
    if (cp < 0x80) {
        *dst++ = uint8_t(cp);
    } else if (cp < 0x800) {
        *dst++ = uint8_t(0xC0 | (cp >> 6));
        *dst++ = uint8_t(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        *dst++ = uint8_t(0xE0 | (cp >> 12));
        *dst++ = uint8_t(0x80 | ((cp >> 6) & 0x3F));
        *dst++ = uint8_t(0x80 | (cp & 0x3F));
    } else {
        *dst++ = uint8_t(0xF0 | (cp >> 18));
        *dst++ = uint8_t(0x80 | ((cp >> 12) & 0x3F));
        *dst++ = uint8_t(0x80 | ((cp >> 6) & 0x3F));
        *dst++ = uint8_t(0x80 | (cp & 0x3F));
    }
    return dst;
}

// One-pass conservative NFC check + UTF-8 encode on a compact PEP-393 buffer (no GIL needed:
// compact str objects store immutable code units inline). Rewinds `out` and returns false when
// the check is inconclusive (caller falls back to Python NFC under the GIL).
template <typename Unit>
static bool encode_utf8_nfc_checked(const Unit* src, size_t n, OwnedBytes& out) {
    const size_t start = out.size();
    constexpr size_t kMax = sizeof(Unit) == 1 ? 2 : (sizeof(Unit) == 2 ? 3 : 4);
    uint8_t* dst = out.ensure(n * kMax);
    uint32_t prev = 0;
    bool prev_risky = false;
    if constexpr (sizeof(Unit) == 1) {
        size_t i = 0;
        while (i < n) {
            if (src[i] < 0x80) {
                if (prev_risky) {
                    if (nfc_composes_across(prev, src[i])) { out.len = start; return false; }
                    prev_risky = false;
                }
                prev = src[i];
                *dst++ = src[i++];
                continue;
            }
            const uint32_t cp = src[i++];
            if (!nfc_clean_cp(cp) || (prev_risky && nfc_composes_across(prev, cp))) {
                out.len = start;
                return false;
            }
            prev = cp;
            prev_risky = nfc_risky_first(cp);
            dst = put_utf8(dst, cp);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t cp = src[i];
            if (cp < 0x80) {
                if (prev_risky && nfc_composes_across(prev, cp)) { out.len = start; return false; }
                prev = cp;
                prev_risky = false;
                *dst++ = uint8_t(cp);
                continue;
            }
            if (!nfc_clean_cp(cp) || (prev_risky && nfc_composes_across(prev, cp))) {
                out.len = start;
                return false;
            }
            prev = cp;
            prev_risky = nfc_risky_first(cp);
            dst = put_utf8(dst, cp);
        }
    }
    out.len = size_t(dst - out.data());
    return true;
}

// Unconditional UTF-8 encode of an already-normalized compact buffer; returns false on lone
// surrogates (which Python's UTF-8 codec rejects) or out-of-range code points.
template <typename Unit>
static bool encode_utf8_raw(const Unit* src, size_t n, OwnedBytes& out) {
    const size_t start = out.size();
    constexpr size_t kMax = sizeof(Unit) == 1 ? 2 : (sizeof(Unit) == 2 ? 3 : 4);
    uint8_t* dst = out.ensure(n * kMax);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t cp = src[i];
        if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) { out.len = start; return false; }
        dst = put_utf8(dst, cp);
    }
    out.len = size_t(dst - out.data());
    return true;
}

static inline bool append_compact_utf8_raw(PyObject* s, OwnedBytes& out) {
    const auto n = size_t(PyUnicode_GET_LENGTH(s));
    const void* p = PyUnicode_DATA(s);
    switch (PyUnicode_KIND(s)) {
        case PyUnicode_1BYTE_KIND: return encode_utf8_raw(static_cast<const uint8_t*>(p), n, out);
        case PyUnicode_2BYTE_KIND: return encode_utf8_raw(static_cast<const uint16_t*>(p), n, out);
        case PyUnicode_4BYTE_KIND: return encode_utf8_raw(static_cast<const uint32_t*>(p), n, out);
        default: return false;
    }
}

static inline bool append_compact_utf8_checked(PyObject* s, OwnedBytes& out) {
    const auto n = size_t(PyUnicode_GET_LENGTH(s));
    const void* p = PyUnicode_DATA(s);
    switch (PyUnicode_KIND(s)) {
        case PyUnicode_1BYTE_KIND: return encode_utf8_nfc_checked(static_cast<const uint8_t*>(p), n, out);
        case PyUnicode_2BYTE_KIND: return encode_utf8_nfc_checked(static_cast<const uint16_t*>(p), n, out);
        case PyUnicode_4BYTE_KIND: return encode_utf8_nfc_checked(static_cast<const uint32_t*>(p), n, out);
        default: return false;
    }
}

struct GilGuard {
    PyGILState_STATE state;
    GilGuard() : state(PyGILState_Ensure()) {}
    ~GilGuard() { PyGILState_Release(state); }
    GilGuard(const GilGuard&) = delete;
    GilGuard& operator=(const GilGuard&) = delete;
};

// Holds a fetched Python exception; refs are owned until restored or discarded (both under GIL).
struct PyErrorCapture {
    PyObject *type = nullptr, *value = nullptr, *tb = nullptr;
    bool has() const { return type != nullptr; }
    void fetch() {
        PyErr_Fetch(&type, &value, &tb);
        PyErr_NormalizeException(&type, &value, &tb);
    }
    void restore() {
        if (type) PyErr_Restore(type, value, tb);
        type = value = tb = nullptr;
    }
    void discard() {
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(tb);
        type = value = tb = nullptr;
    }
};

// Appends a document's training bytes (NFC-normalized for non-ASCII str, verbatim for bytes)
// to `out`. Calls Python NFC under the GIL only when the fast check does not apply.
// Returns false with `err` filled when a Python call fails.
static bool append_training_doc(PyObject* obj, OwnedBytes& out, PyErrorCapture& err) {
    if (PyBytes_Check(obj)) {
        out.append(PyBytes_AS_STRING(obj), size_t(PyBytes_GET_SIZE(obj)));
        return true;
    }
    const bool ascii = PyUnicode_IS_ASCII(obj) != 0;
    const bool compact = PyUnicode_IS_COMPACT(obj) != 0;
    if (compact) {
        if (ascii) {
            out.append(PyUnicode_DATA(obj), size_t(PyUnicode_GET_LENGTH(obj)));
            return true;
        }
        if (g_nfc_fast && append_compact_utf8_checked(obj, out)) return true;
    }
    GilGuard gil;
    PyRef norm;
    PyObject* text = obj;
    if (!ascii) {
#if PY_VERSION_HEX >= 0x03090000
        PyObject* argv[2] = {g_nfc_name, obj};
        norm = PyRef(PyObject_Vectorcall(g_nfc_func, argv, 2, nullptr));
#else
        norm = PyRef(PyObject_CallFunctionObjArgs(g_nfc_func, g_nfc_name, obj, nullptr));
#endif
        if (!norm) { err.fetch(); return false; }
        text = norm.p;
    }
    if (PyUnicode_IS_COMPACT(text) && append_compact_utf8_raw(text, out)) return true;
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(text, &n);
    if (!p) { err.fetch(); return false; }
    out.append(p, size_t(n));
    return true;
}

// Conservative batch-size estimate (UTF-8 bytes) computed under the GIL.
static inline size_t estimate_doc_bytes(PyObject* obj) {
    if (PyBytes_Check(obj)) return size_t(PyBytes_GET_SIZE(obj));
    if (!PyUnicode_IS_COMPACT(obj)) return size_t(4) << 20;
    const size_t n = size_t(PyUnicode_GET_LENGTH(obj));
    if (PyUnicode_IS_ASCII(obj)) return n;
    switch (PyUnicode_KIND(obj)) {
        case PyUnicode_1BYTE_KIND: return n * 2;
        case PyUnicode_2BYTE_KIND: return n * 3;
        default: return n * 4;
    }
}

struct ChunkSpan { uint32_t slab, off, len; };

// Output of one feeder batch after worker-side NFC/UTF-8 preparation (slabs indexed by batch-local id).
struct PreppedBatch {
    static constexpr size_t kMaxSlab = size_t(16) << 20;
    std::vector<OwnedBytes> slabs;
    std::vector<ChunkSpan> chunks;
    size_t docs = 0, utf8_bytes = 0;

    void open_slab(size_t next_bytes) {
        const size_t cur = slabs.empty() ? 0 : slabs.back().size();
        if (!slabs.empty() && (cur == 0 || cur + next_bytes <= kMaxSlab)) return;
        slabs.emplace_back();
        if (next_bytes > kMaxSlab) slabs.back().reserve(next_bytes);
    }

    void add_doc(PyObject* obj, uint64_t isolate_digits, PyErrorCapture& err, bool& ok) {
        open_slab(estimate_doc_bytes(obj));
        const uint32_t slab_id = uint32_t(slabs.size() - 1);
        OwnedBytes& sl = slabs.back();
        const size_t start = sl.size();
        ok = append_training_doc(obj, sl, err);
        if (!ok) { sl.len = start; return; }
        const size_t n = sl.size() - start;
        utf8_bytes += n;
        if (!n) return;
        const char* p = reinterpret_cast<const char*>(sl.data() + start);
        if (start + n > UINT32_MAX) throw std::overflow_error("training document exceeds 4 GiB");
        if (!isolate_digits) {
            chunks.push_back({slab_id, uint32_t(start), uint32_t(n)});
            return;
        }
        for (size_t pos = 0; pos < n;) {
            size_t end = pos + 1;
            if (is_ascii_digit(uint8_t(p[pos]))) {
                while (isolate_digits > 1 && end < n && is_ascii_digit(uint8_t(p[end]))) ++end;
            } else {
                while (end < n && !is_ascii_digit(uint8_t(p[end]))) ++end;
            }
            chunks.push_back({slab_id, uint32_t(start + pos), uint32_t(end - pos)});
            pos = end;
        }
    }
};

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
struct RefItem {
    size_t idx = 0;
    std::vector<PyObject*> objs;  // owned references
};

template <class ItemT>
struct BoundedQueue {
    std::queue<ItemT> q;
    std::mutex m;
    std::condition_variable not_empty, not_full;
    size_t max_batches;
    bool done = false;

    explicit BoundedQueue(size_t cap) : max_batches(cap) {}

    // Returns false (without queueing) once closed; the caller keeps ownership.
    bool push(ItemT&& item) {
        std::unique_lock<std::mutex> lk(m);
        not_full.wait(lk, [&] { return done || q.size() < max_batches; });
        if (done) return false;
        q.push(std::move(item));
        not_empty.notify_one();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(m);
        done = true;
        not_empty.notify_all();
        not_full.notify_all();
    }

    bool pop(ItemT& item) {
        std::unique_lock<std::mutex> lk(m);
        not_empty.wait(lk, [&] { return !q.empty() || done; });
        if (q.empty()) return false;
        item = std::move(q.front());
        q.pop();
        not_full.notify_one();
        return true;
    }

    std::queue<ItemT> drain() {
        std::lock_guard<std::mutex> lk(m);
        std::queue<ItemT> rest;
        rest.swap(q);
        return rest;
    }
};

// DECREF a list of owned references (the GIL is acquired when the caller does not hold it).
static void release_refs(std::vector<PyObject*>& objs, bool caller_holds_gil) {
    if (objs.empty()) return;
    if (!caller_holds_gil) {
        GilGuard gil;
        for (PyObject* o : objs) Py_XDECREF(o);
    } else {
        for (PyObject* o : objs) Py_XDECREF(o);
    }
    objs.clear();
}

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
// Feeder batches are bounded by docs and estimated UTF-8 bytes (~220 batches for 900 MB).
constexpr size_t kFeedBatchDocs = 2 * kBatchDocs;
constexpr size_t kFeedBatchBytes = 2 * kBatchBytes;

// The feeder holds the GIL only to pull items and hand over references; workers perform NFC/UTF-8
// preparation, chunk splitting and consumption without the GIL (except rare NFC fallbacks).
// Batch index order matches iterator order.
template <typename WorkerFn>
static int feed_texts_pipeline(PyObject* texts, uint64_t isolate_digits, int workers,
                               WorkerFn&& worker_fn, Progress* prog = nullptr) {
    PyRef it(PyObject_GetIter(texts));
    if (!it) return -1;
    BoundedQueue<RefItem> queue(size_t(workers) * 2 + 2);
    std::atomic<bool> failed{false};
    std::mutex err_m, prog_m;
    PyErrorCapture first_err;
    bool have_err = false;
    auto record_error = [&](PyErrorCapture& err) {
        failed.store(true);
        queue.close();
        bool kept = false;
        {
            std::lock_guard<std::mutex> lk(err_m);
            if (!have_err) {
                have_err = true;
                first_err = err;
                err = {};
                kept = true;
            }
        }
        if (!kept && err.has()) {
            GilGuard gil;
            err.discard();
        }
    };
    ThreadGroup group(workers, [&] {
        failed.store(true);
        queue.close();
    });
    for (int t = 0; t < workers; ++t) {
        group.start([&, t]() {
            RefItem item;
            while (!failed.load(std::memory_order_relaxed) && queue.pop(item)) {
                PreppedBatch batch;
                batch.docs = item.objs.size();
                batch.chunks.reserve(item.objs.size());
                PyErrorCapture err;
                bool ok = true;
                try {
                    for (PyObject* obj : item.objs) {
                        batch.add_doc(obj, isolate_digits, err, ok);
                        if (!ok) break;
                    }
                } catch (...) {
                    release_refs(item.objs, false);
                    throw;
                }
                release_refs(item.objs, false);
                if (!ok) {
                    record_error(err);
                    break;
                }
                if (prog) {
                    std::lock_guard<std::mutex> lk(prog_m);
                    prog->tick(batch.docs, batch.utf8_bytes);
                }
                worker_fn(batch, t, item.idx);
            }
        });
    }

    RefItem cur;
    cur.objs.reserve(kFeedBatchDocs);
    size_t next_idx = 0, est_bytes = 0;
    bool stop = false;
    auto flush = [&]() {
        cur.idx = next_idx++;
        RefItem pending;
        {
            AllowThreads gil;
            stop = !queue.push(std::move(cur)) || failed.load(std::memory_order_relaxed);
            if (stop) pending = std::move(cur);
        }
        cur = {};
        cur.objs.reserve(kFeedBatchDocs);
        est_bytes = 0;
        if (!pending.objs.empty()) release_refs(pending.objs, true);
    };
    int rc = 0;
    while (!failed.load(std::memory_order_relaxed)) {
        PyRef item(PyIter_Next(it.p));
        if (!item) {
            if (PyErr_Occurred()) rc = -1;
            break;
        }
        if (!PyBytes_Check(item.p) && !PyUnicode_Check(item.p)) {
            fail("text must be str or bytes", PyExc_TypeError);
            rc = -1;
            break;
        }
        cur.objs.push_back(item.release());
        est_bytes += estimate_doc_bytes(cur.objs.back());
        if (cur.objs.size() >= kFeedBatchDocs || est_bytes >= kFeedBatchBytes) {
            flush();
            if (stop) break;
        }
    }
    if (!cur.objs.empty() && rc == 0 && !stop && !failed.load()) flush();
    release_refs(cur.objs, true);
    if (rc != 0) failed.store(true);
    std::queue<RefItem> leftovers;
    std::exception_ptr cpp_err;
    {
        AllowThreads gil;
        queue.close();
        try {
            group.join();
        } catch (...) {
            cpp_err = std::current_exception();
        }
        leftovers = queue.drain();
    }
    while (!leftovers.empty()) {
        release_refs(leftovers.front().objs, true);
        leftovers.pop();
    }
    PyErrorCapture err;
    {
        std::lock_guard<std::mutex> lk(err_m);
        err = first_err;
        first_err = {};
    }
    if (cpp_err) {
        if (err.has()) err.discard();
        std::rethrow_exception(cpp_err);
    }
    if (err.has() && rc == 0) {
        err.restore();
        rc = -1;
    } else {
        err.discard();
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
    struct SlabChunk { uint32_t slab, off, len; };

    size_t limit;
    bool in_ram, in_spill = false;
    uint64_t total_stored = 0;
    std::vector<OwnedBytes> slabs;
    std::vector<SlabChunk> ram_chunks;
    std::vector<size_t> chunk_order;
    SpillFile spill;
    std::vector<uint64_t> spill_offs{0};
    std::vector<std::pair<size_t, size_t>> spill_batches;

    explicit CorpusCache(size_t cache_limit) : limit(cache_limit), in_ram(cache_limit > 0) {}

    bool cached() const { return in_ram || in_spill; }
    size_t n_chunks() const {
        return in_ram ? ram_chunks.size() : (in_spill ? spill_offs.size() - 1 : 0);
    }

    // Must be called in input order (chunks and slab bytes partition the normalized corpus).
    void append_prepped(PreppedBatch&& batch) {
        if (!cached() || batch.chunks.empty()) return;
        const uint64_t add_bytes = batch.utf8_bytes;
        if (in_ram && total_stored + add_bytes > limit) {
            in_ram = false;
            bool ok = spill.open_temp();
            for (size_t si = 0; ok && si < slabs.size(); ++si) {
                if (!slabs[si].empty()) ok = spill.write_all(slabs[si].data(), slabs[si].size());
                OwnedBytes().swap(slabs[si]);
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
            std::vector<OwnedBytes>().swap(slabs);
            std::vector<SlabChunk>().swap(ram_chunks);
        }
        if (in_ram) {
            const uint32_t base_slab = uint32_t(slabs.size());
            for (auto& sl : batch.slabs) slabs.push_back(std::move(sl));
            for (const auto& c : batch.chunks) {
                ram_chunks.push_back({base_slab + c.slab, c.off, c.len});
                total_stored += c.len;
            }
        } else if (in_spill) {
            bool ok = true;
            for (const auto& sl : batch.slabs)
                if (ok && !sl.empty()) ok = spill.write_all(sl.data(), sl.size());
            for (const auto& c : batch.chunks) {
                total_stored += c.len;
                spill_offs.push_back(total_stored);
            }
            if (!ok) {
                in_spill = false;
                spill.close_all();
                std::vector<uint64_t>().swap(spill_offs);
                spill_offs.push_back(0);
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
    static constexpr int32_t kCompactBytes = 65536;
    int32_t window(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n, bool last) {
        ids.clear();
        if (trie.max_len <= 255) {
            if (trie.xor_padded && !trie.node_id.empty()) {
                const bool ok = n > kCompactBytes ? forward_scores_train<true>(trie, text, n, seg)
                                                  : forward_scores_train_adaptive(trie, text, n, seg);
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
        if (seg.packed) return traceback_packed_u32(trie, n, last);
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

    int32_t traceback_packed_u32(const DoubleArrayTrie& trie, int32_t n, bool last) {
        const uint32_t* __restrict pack = seg.best_pack.data();
        const int32_t* __restrict node_id = trie.node_id.data();
        int32_t end_pos = n;
        if (!last) {
            const int32_t stop = std::max<int32_t>(1, n - trie.max_len);
            while (end_pos > stop) {
                const int32_t step = int32_t(pack[end_pos] & 0xFFu);
                if (end_pos - step <= 0) break;
                end_pos -= step;
            }
        }
        for (int32_t e = end_pos; e > 0;) {
            const uint32_t rec = pack[e];
            ids.push_back(node_id[rec >> 8]);
            e -= int32_t(rec & 0xFFu);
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
            auto read = [&](const PreppedBatch& batch, int tid, size_t bi) {
                consume(tid, bi, batch.chunks.size(), [&](size_t i) {
                    const auto& c = batch.chunks[i];
                    return ByteSpan{batch.slabs[c.slab].data() + c.off, c.len};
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

        void clear_all() {
            for (int s = 0; s < kNumShards; ++s) {
                std::vector<uint64_t>().swap(packed[s]);
                big[s].clear();
                std::vector<std::pair<uint64_t, uint64_t>>().swap(big[s]);
            }
        }
        void release_shard(size_t s) {
            std::vector<uint64_t>().swap(packed[s]);
            std::vector<std::pair<uint64_t, uint64_t>>().swap(big[s]);
        }
    };

    template <bool ShardByHigh20 = false>
    static void bucket_local(PackedPairMap& local, FlushScratch& scratch) {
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
        local.clear();
    }

    // Lock-free staging: entries stay in this worker's per-shard buffers until a shard-exclusive
    // merge (integer addition is commutative/associative, so counts are identical).
    template <bool ShardByHigh20 = false>
    static void stage_local(PackedPairMap& local, FlushScratch& scratch) {
        bucket_local<ShardByHigh20>(local, scratch);
    }

    template <bool ShardByHigh20 = false>
    void flush_local(PackedPairMap& local, FlushScratch& scratch, int tid) {
        if (local.count == 0) return;
        bucket_local<ShardByHigh20>(local, scratch);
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

// Exact std::log-backed tables for small integer merge counts (bit-identical to computing inline).
static constexpr size_t kSmallCountMax = 4096;
struct SmallCountTables {
    std::array<double, kSmallCountMax + 1> phi{};
    std::array<double, kSmallCountMax + 1> log{};
    SmallCountTables() {
        for (size_t f = 1; f <= kSmallCountMax; ++f) {
            log[f] = std::log(double(f));
            phi[f] = double(f) * log[f];
        }
    }
};
static const SmallCountTables& small_count_tables() {
    static const SmallCountTables tables;
    return tables;
}

// Certified upper bound on std::log(x) for finite x >= 1 (tail after t^13/13 is <= 4.5e-13 on |t| <= 0.1716).
static inline double log_upper(double x) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    int e = int((bits >> 52) & 0x7FF) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    std::memcpy(&m, &bits, sizeof(bits));
    if (m >= 1.4142135623730951) { m *= 0.5; ++e; }
    const double t = (m - 1.0) / (m + 1.0), t2 = t * t;
    const double poly = 1.0 + t2 * (1.0 / 3 + t2 * (1.0 / 5 + t2 * (1.0 / 7 + t2 * (1.0 / 9 +
                        t2 * (1.0 / 11 + t2 * (1.0 / 13))))));
    return 2.0 * t * poly + double(e) * 0.69314718055994530942 + 2e-11;
}

struct WordStats {
    double cnt = 0.0, phi = 0.0, log = 0.0, inv = 0.0;
};

struct ScoreTables {
    double phi_T = 0.0, log_T = 0.0;
    std::vector<WordStats> w;
};

// Running floor (the kg-th largest exact positive gain seen among finished shards) shared across
// shard workers for rigorous upper-bound pruning.
struct GlobalGainFloor {
    std::mutex m;
    const size_t kg;
    std::vector<double> heap;  // min-heap of the largest gains observed (capped at kg)
    std::atomic<uint64_t> bits{0};
    bool active = false;
    std::atomic<size_t> pruned{0};

    explicit GlobalGainFloor(size_t kg_) : kg(kg_) { heap.reserve(kg_ + 1); }

    double value() const {
        const uint64_t b = bits.load(std::memory_order_relaxed);
        double d;
        std::memcpy(&d, &b, sizeof(d));
        return d;
    }

    void publish_locked() {
        double d = heap.size() == kg ? heap.front() : 0.0;
        uint64_t b;
        std::memcpy(&b, &d, sizeof(b));
        bits.store(b, std::memory_order_relaxed);
    }

    void absorb(const std::vector<double>& gains) {
        if (gains.empty()) return;
        std::lock_guard<std::mutex> lk(m);
        active = true;
        for (double g : gains) {
            if (heap.size() < kg) {
                heap.push_back(g);
                std::push_heap(heap.begin(), heap.end(), std::greater<double>());
            } else if (g > heap.front()) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<double>());
                heap.back() = g;
                std::push_heap(heap.begin(), heap.end(), std::greater<double>());
            }
        }
        publish_locked();
    }
};

struct ShardPairsStore {
    std::vector<uint64_t> packed;
    std::vector<std::pair<uint64_t, uint64_t>> big;

    static ShardPairsStore capture(const PackedPairMap& map) {
        ShardPairsStore s;
        s.packed.reserve(map.count);
        for (uint64_t e : map.table) {
            if (!e) continue;
            if ((e & PackedPairMap::kCntMask) < PackedPairMap::kCntMask) {
                s.packed.push_back(e);
            } else {
                const uint64_t key = e >> 24;
                s.big.emplace_back(key, map.overflow.at(key));
            }
        }
        return s;
    }

    template <class F>
    void for_each(F&& fn) const {
        for (uint64_t e : packed) fn(e >> 24, e & PackedPairMap::kCntMask);
        for (const auto& kv : big) fn(kv.first, kv.second);
    }

    void clear() {
        std::vector<uint64_t>().swap(packed);
        std::vector<std::pair<uint64_t, uint64_t>>().swap(big);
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

    PieceCounts finish_parts(std::vector<Pairs>& parts, size_t need, int workers = 1) const {
        std::vector<size_t> off(parts.size() + 1, 0);
        for (size_t i = 0; i < parts.size(); ++i) off[i + 1] = off[i] + parts[i].size();
        Pairs pairs;
        pairs.resize(off.back());
        parallel_for(parts.size(), workers, [&](size_t i, int) {
            if (!parts[i].empty()) std::copy(parts[i].begin(), parts[i].end(), pairs.begin() + off[i]);
            Pairs().swap(parts[i]);
        });
        PieceCounts result;
        append(pairs, need, result);
        return result;
    }

    // The global top k pairs are contained in the union of the top k of each shard.
    PieceCounts select(ShardedPackedPairs& table, size_t need, int workers) const {
        const size_t cap = std::max(need * 3 + 512, size_t(4096));
        const ScoreTables st = build_tables(workers);
        std::vector<Pairs> parts(kNumShards);
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            auto& shard = table.shards[s].map;
            if (shard.empty()) return;
            PackedPairMap map = std::move(shard);
            shard = {};
            score_map_pruned(map, st, cap, nullptr, parts[s]);
        });
        return finish_parts(parts, need, workers);
    }

    ScoreTables build_tables(int workers) const {
        ScoreTables st;
        const size_t V = vocab.size();
        st.phi_T = phi(total);
        st.log_T = std::log(total);
        st.w.resize(V);
        parallel_for(V, workers, [&](size_t i, int) {
            const double c = double(vocab[i].second);
            st.w[i] = {c, phi(c), c > 0.0 ? std::log(c) : 0.0, c > 0.0 ? 1.0 / c : 0.0};
        });
        return st;
    }

    // Rigorous upper bound on the exact gain from score() (used only to skip pairs that cannot win).
    double gain_upper(const ScoreTables& st, uint32_t u, uint32_t v, const WordStats& a,
                      const WordStats& b, double f) const {
        const auto& small = small_count_tables();
        const size_t fi = size_t(f);
        const double lf = fi <= kSmallCountMax ? small.log[fi] : log_upper(f);
        if (u != v) {
            return f * ((st.log_T - a.log - b.log) + lf - 1.0) + (f * f) * (a.inv + b.inv);
        }
        return f * ((st.log_T - 2.0 * a.log) + lf - 1.0) + (4.0 * f * f) * a.inv;
    }

    // Bit-identical to the arithmetic of score(); precomputed phi(T) and phi(c_w) replace repeated logs.
    double score_value(const ScoreTables& st, uint32_t u, uint32_t v, const WordStats& a,
                       const WordStats& b, double f) const {
        const auto& small = small_count_tables();
        const size_t fi = size_t(f);
        const double phif = fi <= kSmallCountMax ? small.phi[fi] : phi(f);
        double gain = (st.phi_T - phi(total - f)) + phif;
        gain -= a.phi - phi(a.cnt - (u == v ? 2 * f : f));
        if (u != v) gain -= b.phi - phi(b.cnt - f);
        return gain;
    }

    // Exact per-shard positive ranking (lazy cap: identical set to scoring all positives and taking
    // the top `cap` by *this) with rigorous gain upper bounds skipping exact logs for provably
    // non-positive pairs, provably sub-top-cap shard pairs (once trimmed), and (when `floor` is
    // given) pairs below the global kg-th gain floor.
    template <class EmitKey>
    void score_pruned(const ScoreTables& st, size_t cap, GlobalGainFloor* floor, Pairs& out,
                      EmitKey&& emit, size_t* floor_pruned = nullptr) const {
        double shard_thr = -1.0;
        bool trimmed = false;
        double gfloor = 0.0;
        size_t seen = 0, pruned_g = 0;
        auto consider = [&](uint32_t u, uint32_t v, uint64_t count) {
            if (count < 2) return;
            const WordStats& a = st.w[u];
            const WordStats& b = st.w[v];
            const double limit = u == v ? std::floor(a.cnt / 2) : std::min(a.cnt, b.cnt);
            const double f = std::min(double(count), limit);
            if (f < 1) return;
            if (floor && (++seen & 4095) == 1) gfloor = floor->value();
            const double eps = 1e-9 * f + 1e-9;
            const double ub = gain_upper(st, u, v, a, b, f);
            if (ub <= -eps) return;
            if (gfloor > 0.0 && ub < gfloor - eps) { ++pruned_g; return; }
            if (trimmed && ub < shard_thr - eps) return;
            const double gain = score_value(st, u, v, a, b, f);
            if (!(gain > 0)) return;
            out.push_back({gain, count, u, v});
            if (out.size() > 2 * cap) {
                std::nth_element(out.begin(), out.begin() + cap, out.end(), *this);
                // Every retained item ranks before out[cap], hence has gain >= out[cap].gain.
                shard_thr = out[cap].gain;
                trimmed = true;
                out.resize(cap);
            }
        };
        emit(consider);
        if (out.size() > cap) {
            std::nth_element(out.begin(), out.begin() + cap, out.end(), *this);
            out.resize(cap);
        }
        if (floor_pruned) *floor_pruned = pruned_g;
    }

    void score_map_pruned(const PackedPairMap& map, const ScoreTables& st, size_t cap,
                          GlobalGainFloor* floor, Pairs& out, size_t* floor_pruned = nullptr) const {
        out.clear();
        out.reserve(std::min(map.count, cap));
        score_pruned(st, cap, floor, out, [&](auto&& consider) {
            map.for_each([&](uint64_t key, uint64_t count) {
                consider(uint32_t(key >> 20), uint32_t(key & 0xFFFFFu), count);
            });
        }, floor_pruned);
    }

    static std::vector<double> above_floor(const Pairs& part, double floor) {
        std::vector<double> out;
        for (const auto& p : part)
            if (p.gain > floor) out.push_back(p.gain);
        return out;
    }

    // Shard-exclusive aggregation of lock-free worker staging, fused with pruned per-shard ranking
    // guided by a shared gain floor over the global top-kg prefix (kg = max(3*need, need+512)).
    PieceCounts select_staged(std::vector<ShardedPackedPairs::FlushScratch*>& stages, size_t need,
                              int workers) const {
        const size_t cap = std::max(need * 3 + 512, size_t(4096));
        const size_t kg = std::max(need * 3, need + 512);
        const ScoreTables st = build_tables(workers);
        GlobalGainFloor floor(kg);
        std::vector<Pairs> parts(kNumShards);
        std::vector<ShardPairsStore> stores(kNumShards);
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            size_t staged = 0;
            for (const auto* ws : stages) staged += ws->packed[s].size() + ws->big[s].size();
            if (!staged) return;
            // Staged entries repeat across workers/flushes; seed capacity from a modest estimate and grow.
            const size_t est = staged / 3 + 1;
            PackedPairMap map;
            map.init((est * 10) / 7 + 8);
            for (auto* ws : stages) {
                for (uint64_t e : ws->packed[s]) map.add(e >> 24, e & PackedPairMap::kCntMask, true);
                for (const auto& kv : ws->big[s]) map.add(kv.first, kv.second, true);
                ws->release_shard(s);
            }
            size_t pruned_g = 0;
            score_map_pruned(map, st, cap, &floor, parts[s], &pruned_g);
            if (pruned_g) floor.pruned.fetch_add(pruned_g, std::memory_order_relaxed);
            if (need) stores[s] = ShardPairsStore::capture(map);
            floor.absorb(above_floor(parts[s], floor.value()));
        });
        if (floor.pruned.load(std::memory_order_relaxed) == 0)
            return finish_parts(parts, need, workers);
        return finish_floor_checked(parts, stores, cap, kg, floor.value(), need, workers);
    }

    // Like append(), but verifies the dedup tail never needs items dropped below `tau_final`
    // (every dropped item had exact gain < tau_final; all items >= tau_final match baseline).
    // If the guard trips or pieces run short, rolls back and re-ranks the captured shard pairs
    // without floor pruning, producing the baseline-identical result.
    PieceCounts finish_floor_checked(std::vector<Pairs>& parts, std::vector<ShardPairsStore>& stores,
                                     size_t cap, size_t kg, double tau_final, size_t need0,
                                     int workers) const {
        std::vector<size_t> off(parts.size() + 1, 0);
        for (size_t i = 0; i < parts.size(); ++i) off[i + 1] = off[i] + parts[i].size();
        Pairs pairs;
        pairs.resize(off.back());
        parallel_for(parts.size(), workers, [&](size_t i, int) {
            if (!parts[i].empty()) std::copy(parts[i].begin(), parts[i].end(), pairs.begin() + off[i]);
            Pairs().swap(parts[i]);
        });
        PieceCounts result;
        bool ok = true;
        std::vector<std::string> added;
        size_t need = need0;
        if (need && !pairs.empty()) {
            const size_t k = std::min(pairs.size(), kg);
            auto mid = pairs.begin() + k;
            if (mid != pairs.end()) std::nth_element(pairs.begin(), mid, pairs.end(), *this);
            auto walk = [&](auto begin, auto end, bool guard) {
                std::sort(begin, end, *this);
                for (auto it = begin; it != end && need; ++it) {
                    if (guard && it->gain < tau_final) return false;
                    std::string piece = vocab[it->u].first + vocab[it->v].first;
                    if (!tried.insert(piece).second) continue;
                    added.push_back(piece);
                    result.emplace_back(std::move(piece), it->count);
                    --need;
                }
                return true;
            };
            ok = walk(pairs.begin(), mid, false);
            // Every retained item >= tau_final matches baseline exactly; dropped items all scored < tau_final.
            if (ok && need) ok = walk(mid, pairs.end(), true);
        }
        ok = ok && need == 0;
        if (ok) return result;
        for (const auto& p : added) tried.erase(p);
        result.clear();
        std::vector<Pairs> exact(kNumShards);
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            if (stores[s].packed.empty() && stores[s].big.empty()) return;
            Pairs& out = exact[s];
            out.reserve(std::min(stores[s].packed.size() + stores[s].big.size(), cap));
            stores[s].for_each([&](uint64_t key, uint64_t count) {
                score(out, uint32_t(key >> 20), uint32_t(key & 0xFFFFFu), count);
            });
            if (out.size() > cap) {
                std::nth_element(out.begin(), out.begin() + cap, out.end(), *this);
                out.resize(cap);
            }
            stores[s].clear();
        });
        return finish_parts(exact, need0, workers);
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
// Per-worker hash maps grow (fewer re-insertions) up to this many entries before staging.
static constexpr size_t kWorkerFlushEntries = size_t(2) << 20;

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
                     const uint32_t* __restrict meta) {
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
                if ((++added_since_check & 1023) == 0 && loc.count >= kWorkerFlushEntries)
                    ShardedPackedPairs::stage_local(loc, scratch);
                loc.add((uint64_t(u) << 20) | uint64_t(v), 1, true);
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
            if (loc.count >= kWorkerFlushEntries) ShardedPackedPairs::stage_local(loc, scratch);
        }
    }

    bool scan(const CorpusReader& corpus, PieceCounts& vocab, bool expand, Progress& prog) {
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
                    // resize() value-initializes [prev, cells); only previously written cells need clearing.
                    auto& slab = dense[tid];
                    const size_t prev = slab.size();
                    slab.resize(cells);
                    if (prev) std::fill_n(slab.data(), std::min(prev, cells), uint32_t(0));
                });
            } else {
                if (!dense.empty()) { dense.clear(); dense.shrink_to_fit(); }
                for (auto& worker : local) {
                    if (worker.pairs.empty()) worker.pairs.init(capacity);
                    else worker.pairs.clear();
                    worker.scratch.clear_all();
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
                if (use_dense) count_pairs<true>(span, tid, decoder, counts, meta.data());
                else count_pairs<false>(span, tid, decoder, counts, meta.data());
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
                ShardedPackedPairs::stage_local(worker.pairs, worker.scratch);
                worker.pairs = {};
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
        const ScoreTables st = rk.build_tables(int(nw));
        std::vector<MergeRanking::Pairs> parts(kNumShards);
        parallel_for(kNumShards, int(nw), [&](size_t s, int) {
            size_t entries = 0;
            for (const auto& tb : buckets) entries += tb[s].size();
            auto& part = parts[s];
            part.reserve(std::min(entries, cap));
            rk.score_pruned(st, cap, nullptr, part, [&](auto&& consider) {
                for (auto& tb : buckets) {
                    for (const auto& [key, c] : tb[s])
                        consider(uint32_t(key >> 20), uint32_t(key & 0xFFFFFu), c);
                    Bucket().swap(tb[s]);
                }
            });
        });
        return rk.finish_parts(parts, need, int(nw));
    }

    bool step(const CorpusReader& corpus, PieceCounts& vocab, int round, bool expand,
              PieceCounts& additions, double& compression) {
        const size_t size = vocab.size();
        const std::string stage = expand ? "Merge R" + std::to_string(round) : "Final Sync";
        {
            Progress prog(stage + " (V=" + std::to_string(size) + ")", verbose);
            if (!scan(corpus, vocab, expand, prog)) return false;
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
            if (use_dense) {
                additions = select_dense(need, rk);
            } else {
                std::vector<ShardedPackedPairs::FlushScratch*> stages;
                stages.reserve(local.size());
                for (auto& worker : local) stages.push_back(&worker.scratch);
                additions = rk.select_staged(stages, need, corpus.workers);
            }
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
        // Lock-free per-shard records: shard s holds words w ≡ s (mod kNumShards); each entry packs
        // ((w >> 8) << 20) | c (w < 2^20 ⇒ w >> 8 fits in 12 bits, c < 2^20 in 20 bits).
        std::vector<uint32_t> staged[kNumShards];
        std::vector<std::pair<uint32_t, uint64_t>> large;
        std::unordered_map<size_t, uint64_t> lengths;
    };
    std::vector<Worker> local;

    UnigramLoo(int workers, size_t vocab_size) : local(workers) {
        for (auto& row : local) row.singles.assign(vocab_size, 0);
    }

    void record(int tid, uint32_t w, uint64_t c) {
        auto& row = local[tid];
        if (c == 1) {
            ++row.singles[w];
        } else if (c < (1u << 20) && (w >> 8) < (1u << 12)) {
            row.staged[w & (kNumShards - 1)].push_back(uint32_t(((w >> 8) << 20) | c));
        } else {
            row.large.emplace_back(w, c);
        }
    }

    // Phi(w) = sum_c H(w, c) c log(C_w - c + eps). Round each repeated contribution
    // before summing so that thread assignment and hash iteration cannot affect the result.
    void finish(const std::vector<uint64_t>& counts, std::vector<double>& phi) {
        const int workers = int(local.size());
        std::vector<int64_t> repeated(counts.size(), 0);
        auto contribution = [&](uint32_t w, uint64_t c) {
            return q1e6(double(c) * std::log(double(counts[w] - c) + kLooEps));
        };
        // Sharding by word ID gives each worker exclusive access to its output cells.
        parallel_for(kNumShards, workers, [&](size_t s, int) {
            size_t n = 0;
            for (const auto& row : local) n += row.staged[s].size();
            if (!n) return;
            PackedPairMap hist;
            hist.init((n * 10) / 7 + 8);
            for (auto& row : local) {
                auto& buf = row.staged[s];
                for (uint32_t e : buf) {
                    const uint64_t w = uint64_t(e >> 20) << 8 | s;
                    hist.add((w << 20) | (e & 0xFFFFFu), 1, true);
                }
                std::vector<uint32_t>().swap(buf);
            }
            hist.for_each([&](uint64_t key, uint64_t docs) {
                repeated[key >> 20] += int64_t(docs) * contribution(uint32_t(key >> 20), key & 0xFFFFFu);
            });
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
        // Generation-stamped per-document counts (tallied inline across decode windows); LOO
        // aggregation is integer-exact, so visit order is irrelevant.
        struct DocCounts {
            std::vector<uint32_t> seen, cnt;
            uint32_t gen = 0;
            std::vector<uint32_t> touched;
        };
        std::vector<DocCounts> docs(corpus.workers);
        for (auto& d : docs) {
            d.seen.assign(vocab.size(), 0);
            d.cnt.assign(vocab.size(), 0);
        }
        auto observe = [&](ByteSpan span, int tid, TrainingDecoder& decoder, BigVec<uint32_t>*) {
            auto& d = docs[tid];
            if (++d.gen == 0) { std::fill(d.seen.begin(), d.seen.end(), 0u); d.gen = 1; }
            const uint32_t cur_gen = d.gen;
            d.touched.clear();
            size_t doc_len = 0;
            decoder.decode(trie, span, [&](const Ids& ids) {
                doc_len += ids.size();
                for (int32_t id : ids) {
                    const uint32_t w = uint32_t(id);
                    if (d.seen[w] != cur_gen) {
                        d.seen[w] = cur_gen;
                        d.cnt[w] = 1;
                        d.touched.push_back(w);
                    } else {
                        ++d.cnt[w];
                    }
                }
            });
            if (nll && doc_len) ++loo.local[tid].lengths[doc_len];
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
            // Ordered sink keeps corpus cache layout deterministic while workers finish out of order.
            std::mutex sink_m;
            std::map<size_t, PreppedBatch> waiting;
            size_t sink_next = 0;
            const bool keep_cache = corpus.cache.cached();
            auto count = [&](PreppedBatch& batch, int tid, size_t idx) {
                for (const auto& c : batch.chunks) {
                    const auto& sl = batch.slabs[c.slab];
                    initial[tid].add(std::string_view(reinterpret_cast<const char*>(sl.data() + c.off), c.len));
                }
                if (!keep_cache) return;
                std::lock_guard<std::mutex> lk(sink_m);
                waiting.emplace(idx, std::move(batch));
                for (auto it = waiting.find(sink_next); it != waiting.end(); it = waiting.find(sink_next)) {
                    corpus.cache.append_prepped(std::move(it->second));
                    waiting.erase(it);
                    ++sink_next;
                }
            };
            if (feed_texts_pipeline(corpus.texts, corpus.isolate_digits, corpus.workers, count, &prog))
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
    bp::init_nfc_fast(unicodedata.p);
    bp::PyRef m(PyModule_Create(&bp::core_module));
    if (!m || PyType_Ready(&bp::PyTokenizerType) < 0) return nullptr;
    Py_INCREF(&bp::PyTokenizerType);
    if (PyModule_AddObject(m.p, "CoreTokenizer", reinterpret_cast<PyObject*>(&bp::PyTokenizerType)) < 0) {
        Py_DECREF(&bp::PyTokenizerType);
        return nullptr;
    }
    return m.release();
}
