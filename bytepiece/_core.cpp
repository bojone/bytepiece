// BytePiece C++17 core engine and CPython extension.
// Implements XOR-addressed Double-Array Trie forward Viterbi and reservoir-based perfect
// sampling, packed flat-hash BNLM training over a bounded thread pipeline, and zero-copy mmap.
//
// Blogs:
// - https://kexue.fm/archives/9752
// - https://kexue.fm/archives/9768
// - https://kexue.fm/archives/9811

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bp {

#ifdef _PyCFunction_CAST
#define BP_CFUNC_CAST(fn) _PyCFunction_CAST(fn)
#else
#define BP_CFUNC_CAST(fn) reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(fn))
#endif

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr int32_t kPadId = 0;
constexpr int32_t kBosId = 1;
constexpr int32_t kEosId = 2;
constexpr size_t kNumMetaTokens = 3;
constexpr size_t kNumBytes = 256;
constexpr const char* kMetaPieces[kNumMetaTokens] = {"<pad>", "<bos>", "<eos>"};
constexpr char kModelMagic[] = "BPC20002";

static inline size_t align8(size_t x) { return (x + 7) & ~size_t(7); }

using Ids = std::vector<int32_t>;
using Offsets = std::vector<std::pair<int64_t, int64_t>>;

struct Call {
    PyObject* const* args;
    Py_ssize_t nargs;
    PyObject* kwnames;
};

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

static inline uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ uint64_t(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t k;
        std::memcpy(&k, p + i, 8);
        h = (h ^ mix64(k)) * 0x9e3779b97f4a7c15ULL;
    }
    if (i < n) {
        uint64_t k = 0;
        std::memcpy(&k, p + i, n - i);
        h = (h ^ mix64(k)) * 0x9e3779b97f4a7c15ULL;
    }
    return mix64(h);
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
    unsigned int hc = std::thread::hardware_concurrency();
    return hc ? static_cast<int>(hc) : 4;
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
    auto worker = [&](int tid) {
        for (size_t begin; (begin = next.fetch_add(chunk, std::memory_order_relaxed)) < n;) {
            for (size_t i = begin, end = std::min(n, begin + chunk); i < end; ++i) fn(i, tid);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& th : pool) th.join();
}

static inline uint64_t pack_ngram(uint64_t window, int len) {
    return (uint64_t(len) << 56) | (window & ((1ULL << (len * 8)) - 1));
}

static inline int ngram_len(uint64_t key) { return static_cast<int>(key >> 56); }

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

class DoubleArrayTrie {
public:
    std::vector<int32_t> base_vec, check_vec;
    std::vector<TrieVal> val_vec;
    const int32_t* base = nullptr;
    const int32_t* check = nullptr;
    const TrieVal* val = nullptr;
    std::unique_ptr<double[]> fwd_score;
    size_t size = 0;
    int32_t max_len = 1;
    double min_score = 0.0;
    bool xor_padded = false;
    RootEntry root[kNumBytes];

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
        set_view(nullptr, nullptr, nullptr, 0, 1);
    }

    bool empty() const { return size == 0 || val == nullptr; }
    size_t nbytes() const { return align8(size * sizeof(int32_t)) * 2 + align8(size * sizeof(TrieVal)); }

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
        size_t cap = std::max<size_t>(512, entries.size() * 2);
        base_vec.assign(cap, 0);
        check_vec.assign(cap, -1);
        val_vec.assign(cap, TrieVal{});
        check_vec[0] = 0;

        struct Frame { int32_t node; size_t lo, hi; uint32_t depth; };
        struct Child { uint8_t byte; size_t lo, hi; };
        std::vector<Frame> stack{{0, 0, entries.size(), 0}};
        std::vector<Child> children;
        size_t first_free = 1;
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

            size_t pos = first_free, cand = 0;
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
                ++pos;
            }
            base_vec[node] = int32_t(cand);
            max_base = std::max(max_base, uint32_t(cand));
            for (size_t k = children.size(); k-- > 0;) {
                int32_t child = int32_t(cand ^ children[k].byte);
                check_vec[child] = node;
                stack.push_back({child, children[k].lo, children[k].hi, depth + 1});
            }
            while (first_free < cap && check_vec[first_free] != -1) ++first_free;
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

// One-byte backpointers can store piece lengths up to 255 bytes.
constexpr int32_t kMaxCompactPieceLength = std::numeric_limits<uint8_t>::max();
// Bound the scratch space used by the faster, four-byte backpointers.
constexpr int32_t kMaxPackedBacktrackInputBytes = 64 * 1024;
// Packed backpointers store an 8-bit length and a 24-bit trie node index.
constexpr uint32_t kBacktrackNodeMask = (1u << 24) - 1;

struct Segmentation {
    std::vector<double> ring;
    std::vector<int32_t> best_node;
    std::vector<uint8_t> best_len;
    size_t mask = 0;

    void prepare(int32_t n, int32_t max_len, bool compact) {
        size_t r = 1;
        while (r < size_t(max_len) + 1) r <<= 1;
        if (ring.size() != r) {
            ring.resize(r);
            mask = r - 1;
        }
        std::fill_n(ring.begin(), r, NEG_INF);
        ring[0] = 0.0;
        if (compact) {
            if (best_len.size() < size_t(n + 1)) best_len.resize(n + 1);
        } else if (best_node.size() < size_t(n + 1)) {
            best_node.resize(n + 1);
        }
    }
};

struct ReverseNode {
    double score;
    int32_t parent;
    int32_t base;
};

struct ReverseTrie {
    int32_t max_len = 0;
    size_t ring_size = 1;
    RootEntry root[kNumBytes];
    std::vector<ReverseNode> nodes;
    std::vector<int32_t> ids;
    std::vector<int32_t> pairs;

    bool empty() const { return nodes.empty(); }

    void build(TrieEntries reversed_entries) {
        DoubleArrayTrie trie;
        trie.build(std::move(reversed_entries));
        max_len = trie.max_len;
        while (ring_size <= size_t(max_len)) ring_size <<= 1;
        std::copy_n(trie.root, kNumBytes, root);
        nodes.resize(trie.size);
        ids.resize(trie.size);
        for (size_t i = 0; i < trie.size; ++i) {
            nodes[i] = {trie.fwd_score[i], trie.check[i], trie.base[i]};
            ids[i] = trie.val[i].id;
        }
        pairs.resize(kNumBytes * kNumBytes, -1);
        for (size_t b = 0; b < kNumBytes; ++b) {
            if (!root[b].has_long) continue;
            for (size_t c = 0; c < kNumBytes; ++c)
                pairs[b * kNumBytes + c] = trie.step(root[b].node, uint8_t(c));
        }
    }
};

template <bool Compact, bool WithOffsets>
static int32_t viterbi_decode(const ReverseTrie& trie, const uint8_t* text, int32_t n,
                              Segmentation& seg, Ids& out, Offsets* offsets,
                              int64_t byte_base, bool last) {
    if (n <= 0) return 0;
    if constexpr (Compact) {
        if (seg.best_len.size() <= size_t(n)) seg.best_len.resize(size_t(n) + 1);
    } else if (seg.best_node.size() <= size_t(n)) {
        seg.best_node.resize(size_t(n) + 1);
    }
    uint8_t* __restrict best_len = seg.best_len.data();
    auto* __restrict best_node = reinterpret_cast<uint32_t*>(seg.best_node.data());
    const auto* nodes = trie.nodes.data();
    const auto* pairs = trie.pairs.data();
    const size_t ring_size = trie.ring_size;
    const size_t mask = ring_size - 1;
    // Mirroring the ring makes all incoming scores addressable relative to prefix.
    double ring[2 * (kMaxCompactPieceLength + 1)];
    ring[0] = ring[ring_size] = 0.0;
    auto remember = [&](int32_t e, int32_t len, int32_t node) {
        if constexpr (Compact) best_len[e] = uint8_t(len);
        else best_node[e] = (uint32_t(len) << 24) | (uint32_t(node) & kBacktrackNodeMask);
    };

    const auto& first = trie.root[text[0]];
    ring[1] = ring[1 + ring_size] = first.id >= 0 ? 0.0 + first.score : NEG_INF;
    remember(1, 1, first.node);
    auto scan = [&](int32_t begin, int32_t end, auto at_start) {
        for (int32_t e = begin; e <= end; ++e) {
            const double* prefix = ring + ring_size + (size_t(e - 1) & mask);
            const auto& root = trie.root[text[e - 1]];
            double best = root.id >= 0 ? *prefix + root.score : NEG_INF;
            int32_t best_piece = 1;
            int32_t winner = root.node;
            int32_t node = pairs[(size_t(text[e - 1]) << 8) | text[e - 2]];
            for (int32_t len = 2; node >= 0; ++len) {
                const auto& entry = nodes[node];
                const double candidate = prefix[1 - len] + entry.score;
                // Longest wins ties, matching start-to-end Viterbi's earliest start.
                if (candidate >= best) {
                    best = candidate;
                    best_piece = len;
                    winner = node;
                }
                if (at_start(e, len)) break;
                const uint32_t next = uint32_t(entry.base) ^ text[e - len - 1];
                if (nodes[next].parent != node) break;
                node = int32_t(next);
            }
            const size_t dest = size_t(e) & mask;
            ring[dest] = ring[dest + ring_size] = best;
            remember(e, best_piece, winner);
        }
    };
    const int32_t prologue = std::min(n, trie.max_len);
    scan(2, prologue, [](int32_t e, int32_t len) { return e == len; });
    scan(prologue + 1, n, [](int32_t, int32_t) { return false; });
    if (ring[size_t(n) & mask] == NEG_INF) return -1;

    auto len_at = [&](int32_t e) {
        if constexpr (Compact) return int32_t(best_len[e]);
        else return int32_t(best_node[e] >> 24);
    };
    int32_t end_pos = n;
    if (!last) {
        while (end_pos > n - trie.max_len) end_pos -= len_at(end_pos);
    }
    const size_t old_size = out.size();
    for (int32_t e = end_pos; e > 0;) {
        const int32_t s = e - len_at(e);
        int32_t id;
        if constexpr (Compact) {
            id = trie.root[text[s]].id;
            if (s + 1 < e) {
                int32_t node = pairs[(size_t(text[e - 1]) << 8) | text[e - 2]];
                for (int32_t i = e - 3; i >= s; --i) node = int32_t(uint32_t(nodes[node].base) ^ text[i]);
                id = trie.ids[node];
            }
        } else {
            id = trie.ids[best_node[e] & kBacktrackNodeMask];
        }
        out.push_back(id);
        if constexpr (WithOffsets) offsets->emplace_back(byte_base + s, byte_base + e);
        e = s;
    }
    std::reverse(out.begin() + old_size, out.end());
    if constexpr (WithOffsets) std::reverse(offsets->end() - (out.size() - old_size), offsets->end());
    return end_pos;
}

template <bool Sample, bool Reverse = true, bool Checked = true, bool WithOffsets = false>
static int32_t unigram_decode(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                              Segmentation& seg, Ids& out, Offsets* offsets = nullptr, int64_t base = 0,
                              double alpha = -1.0, SplitMix64* rng = nullptr, bool last = true) {
    if (n <= 0) return 0;
    const bool compact = trie.max_len <= kMaxCompactPieceLength;
    seg.prepare(n, trie.max_len, compact);
    if constexpr (Sample) {
        if (trie.min_score < 0.0) alpha = std::min(alpha, 1e300 / -trie.min_score);
    }
    double* __restrict ring = seg.ring.data();
    const size_t mask = seg.mask;
    uint8_t* __restrict best_len = compact ? seg.best_len.data() : nullptr;
    int32_t* __restrict best_node = compact ? nullptr : seg.best_node.data();
    const double* __restrict fwd_score = trie.fwd_score.get();
    const int32_t max_len = trie.max_len;

    auto scan = [&](int32_t begin, int32_t end, auto limit_of) {
        for (int32_t s = begin; s < end; ++s) {
            const size_t cur = size_t(s) & mask;
            const double prefix_score = ring[cur];
            ring[cur] = NEG_INF;
            auto set_best = [&](int32_t e, int32_t node) {
                if (best_len) best_len[e] = uint8_t(e - s);
                else best_node[e] = node;
            };
            auto relax = [&](int32_t e, int32_t node, double piece_score) {
                const double sc = prefix_score + (Sample ? alpha : 1.0) * piece_score;
                double& dst = ring[size_t(e) & mask];
                if constexpr (Sample) {
                    const double old = dst;
                    if (old == NEG_INF) {
                        dst = sc;
                        set_best(e, node);
                    } else {
                        const double hi = std::max(old, sc);
                        const double r = std::exp(std::min(old, sc) - hi);
                        dst = hi + std::log1p(r);
                        if (rng->uniform() * (1.0 + r) < (sc > old ? 1.0 : r)) set_best(e, node);
                    }
                } else if (sc > dst) {
                    dst = sc;
                    set_best(e, node);
                }
            };
            const RootEntry& r = trie.root[text[s]];
            if (r.id >= 0) relax(s + 1, r.node, r.score);
            const uint8_t* p = text + s + 1;
            const uint8_t* limit = limit_of(s);
            if (!r.has_long || p >= limit) continue;
            uint32_t next = uint32_t(r.base) ^ *p;
            if ((Checked && next >= trie.size) || trie.check[next] != r.node) continue;
            int32_t node = int32_t(next);
            if (fwd_score[node] != NEG_INF) relax(s + 2, node, fwd_score[node]);
            for (int32_t e = s + 3; ++p < limit; ++e) {
                node = trie.step<Checked>(node, *p);
                if (node < 0) break;
                if (fwd_score[node] != NEG_INF) relax(e, node, fwd_score[node]);
            }
        }
    };
    const int32_t safe_end = std::max(0, n - max_len + 1);
    scan(0, safe_end, [&](int32_t s) { return text + s + max_len; });
    scan(safe_end, n, [&](int32_t) { return text + n; });
    if (ring[size_t(n) & mask] == NEG_INF) return -1;
    auto len_at = [&](int32_t e) {
        return best_len ? int32_t(best_len[e]) : int32_t(trie.val[best_node[e]].len);
    };
    int32_t end_pos = n;
    if (!last) {
        while (end_pos > n - max_len) end_pos -= len_at(end_pos);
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
    if constexpr (Reverse) {
        std::reverse(out.begin() + old_size, out.end());
        if constexpr (WithOffsets) std::reverse(offsets->end() - (out.size() - old_size), offsets->end());
    }
    return end_pos;
}

static PyObject* g_nfc_func = nullptr;
static PyObject* g_nfc_name = nullptr;

struct Utf8Text {
    const char* data = nullptr;
    size_t len = 0;
    PyRef owner;

    bool init(PyObject* obj) {
        if (PyBytes_Check(obj)) {
            data = PyBytes_AS_STRING(obj);
            len = size_t(PyBytes_GET_SIZE(obj));
            return true;
        }
        if (!PyUnicode_Check(obj)) return fail("text must be str or bytes", PyExc_TypeError);
        if (!PyUnicode_IS_ASCII(obj)) {
            owner = PyRef(PyObject_CallFunctionObjArgs(g_nfc_func, g_nfc_name, obj, nullptr));
            if (!owner) return false;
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
    bool add_bos = false, add_eos = false, want_offsets = false, split_special = false;
    int64_t max_length = -1;
    const uint8_t* allowed_mask = nullptr;
    const uint8_t* disallowed_mask = nullptr;
};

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

struct BinWriter {
    char* base;
    size_t pos = sizeof(BinHeader);

    template <typename T>
    T* put(const T* src, size_t count) {
        T* dst = reinterpret_cast<T*>(base + pos);
        if (src && count) std::memcpy(dst, src, count * sizeof(T));
        pos += align8(count * sizeof(T));
        return dst;
    }

    void put_trie(const DoubleArrayTrie& t) {
        put(t.base, t.size);
        put(t.check, t.size);
        put(t.val, t.size);
    }
};

struct BinReader {
    const uint8_t* base;
    size_t size, pos = sizeof(BinHeader);
    bool ok = true;

    template <typename T>
    const T* take(size_t count) {
        if (!ok || pos > size || count > (size - pos) / sizeof(T)) {
            ok = false;
            return nullptr;
        }
        const T* p = reinterpret_cast<const T*>(base + pos);
        pos += align8(count * sizeof(T));
        ok = pos <= size;
        return p;
    }

    void take_trie(DoubleArrayTrie& t, size_t n, int32_t ml) {
        const auto* b = take<int32_t>(n);
        const auto* c = take<int32_t>(n);
        const auto* v = take<TrieVal>(n);
        t.reset();
        t.set_view(b, c, v, n, ml);
    }
};

static inline bool is_space_byte(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

struct TokenizerCore {
    DoubleArrayTrie trie, special_trie;
    ReverseTrie reversed_trie;
    std::deque<std::string> owned_strings;
    std::vector<PieceSlot> pieces;
    std::vector<PyObject*> py_pieces, py_ids;
    std::vector<double> scores;
    std::unordered_map<std::string_view, int32_t> piece2id;
    bool piece2id_ready = false;
    std::vector<AddedToken> added_tokens;
    std::map<std::string, int32_t, std::less<>> added_str2idx;
    std::vector<uint8_t> is_special_id;
    bool special_first_byte[256] = {false};
    int special_first_count = 0;
    char special_first_char = 0;
    PyObject* buffer_owner = nullptr;
    mutable std::atomic<uint64_t> rng_state{clock_seed()};

    ~TokenizerCore() {
        for (PyObject* p : py_pieces) Py_XDECREF(p);
        for (PyObject* p : py_ids) Py_XDECREF(p);
        Py_XDECREF(buffer_owner);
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
        PyRef seq(PySequence_Fast(items, "items must be a sequence of (bytes, id, score)"));
        if (!seq) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
        TrieEntries entries;
        entries.reserve(n);
        size_t vocab = kNumMetaTokens;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* tup = PySequence_Fast_GET_ITEM(seq.p, i);
            if (!PyTuple_Check(tup)) return fail("each item must be a (bytes, id, score) tuple", PyExc_TypeError);
            Py_buffer p{};
            int id = 0;
            double sc = 0.0;
            if (!PyArg_ParseTuple(tup, "y*id:items", &p, &id, &sc)) return false;
            if (!std::isfinite(sc)) {
                PyBuffer_Release(&p);
                return fail("piece score must be finite");
            }
            if (id >= static_cast<int>(kNumMetaTokens) && p.len > 0) {
                vocab = std::max(vocab, size_t(id) + 1);
                entries.emplace_back(std::string(static_cast<char*>(p.buf), p.len),
                                     TrieVal{sc, id, uint32_t(p.len)});
            }
            PyBuffer_Release(&p);
        }
        resize_vocab(vocab);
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
        // Models with longer pieces use forward Viterbi with full-width node backpointers.
        if (trie.max_len > 1 && trie.max_len <= kMaxCompactPieceLength) {
            TrieEntries reversed;
            reversed.reserve(pieces.size() - kNumMetaTokens);
            for (size_t i = kNumMetaTokens; i < pieces.size(); ++i) {
                const auto& p = pieces[i];
                if (!p.len || p.is_str) continue;
                if (p.len > uint32_t(trie.max_len) || !std::isfinite(scores[i])) return;
                std::string key(p.ptr, p.len);
                std::reverse(key.begin(), key.end());
                reversed.emplace_back(std::move(key), TrieVal{scores[i], int32_t(i), p.len});
            }
            if (!reversed.empty()) reversed_trie.build(std::move(reversed));
        }
    }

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

    template <bool WithOffsets>
    int32_t decode_chunk(const uint8_t* bytes, int32_t n, bool last, int64_t base, const EncodeParams& params,
                         SplitMix64& rng, Segmentation& seg, Ids& out, Offsets* offs) const {
        if (params.alpha < 0 && !reversed_trie.empty()) {
            // Both layouts decode the whole segment. The length-only layout also
            // handles trie node indices too large for the packed representation.
            if (n <= kMaxPackedBacktrackInputBytes && reversed_trie.nodes.size() <= size_t(kBacktrackNodeMask) + 1)
                return viterbi_decode<false, WithOffsets>(reversed_trie, bytes, n, seg, out, offs, base, last);
            return viterbi_decode<true, WithOffsets>(reversed_trie, bytes, n, seg, out, offs, base, last);
        }
        if (trie.xor_padded) {
            return params.alpha < 0
                ? unigram_decode<false, true, false, WithOffsets>(trie, bytes, n, seg, out, offs, base, params.alpha, &rng, last)
                : unigram_decode<true, true, false, WithOffsets>(trie, bytes, n, seg, out, offs, base, params.alpha, &rng, last);
        }
        return params.alpha < 0
            ? unigram_decode<false, true, true, WithOffsets>(trie, bytes, n, seg, out, offs, base, params.alpha, &rng, last)
            : unigram_decode<true, true, true, WithOffsets>(trie, bytes, n, seg, out, offs, base, params.alpha, &rng, last);
    }

    int segment_range(const char* text, size_t n, size_t byte_base, const EncodeParams& params,
                      SplitMix64& rng, Ids& out, Offsets& offsets) const {
        constexpr size_t kMaxSegmentBytes = 1 << 30;
        thread_local Segmentation seg;
        for (size_t pos = 0; pos < n;) {
            const int32_t chunk_len = int32_t(std::min(kMaxSegmentBytes, n - pos));
            const bool last = pos + size_t(chunk_len) == n;
            const auto* bytes = reinterpret_cast<const uint8_t*>(text + pos);
            const int64_t base = int64_t(byte_base + pos);
            int32_t used = params.want_offsets
                ? decode_chunk<true>(bytes, chunk_len, last, base, params, rng, seg, out, &offsets)
                : decode_chunk<false>(bytes, chunk_len, last, base, params, rng, seg, out, nullptr);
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

    PyObject* serialize() const {
        const uint32_t num_pieces = uint32_t(pieces.size());
        const uint32_t num_special = uint32_t(added_tokens.size());
        uint64_t blob_size = 0;
        for (const auto& p : pieces) blob_size += p.len;
        const size_t total = sizeof(BinHeader) + align8(num_pieces * sizeof(uint32_t)) +
                             align8(num_pieces * sizeof(uint8_t)) + align8(num_pieces * sizeof(double)) +
                             align8(blob_size) + align8(num_special * sizeof(BinSpecMeta)) +
                             trie.nbytes() + special_trie.nbytes();

        PyRef out(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total)));
        if (!out) return nullptr;
        char* buf = PyBytes_AS_STRING(out.p);
        std::memset(buf, 0, total);

        BinHeader hdr{};
        std::memcpy(hdr.magic, kModelMagic, sizeof(hdr.magic));
        hdr.version = 2;
        hdr.flags = num_special > 0 ? 1 : 0;
        hdr.num_pieces = num_pieces;
        hdr.num_special = num_special;
        hdr.trie_size = trie.size;
        hdr.trie_max_len = uint32_t(trie.max_len);
        hdr.special_trie_max_len = uint32_t(special_trie.max_len);
        hdr.special_trie_size = special_trie.size;
        hdr.blob_size = blob_size;
        std::memcpy(buf, &hdr, sizeof(hdr));

        BinWriter w{buf};
        auto* lens = w.put<uint32_t>(nullptr, num_pieces);
        auto* is_str = w.put<uint8_t>(nullptr, num_pieces);
        auto* sc = w.put<double>(nullptr, num_pieces);
        char* blob = w.put<char>(nullptr, blob_size);
        auto* smeta = w.put<BinSpecMeta>(nullptr, num_special);
        for (uint32_t i = 0, bpos = 0; i < num_pieces; ++i) {
            lens[i] = pieces[i].len;
            is_str[i] = pieces[i].is_str;
            sc[i] = scores[i];
            std::memcpy(blob + bpos, pieces[i].ptr, pieces[i].len);
            bpos += pieces[i].len;
        }
        for (uint32_t k = 0; k < num_special; ++k) {
            const AddedToken& st = added_tokens[k];
            uint8_t flags = (st.atomic ? kFlagAtomic : 0) | (st.special ? kFlagSpecial : 0);
            smeta[k] = {st.id, int32_t(k), uint8_t(st.lstrip), uint8_t(st.rstrip), flags, 0};
        }
        w.put_trie(trie);
        w.put_trie(special_trie);
        return out.release();
    }

    bool load_binary(const uint8_t* data, size_t size, PyObject* owner) {
        if (size < sizeof(BinHeader)) return fail("invalid binary model: truncated header");
        BinHeader hdr;
        std::memcpy(&hdr, data, sizeof(hdr));
        if (std::memcmp(hdr.magic, kModelMagic, sizeof(hdr.magic)) != 0 || hdr.version != 2 ||
            hdr.num_pieces < kNumMetaTokens)
            return fail("invalid or unsupported binary model format");
        BinReader r{data, size};
        const auto* lens = r.take<uint32_t>(hdr.num_pieces);
        const auto* is_str = r.take<uint8_t>(hdr.num_pieces);
        const auto* sc = r.take<double>(hdr.num_pieces);
        const char* blob = r.take<char>(hdr.blob_size);
        const auto* smeta = r.take<BinSpecMeta>(hdr.num_special);
        r.take_trie(trie, hdr.trie_size, int32_t(hdr.trie_max_len));
        r.take_trie(special_trie, hdr.special_trie_size, int32_t(hdr.special_trie_max_len));
        if (!r.ok) return fail("corrupted binary model: section out of bounds");

        resize_vocab(hdr.num_pieces);
        scores.assign(sc, sc + hdr.num_pieces);
        uint64_t bpos = 0;
        for (uint32_t i = 0; i < hdr.num_pieces; ++i) {
            if (lens[i] > hdr.blob_size - bpos) return fail("corrupted binary model: piece blob overflow");
            pieces[i] = {blob + bpos, lens[i], is_str[i] != 0};
            bpos += lens[i];
        }

        invalidate_added();
        build_accelerators();
        for (uint32_t k = 0; k < hdr.num_special; ++k) {
            int32_t id = smeta[k].token_id;
            if (id < 0 || uint32_t(id) >= hdr.num_pieces || pieces[id].len == 0)
                return fail("corrupted binary model: bad special token");
            uint8_t flags = smeta[k].flags ? smeta[k].flags : (kFlagAtomic | kFlagSpecial);
            register_added({std::string(pieces[id].ptr, pieces[id].len), id,
                            smeta[k].lstrip != 0, smeta[k].rstrip != 0,
                            (flags & kFlagAtomic) != 0, (flags & kFlagSpecial) != 0});
        }
        Py_XDECREF(buffer_owner);
        buffer_owner = owner;
        Py_XINCREF(buffer_owner);
        return true;
    }
};

struct PyTokenizer {
    PyObject_HEAD
    TokenizerCore* core;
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
    case 'i': return set_number<long>(obj, dst, PyLong_AsLong);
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

template <typename T>
static PyObject* py_alloc(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<T*>(type->tp_alloc(type, 0));
    if (self) self->core = nullptr;
    return reinterpret_cast<PyObject*>(self);
}

template <typename T>
static void py_dealloc(T* self) {
    delete self->core;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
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
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    PyRef out(PyList_New(n));
    if (!out) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = fn(PySequence_Fast_GET_ITEM(seq.p, i));
        if (!item) return nullptr;
        PyList_SET_ITEM(out.p, i, item);
    }
    return out.release();
}

static PyTypeObject make_type(const char* name, Py_ssize_t size, destructor dealloc, initproc init,
                              newfunc new_fn, PyMethodDef* methods, PyGetSetDef* getset = nullptr,
                              int flags = Py_TPFLAGS_DEFAULT) {
    PyTypeObject t{PyVarObject_HEAD_INIT(nullptr, 0)};
    t.tp_name = name;
    t.tp_basicsize = size;
    t.tp_dealloc = dealloc;
    t.tp_flags = flags;
    t.tp_methods = methods;
    t.tp_getset = getset;
    t.tp_init = init;
    t.tp_new = new_fn;
    return t;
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

static PyObject* offsets_to_pylist(const Offsets& offsets) {
    return vec_to_list(offsets, [](const auto& p) -> PyObject* {
        PyRef tup(PyTuple_New(2)), s(PyLong_FromLongLong(p.first)), e(PyLong_FromLongLong(p.second));
        if (!tup || !s || !e) return nullptr;
        PyTuple_SET_ITEM(tup.p, 0, s.release());
        PyTuple_SET_ITEM(tup.p, 1, e.release());
        return tup.release();
    });
}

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
    long num_threads = -1;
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

enum EncodeMode { kTokenize = 1, kBatch = 2, kFlat = 4 };

template <int Mode>
static PyObject* py_encode(PyTokenizer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    constexpr bool is_tokenize = (Mode & kTokenize) != 0;
    constexpr bool is_batch = (Mode & kBatch) != 0;
    constexpr bool is_flat = (Mode & kFlat) != 0;
    if (!need_args(nargs, is_batch ? "missing 'texts'" : "missing 'text'")) return nullptr;
    TokenizerCore* core = self->core;
    ParsedEncodeArgs pa;
    if (!pa.parse(core, is_batch, is_tokenize, {args, nargs, kwnames})) return nullptr;
    auto to_py = [&](const Ids& ids) {
        return vec_to_list(ids, [&](int32_t id) {
            return is_tokenize ? core->get_py_piece(id) : core->get_py_id(id);
        });
    };

    if constexpr (!is_batch) {
        Utf8Text text;
        if (!text.init(args[0])) return nullptr;
        thread_local Ids ids;
        thread_local Offsets offsets;
        EncodeError err;
        int rc = core->encode_text(text.data, text.len, pa.params, core->next_seed(), ids, offsets, &err);
        if (rc != kOk) {
            err.status = rc;
            return make_encode_error(core, err);
        }
        PyRef res(to_py(ids));
        if (pa.params.want_offsets) return pack_pair(res.release(), offsets_to_pylist(offsets));
        if (res && pa.iter) return PyObject_GetIter(res.p);
        return res.release();
    } else {
        PyRef seq(PySequence_Fast(args[0], "texts must be a sequence"));
        if (!seq) return nullptr;
        const size_t n = size_t(PySequence_Fast_GET_SIZE(seq.p));
        std::vector<Utf8Text> texts(n);
        thread_local std::vector<Ids> results;
        thread_local std::vector<Offsets> all_offsets;
        thread_local std::vector<EncodeError> errors;
        if (results.size() < n) results.resize(n);
        if (all_offsets.size() < n) all_offsets.resize(n);
        errors.assign(n, EncodeError{});
        Ids* res_ptr = results.data();
        Offsets* off_ptr = all_offsets.data();
        EncodeError* err_ptr = errors.data();
        size_t total_bytes = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!texts[i].init(PySequence_Fast_GET_ITEM(seq.p, i))) return nullptr;
            total_bytes += texts[i].len;
        }
        Py_CLEAR(seq.p);

        const int want_threads = pa.num_threads <= 0 ? default_threads() : static_cast<int>(pa.num_threads);
        const int n_threads = std::min<int>(want_threads, std::min<size_t>(n, total_bytes / 16384 + 1));
        const uint64_t batch_seed = core->next_seed();
        std::atomic<int> status{kOk};
        {
            AllowThreads gil;
            parallel_for(n, n_threads, [&](size_t i, int) {
                if (status.load(std::memory_order_relaxed) != kOk) return;
                int rc = core->encode_text(texts[i].data, texts[i].len, pa.params,
                                           TokenizerCore::derive_seed(batch_seed, i), res_ptr[i],
                                           off_ptr[i], &err_ptr[i]);
                if (rc != kOk) {
                    err_ptr[i].status = rc;
                    status.store(rc, std::memory_order_relaxed);
                }
            });
        }
        if (status.load() != kOk) {
            for (size_t i = 0; i < n; ++i) {
                if (err_ptr[i].status != kOk) return make_encode_error(core, err_ptr[i], int64_t(i));
            }
        }

        if constexpr (is_flat) {
            thread_local std::vector<int64_t> offsets;
            offsets.assign(n + 1, 0);
            for (size_t i = 0; i < n; ++i) offsets[i + 1] = offsets[i] + int64_t(res_ptr[i].size());
            PyRef buf(PyByteArray_FromStringAndSize(nullptr, offsets[n] * static_cast<Py_ssize_t>(sizeof(int32_t))));
            if (!buf) return nullptr;
            int32_t* dst = reinterpret_cast<int32_t*>(PyByteArray_AS_STRING(buf.p));
            const int64_t* off64 = offsets.data();
            {
                AllowThreads gil;
                parallel_for(n, n_threads, [&](size_t i, int) {
                    if (!res_ptr[i].empty())
                        std::memcpy(dst + off64[i], res_ptr[i].data(), res_ptr[i].size() * sizeof(int32_t));
                });
            }
            PyObject* off_buf = PyByteArray_FromStringAndSize(
                reinterpret_cast<const char*>(off64), (n + 1) * static_cast<Py_ssize_t>(sizeof(int64_t)));
            return pack_pair(buf.release(), off_buf);
        } else {
            PyRef out(vec_to_list(res_ptr, n, to_py));
            if (!out || !pa.params.want_offsets) return out.release();
            auto to_offsets = [](const Offsets& o) { return offsets_to_pylist(o); };
            return pack_pair(out.release(), vec_to_list(off_ptr, n, to_offsets));
        }
    }
}

static PyObject* decode_ids_impl(TokenizerCore* core, PyObject* ids_obj, bool skip_special, const char* errors) {
    PyRef seq(PySequence_Fast(ids_obj, "ids must be an iterable of token ids"));
    if (!seq) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    PyObject* const* items = PySequence_Fast_ITEMS(seq.p);
    std::string buf;
    buf.reserve(size_t(n) * 3);
    for (Py_ssize_t i = 0; i < n; ++i) {
        long id = PyLong_AsLong(items[i]);
        if (id == -1 && PyErr_Occurred()) return nullptr;
        if (id < 0 || size_t(id) >= core->pieces.size())
            return py_err(PyExc_IndexError, "token id out of range");
        if (!skip_special || (id >= int32_t(kNumMetaTokens) && !core->is_special_id[id]))
            buf.append(core->pieces[id].ptr, core->pieces[id].len);
    }
    return PyUnicode_DecodeUTF8(buf.data(), buf.size(), errors);
}

template <bool IsBatch>
static PyObject* PyTokenizer_decode(PyTokenizer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (!need_args(nargs, IsBatch ? "decode_batch() missing 'batch'" : "decode() missing 'ids'")) return nullptr;
    bool skip_special = true;
    PyObject* err = nullptr;
    if (!parse_args({args, nargs, kwnames}, {{"skip_special_tokens", &skip_special, 'b'}, {"errors", &err, 'O'}}, nargs))
        return nullptr;
    const char* errors = err ? PyUnicode_AsUTF8(err) : "ignore";
    if (!errors) return nullptr;
    if constexpr (!IsBatch) return decode_ids_impl(self->core, args[0], skip_special, errors);
    return map_sequence(args[0], "batch must be a sequence of id sequences", [&](PyObject* ids) {
        return decode_ids_impl(self->core, ids, skip_special, errors);
    });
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
    Py_buffer view;
    if (PyObject_GetBuffer(buf_obj, &view, PyBUF_CONTIG_RO) < 0) return nullptr;
    auto core = std::make_unique<TokenizerCore>();
    bool ok = core->load_binary(reinterpret_cast<const uint8_t*>(view.buf), size_t(view.len), buf_obj);
    PyBuffer_Release(&view);
    if (!ok) return nullptr;
    delete self->core;
    self->core = core.release();
    Py_RETURN_NONE;
}

static PyObject* PyTokenizer_from_bytes(PyObject* cls, PyObject* buf_obj) {
    PyRef self(py_alloc<PyTokenizer>(reinterpret_cast<PyTypeObject*>(cls), nullptr, nullptr));
    if (!self) return nullptr;
    PyRef res(PyTokenizer_load_buffer(reinterpret_cast<PyTokenizer*>(self.p), buf_obj));
    return res ? self.release() : nullptr;
}

static PyObject* PyTokenizer_get_vocab_size(PyTokenizer* self, void*) {
    return PyLong_FromSize_t(self->core->pieces.size());
}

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
    {"set_seed", BP_CFUNC_CAST(PyTokenizer_set_seed), METH_O, nullptr},
    {"_set_added_tokens", BP_CFUNC_CAST(PyTokenizer_set_added_tokens), METH_O, nullptr},
    {"get_added_tokens", BP_CFUNC_CAST(PyTokenizer_get_added_tokens), METH_NOARGS, nullptr},
    {"is_special_token_id", BP_CFUNC_CAST(PyTokenizer_is_special_token_id), METH_O, nullptr},
    {"to_bytes", BP_CFUNC_CAST(PyTokenizer_to_bytes), METH_NOARGS, nullptr},
    {"_load_buffer", BP_CFUNC_CAST(PyTokenizer_load_buffer), METH_O, nullptr},
    {"from_bytes", BP_CFUNC_CAST(PyTokenizer_from_bytes), METH_O | METH_CLASS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyGetSetDef PyTokenizer_getset[] = {
    {"vocab_size", reinterpret_cast<getter>(PyTokenizer_get_vocab_size), nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

static PyTypeObject PyTokenizerType = make_type(
    "bytepiece._core.CoreTokenizer", sizeof(PyTokenizer),
    reinterpret_cast<destructor>(py_dealloc<PyTokenizer>), reinterpret_cast<initproc>(PyTokenizer_init),
    py_alloc<PyTokenizer>,
    PyTokenizer_methods, PyTokenizer_getset, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE);

static inline double bits_to_double(uint64_t u) {
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

static inline uint64_t double_to_bits(double d) {
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
}

constexpr int kNumShards = 256;
constexpr size_t LOCAL_NGRAM_CAP = 1 << 17;
constexpr size_t LOCAL_PIECE_CAP = 1 << 16;

template <typename Entry>
struct FlatMap {
    using value_type = Entry;
    std::vector<Entry> table;
    size_t mask = 0, count = 0, grow_limit = 0;

    FlatMap() = default;
    explicit FlatMap(size_t cap) { init(cap); }

    bool empty() const { return table.empty(); }
    static size_t shard_of(const Entry& e) { return Entry::shard_of(e); }

    template <typename F>
    void for_each(F&& fn) const {
        for (const Entry& e : table) {
            if (e.occupied()) fn(e);
        }
    }

    void init(size_t cap) {
        size_t c = 256;
        while (c < cap) c <<= 1;
        table.assign(c, Entry{});
        mask = c - 1;
        count = 0;
        grow_limit = (c * 7) / 10;
    }

    void clear() {
        table.assign(table.size(), Entry{});
        count = 0;
    }

    template <typename Key>
    inline size_t find_slot(const Key& k, uint64_t h) const {
        size_t idx = Entry::probe(h) & mask;
        while (table[idx].occupied() && !table[idx].matches(k, h)) idx = (idx + 1) & mask;
        return idx;
    }

    void rehash(size_t new_cap) {
        std::vector<Entry> old = std::move(table);
        init(new_cap);
        for (const Entry& e : old) {
            if (e.occupied()) {
                size_t idx = e.slot_hash() & mask;
                while (table[idx].occupied()) idx = (idx + 1) & mask;
                table[idx] = e;
                ++count;
            }
        }
    }

    template <typename Key, typename Factory>
    inline void put(const Key& k, uint64_t h, uint64_t delta, bool check_grow, Factory&& make) {
        if (check_grow && count >= grow_limit) rehash(table.size() * 2);
        size_t idx = find_slot(k, h);
        if (table[idx].occupied()) table[idx].count += delta;
        else {
            table[idx] = make();
            ++count;
        }
    }
};

struct U64Entry {
    uint64_t key = 0, count = 0;
    bool occupied() const { return key != 0; }
    static size_t probe(uint64_t h) { return mix64(h); }
    size_t slot_hash() const { return mix64(key); }
    bool matches(uint64_t k, uint64_t) const { return key == k; }
    static size_t shard_of(const U64Entry& e) { return mix64(e.key) >> 56; }
};

struct FlatU64Map : FlatMap<U64Entry> {
    using FlatMap::FlatMap;
    using FlatMap<U64Entry>::shard_of;
    static size_t shard_of(uint64_t key) { return mix64(key) >> 56; }
    void merge(const U64Entry& e) { insert_or_add(e.key, e.count); }
    void insert_or_add(uint64_t key, uint64_t delta) { put(key, key, delta, true, [&] { return U64Entry{key, delta}; }); }
    inline void add_fast(uint64_t key) { put(key, key, 1, false, [&] { return U64Entry{key, 1}; }); }
    inline const uint64_t* find(uint64_t key) const {
        size_t idx = find_slot(key, key);
        return table[idx].occupied() ? &table[idx].count : nullptr;
    }
};

template <typename Map>
struct ShardedTable {
    Map shards[kNumShards];
    std::mutex locks[kNumShards];

    void flush_local(Map& local) {
        std::vector<typename Map::value_type> by_shard[kNumShards];
        local.for_each([&](const typename Map::value_type& e) { by_shard[Map::shard_of(e)].push_back(e); });
        for (int s = 0; s < kNumShards; ++s) {
            if (by_shard[s].empty()) continue;
            std::lock_guard<std::mutex> lock(locks[s]);
            if (shards[s].empty()) shards[s].init(1024);
            for (const auto& e : by_shard[s]) shards[s].merge(e);
        }
        local.clear();
    }

    auto extract() const {
        std::vector<std::pair<std::string, uint64_t>> out;
        for (const auto& shard : shards) {
            shard.for_each([&](const auto& e) { out.emplace_back(std::string(e.ptr, e.len), e.count); });
        }
        return out;
    }
};

constexpr double MISSING_NGRAM_PENALTY = -1000.0;

struct ShardedNGramModel {
    int order = 6;
    std::atomic<uint64_t> total_bytes{0};
    ShardedTable<FlatU64Map> table;

    explicit ShardedNGramModel(int ord) : order(ord) {}

    void flush_local(FlatU64Map& local, uint64_t local_bytes) {
        table.flush_local(local);
        total_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
    }

    const uint64_t* find_global(uint64_t key) const { return table.shards[FlatU64Map::shard_of(key)].find(key); }

    void prune(uint64_t min_count, int n_threads) {
        for (uint64_t b = 0; b < kNumBytes; ++b) {
            uint64_t k = pack_ngram(b, 1);
            FlatU64Map& m = table.shards[FlatU64Map::shard_of(k)];
            if (m.empty()) m.init(kNumBytes);
            if (!m.find(k)) {
                m.insert_or_add(k, 1);
                ++total_bytes;
            }
        }
        auto keep_entry = [&](const U64Entry& e) { return ngram_len(e.key) == 1 || e.count >= min_count; };
        auto for_shards = [&](auto&& fn) { parallel_for(kNumShards, n_threads, fn); };
        for_shards([&](size_t s, int) {
            FlatU64Map& m = table.shards[s];
            if (m.empty()) return;
            size_t survivors = 0;
            m.for_each([&](const U64Entry& e) { survivors += keep_entry(e); });
            FlatU64Map pruned;
            pruned.init(std::max<size_t>(kNumBytes, (survivors * 10) / 7 + 1));
            m.for_each([&](const U64Entry& e) {
                if (keep_entry(e)) pruned.insert_or_add(e.key, double_to_bits(std::log(static_cast<double>(e.count))));
            });
            m = std::move(pruned);
        });
        for (int len = order; len >= 1; --len) {
            double base_log = (len == 1) ? std::log(static_cast<double>(total_bytes)) : 0.0;
            for_shards([&](size_t s, int) {
                for (auto& e : table.shards[s].table) {
                    if (!e.occupied() || ngram_len(e.key) != len) continue;
                    const uint64_t* prefix = (len > 1) ? find_global(pack_ngram(e.key >> 8, len - 1)) : nullptr;
                    double log_prefix = prefix ? bits_to_double(*prefix) : base_log;
                    e.count = double_to_bits(bits_to_double(e.count) - log_prefix);
                }
            });
        }
    }

    inline double lookup(uint64_t key) const {
        const uint64_t* v = find_global(key);
        return v ? bits_to_double(*v) : MISSING_NGRAM_PENALTY;
    }
};

struct StrEntry {
    const char* ptr = nullptr;
    uint32_t len = 0, h32 = 0;
    uint64_t count = 0;
    bool occupied() const { return ptr != nullptr; }
    static size_t probe(uint64_t h) { return uint32_t(h); }
    size_t slot_hash() const { return h32; }
    bool matches(std::string_view k, uint64_t h) const {
        return h32 == uint32_t(h) && len == k.size() && std::memcmp(ptr, k.data(), k.size()) == 0;
    }
    static size_t shard_of(const StrEntry& e) { return hash_bytes(e.ptr, e.len) >> 56; }
};

struct FlatStrMap : FlatMap<StrEntry> {
    using FlatMap::FlatMap;
    static constexpr size_t BLOCK_SIZE = 1 << 20;
    std::vector<std::unique_ptr<char[]>> blocks;
    size_t block_used = 0;

    const char* alloc_str(const char* p, uint32_t n) {
        if (blocks.empty() || block_used + n > BLOCK_SIZE) {
            blocks.emplace_back(new char[std::max<size_t>(BLOCK_SIZE, n)]);
            block_used = 0;
        }
        char* dst = blocks.back().get() + block_used;
        std::memcpy(dst, p, n);
        block_used += n;
        return dst;
    }

    void clear() {
        FlatMap::clear();
        blocks.clear();
        block_used = 0;
    }

    void merge(const StrEntry& e) {
        insert_or_add(e.ptr, e.len, (uint64_t(shard_of(e)) << 56) | e.h32, e.count, true);
    }

    void insert_or_add(const char* p, uint32_t n, uint64_t h, uint64_t delta, bool copy) {
        put(std::string_view(p, n), h, delta, true,
            [&] { return StrEntry{copy ? alloc_str(p, n) : p, n, uint32_t(h), delta}; });
    }

    inline void add_fast(const char* p, uint32_t n) {
        uint64_t h = hash_bytes(p, n);
        put(std::string_view(p, n), h, 1, false,
            [&] { return StrEntry{alloc_str(p, n), n, uint32_t(h), 1}; });
    }
};

using ShardedPieceCounter = ShardedTable<FlatStrMap>;

static inline bool is_utf8_continuation(uint8_t b) { return (b & 0xC0) == 0x80; }

static uint8_t argmax_state(const double* prev, int ord) {
    uint8_t best = 0;
    for (int j = 1; j < ord; ++j) {
        if (prev[j] > prev[best]) best = static_cast<uint8_t>(j);
    }
    return best;
}

constexpr size_t kChunkBytes = 8192;

static void bnlm_count_chunk(const ShardedNGramModel& model, bool ensure_unicode,
                             const uint8_t* text, size_t n, FlatStrMap& local,
                             ShardedPieceCounter& counter, std::vector<uint8_t>& routes) {
    const int ord = model.order;
    size_t emitted = 0;
    auto emit = [&](const uint8_t* s, size_t len) {
        if ((emitted++ & 63) == 0 && local.count + 64 > local.grow_limit) counter.flush_local(local);
        local.add_fast(reinterpret_cast<const char*>(s), uint32_t(len));
    };

    for (size_t pos = 0; pos < n;) {
        size_t m = std::min(n - pos, kChunkBytes), used = 0;
        uint8_t state = 0;
        while (true) {
            const uint8_t* p = text + pos;
            double prev[8], curr[8], nodes[8];
            routes.resize((m - 1) * ord);
            uint64_t w = p[0];
            prev[0] = model.lookup(pack_ngram(w, 1));
            for (int j = 1; j < ord; ++j) prev[j] = NEG_INF;
            for (size_t i = 1; i < m; ++i) {
                uint8_t b = p[i];
                w = (w << 8) | b;
                bool bad_start = ensure_unicode && is_utf8_continuation(b);
                nodes[0] = bad_start ? NEG_INF : model.lookup(pack_ngram(w, 1));
                int max_j = std::min<int>(ord - 1, static_cast<int>(i));
                for (int j = 1; j <= max_j; ++j) nodes[j] = model.lookup(pack_ngram(w, j + 1));
                for (int j = max_j + 1; j < ord; ++j) nodes[j] = NEG_INF;
                uint8_t* r = routes.data() + (i - 1) * ord;
                uint8_t best = argmax_state(prev, ord);
                for (int j = 0; j < ord; ++j) {
                    uint8_t from = (j == 0) ? best : static_cast<uint8_t>(j - 1);
                    if (j > 0 && j == ord - 1 && prev[j] > prev[j - 1]) from = static_cast<uint8_t>(j);
                    curr[j] = prev[from] + nodes[j];
                    r[j] = (curr[j] == NEG_INF) ? 0 : from;
                }
                std::copy_n(curr, ord, prev);
            }

            if (pos + m == n) {
                used = m;
                state = argmax_state(prev, ord);
                break;
            }
            uint8_t st[8];
            for (int j = 0; j < ord; ++j) st[j] = static_cast<uint8_t>(j);
            bool merged = false;
            size_t k = m - 1;
            while (k >= 2) {
                merged = true;
                for (int j = 1; j < ord; ++j) merged &= (st[j] == st[0]);
                if (merged) break;
                for (int j = 0; j < ord; ++j) st[j] = routes[(k - 1) * ord + st[j]];
                --k;
            }
            if (merged) {
                state = st[0];
                while (state != 0) {
                    state = routes[(k - 1) * ord + state];
                    --k;
                }
                if (k > 0) {
                    used = k;
                    state = routes[(k - 1) * ord];
                    break;
                }
            }
            m = std::min(n - pos, m * 2);
        }

        const uint8_t* p = text + pos;
        size_t end = used;
        for (size_t i = used - 1; i > 0; --i) {
            if (state == 0) {
                emit(p + i, end - i);
                end = i;
            }
            state = routes[(i - 1) * ord + state];
        }
        emit(p, end);
        pos += used;
    }
}

static inline size_t utf8_next(const char* p, size_t len, size_t i) {
    while (++i < len && is_utf8_continuation(static_cast<uint8_t>(p[i]))) {}
    return i;
}

static inline bool utf8_is_decimal(const char* p, size_t len, size_t i) {
    uint8_t b = static_cast<uint8_t>(p[i]);
    if (b < 0x80) return b >= '0' && b <= '9';
    uint32_t cp = 0;
    size_t n = 0;
    if ((b & 0xE0) == 0xC0) { cp = b & 0x1F; n = 1; }
    else if ((b & 0xF0) == 0xE0) { cp = b & 0x0F; n = 2; }
    else if ((b & 0xF8) == 0xF0) { cp = b & 0x07; n = 3; }
    else return false;
    if (i + n >= len) return false;
    for (size_t k = 1; k <= n; ++k) cp = (cp << 6) | (static_cast<uint8_t>(p[i + k]) & 0x3F);
    return Py_UNICODE_ISDECIMAL(cp) != 0;
}

static void split_training_chunks(const char* text, size_t len, bool isolate_digits,
                                  std::vector<std::string>& out) {
    if (!isolate_digits) {
        if (len) out.emplace_back(text, len);
        return;
    }
    for (size_t pos = 0; pos < len;) {
        size_t end = len;
        for (size_t cur = pos; cur < len;) {
            size_t next = utf8_next(text, len, cur);
            if (utf8_is_decimal(text, next, cur)) {
                if (cur > pos) out.emplace_back(text + pos, cur - pos);
                pos = cur;
                end = next;
                break;
            }
            cur = next;
        }
        out.emplace_back(text + pos, end - pos);
        pos = end;
    }
}

struct BatchQueue {
    std::queue<std::vector<std::string>> q;
    std::mutex m;
    std::condition_variable not_empty, not_full;
    size_t max_batches;
    bool done = false;

    explicit BatchQueue(size_t cap) : max_batches(cap) {}

    void push(std::vector<std::string>&& batch) {
        std::unique_lock<std::mutex> lk(m);
        not_full.wait(lk, [&] { return q.size() < max_batches; });
        q.push(std::move(batch));
        not_empty.notify_one();
    }

    void close() {
        std::lock_guard<std::mutex> lk(m);
        done = true;
        not_empty.notify_all();
    }

    bool pop(std::vector<std::string>& batch) {
        std::unique_lock<std::mutex> lk(m);
        not_empty.wait(lk, [&] { return !q.empty() || done; });
        if (q.empty()) return false;
        batch = std::move(q.front());
        q.pop();
        not_full.notify_one();
        return true;
    }
};

constexpr size_t kBatchBytes = 4 << 20;

template <typename WorkerFn>
static int feed_texts_pipeline(PyObject* texts, bool isolate_digits, int workers,
                               size_t batch_size, WorkerFn&& worker_fn) {
    PyRef it(PyObject_GetIter(texts));
    if (!it) return -1;
    BatchQueue queue(size_t(workers) * 2 + 2);
    std::atomic<bool> failed{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < workers; ++t) {
        pool.emplace_back([&, t]() {
            std::vector<std::string> batch;
            while (!failed.load(std::memory_order_relaxed) && queue.pop(batch)) worker_fn(batch, t);
        });
    }

    std::vector<std::string> batch;
    batch.reserve(batch_size);
    size_t batch_bytes = 0;
    auto flush = [&]() {
        AllowThreads gil;
        queue.push(std::move(batch));
        batch.clear();
        batch.reserve(batch_size);
        batch_bytes = 0;
    };
    int rc = 0;
    while (true) {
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
        batch_bytes += text.len;
        if (batch.size() >= batch_size || batch_bytes >= kBatchBytes) flush();
    }
    if (!batch.empty() && rc == 0) flush();
    if (rc != 0) failed.store(true);
    {
        AllowThreads gil;
        queue.close();
        for (auto& th : pool) th.join();
    }
    return rc;
}

using PieceCounts = std::vector<std::pair<std::string, uint64_t>>;

static double build_unigram_trie(const PieceCounts& vocab, DoubleArrayTrie& trie) {
    double total = 0;
    TrieEntries entries;
    entries.reserve(vocab.size());
    for (size_t id = 0; id < vocab.size(); ++id) {
        const auto& [piece, count] = vocab[id];
        total += count;
        entries.emplace_back(piece, TrieVal{std::log(double(count)), int32_t(id), uint32_t(piece.size())});
    }
    const double log_total = std::log(total);
    for (auto& kv : entries) kv.second.score -= log_total;
    trie.build(std::move(entries));
    return total;
}

static std::vector<PieceCounts> cpp_prune_pieces(PieceCounts pieces, const std::vector<int64_t>& max_vocab_sizes,
                                                 size_t max_piece_length, uint64_t min_count, int n_threads) {
    n_threads = std::clamp(n_threads, 1, 32);
    bool present[kNumBytes] = {false};
    for (const auto& kv : pieces) {
        if (kv.first.size() == 1) present[static_cast<uint8_t>(kv.first[0])] = true;
    }
    for (size_t b = 0; b < kNumBytes; ++b) {
        if (!present[b]) pieces.emplace_back(std::string(1, static_cast<char>(b)), 1);
    }
    PieceCounts keep, drop;
    keep.reserve(pieces.size());
    for (auto& kv : pieces) {
        bool ok = kv.first.size() == 1 || (kv.first.size() <= max_piece_length && kv.second >= min_count);
        (ok ? keep : drop).push_back(std::move(kv));
    }

    auto retokenize_counts = [&](const PieceCounts& vocab, const PieceCounts& items) {
        DoubleArrayTrie trie;
        build_unigram_trie(vocab, trie);
        std::vector<std::vector<uint64_t>> partial(n_threads, std::vector<uint64_t>(vocab.size(), 0));
        parallel_for(items.size(), n_threads, [&](size_t i, int tid) {
            thread_local Segmentation seg;
            thread_local Ids ids;
            ids.clear();
            const std::string& s = items[i].first;
            unigram_decode<false, false>(trie, reinterpret_cast<const uint8_t*>(s.data()), int32_t(s.size()), seg, ids);
            for (int32_t id : ids) partial[tid][id] += items[i].second;
        });
        std::vector<uint64_t> counts(vocab.size(), 0);
        for (const auto& part : partial) {
            for (size_t j = 0; j < vocab.size(); ++j) counts[j] += part[j];
        }
        return counts;
    };

    auto compact = [&](PieceCounts& vocab, const PieceCounts& dropped) {
        if (!vocab.empty() && !dropped.empty()) {
            auto counts = retokenize_counts(vocab, dropped);
            for (size_t j = 0; j < vocab.size(); ++j) vocab[j].second += counts[j];
        }
        while (!vocab.empty()) {
            const size_t prev_size = vocab.size();
            auto counts = retokenize_counts(vocab, vocab);
            PieceCounts survivors;
            survivors.reserve(vocab.size());
            for (size_t j = 0; j < vocab.size(); ++j) {
                if (counts[j] > 0) survivors.emplace_back(std::move(vocab[j].first), counts[j]);
            }
            vocab = std::move(survivors);
            if (vocab.size() == prev_size) break;
        }
    };

    auto deletion_costs = [&](const PieceCounts& vocab) {
        DoubleArrayTrie trie;
        const double total = build_unigram_trie(vocab, trie);
        const double log_total = std::log(total);
        std::vector<double> costs(vocab.size(), std::numeric_limits<double>::infinity());
        parallel_for(vocab.size(), n_threads, [&](size_t i, int) {
            const std::string& w = vocab[i].first;
            const int32_t n = int32_t(w.size());
            if (n <= 1) return;
            const auto* text = reinterpret_cast<const uint8_t*>(w.data());
            thread_local std::vector<double> dp;
            thread_local std::vector<int32_t> prev, prev_id;
            thread_local std::vector<std::pair<int32_t, int32_t>> mult;
            if (dp.size() < size_t(n + 1)) {
                dp.resize(n + 1);
                prev.resize(n + 1);
                prev_id.resize(n + 1);
            }
            std::fill_n(dp.begin(), n + 1, NEG_INF);
            dp[0] = 0.0;
            for (int32_t s = 0; s < n; ++s) {
                int32_t node = trie.root[text[s]].node;
                for (int32_t e = s + 1; e <= n && node >= 0; ++e) {
                    const double sc = trie.fwd_score[node];
                    if (!(s == 0 && e == n) && sc != NEG_INF && dp[s] + sc > dp[e]) {
                        dp[e] = dp[s] + sc;
                        prev[e] = s;
                        prev_id[e] = trie.val[node].id;
                    }
                    if (e < n) node = trie.step(node, text[e]);
                }
            }
            mult.clear();
            int32_t k = 0;
            for (int32_t e = n; e > 0; e = prev[e], ++k) {
                const int32_t id = prev_id[e];
                auto it = std::find_if(mult.begin(), mult.end(), [&](const auto& kv) { return kv.first == id; });
                if (it != mult.end()) it->second += 1;
                else mult.emplace_back(id, 1);
            }
            const double f = double(vocab[i].second), extra = k - 1;
            double cost = f * (std::log(f) - log_total) + (total + extra * f) * std::log1p(extra * f / total);
            for (const auto& [id, m] : mult) {
                const double cu = double(vocab[id].second), mf = m * f;
                cost -= cu * std::log1p(mf / cu) + mf * std::log((cu + mf) / total);
            }
            costs[i] = cost;
        });
        return costs;
    };

    compact(keep, drop);
    auto rank = [](const auto& kv) {
        return std::make_tuple(-int64_t(kv.second), -int64_t(kv.first.size()), kv.first);
    };
    constexpr int kPruneRounds = 4;
    std::vector<PieceCounts> finals;
    for (int64_t mvs : max_vocab_sizes) {
        const size_t target = mvs > int64_t(kNumMetaTokens) ? size_t(mvs - kNumMetaTokens) : 0;
        for (int r = 1; r <= kPruneRounds && keep.size() > target; ++r) {
            const double ratio = std::pow(double(target) / keep.size(), 1.0 / (kPruneRounds - r + 1));
            const size_t step = r == kPruneRounds ? target
                                : std::clamp(size_t(std::llround(keep.size() * ratio)), target, keep.size() - 1);
            auto costs = deletion_costs(keep);
            std::vector<size_t> idx(keep.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                if (costs[a] != costs[b]) return costs[a] > costs[b];
                return rank(keep[a]) < rank(keep[b]);
            });
            PieceCounts next_keep;
            next_keep.reserve(step);
            drop.clear();
            drop.reserve(keep.size() - step);
            for (size_t j = 0; j < idx.size(); ++j) {
                (j < step ? next_keep : drop).push_back(std::move(keep[idx[j]]));
            }
            keep = std::move(next_keep);
            compact(keep, drop);
        }
        finals.push_back(keep);
    }
    return finals;
}

struct TrainerCore {
    int order = 6;
    uint64_t min_count = 2;
    size_t max_piece_length = 36;
    bool isolate_digits = false, ensure_unicode = true;
    std::shared_ptr<ShardedNGramModel> ngrams;
    std::unique_ptr<ShardedPieceCounter> pieces;

    template <typename F>
    bool run_pipeline(const Call& c, int& n_workers, F&& fn) {
        if (!need_args(c.nargs, "missing required argument 'texts'")) return false;
        long workers = 1, batch_size = 1000;
        if (!parse_args(c, {{"workers", &workers, 'i'}, {"batch_size", &batch_size, 'i'}})) return false;
        n_workers = static_cast<int>(std::max(1L, workers));
        return feed_texts_pipeline(c.args[0], isolate_digits, n_workers,
                                   size_t(std::max(1L, batch_size)), fn) == 0;
    }
};

struct PyTrainer {
    PyObject_HEAD
    TrainerCore* core;
};

static PyObject* PyTrainer_new(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<PyTrainer*>(py_alloc<PyTrainer>(type, nullptr, nullptr));
    if (self) self->core = new TrainerCore();
    return reinterpret_cast<PyObject*>(self);
}

static int PyTrainer_init(PyTrainer* self, PyObject* args, PyObject* kwds) {
    auto* c = self->core;
    int isolate_digits = c->isolate_digits, ensure_unicode = c->ensure_unicode;
    static const char* kwlist[] = {"order", "min_count", "max_piece_length", "isolate_digits", "ensure_unicode", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|iKKpp", const_cast<char**>(kwlist),
                                     &c->order, &c->min_count, &c->max_piece_length,
                                     &isolate_digits, &ensure_unicode)) return -1;
    if (c->order < 1 || c->order > 7) {
        PyErr_SetString(PyExc_ValueError, "order must be between 1 and 7");
        return -1;
    }
    c->isolate_digits = isolate_digits != 0;
    c->ensure_unicode = ensure_unicode != 0;
    return 0;
}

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

static PyObject* run_prune(PieceCounts pieces, const std::vector<int64_t>& sizes, size_t max_len,
                           uint64_t min_count, long workers) {
    auto finals = [&]() {
        AllowThreads gil;
        return cpp_prune_pieces(std::move(pieces), sizes, max_len, min_count,
                                static_cast<int>(std::max(1L, workers)));
    }();
    return vec_to_list(finals, [](const PieceCounts& v) {
        return vec_to_list(v, [](const auto& kv) {
            return Py_BuildValue("(y#K)", kv.first.data(), static_cast<Py_ssize_t>(kv.first.size()), kv.second);
        });
    });
}

template <int Ord>
static void count_ngrams_chunk(ShardedNGramModel& model, int dyn_ord, const uint8_t* p, size_t n,
                               FlatU64Map& local, uint64_t& local_bytes) {
    const int ord = Ord ? Ord : dyn_ord;
    local_bytes += n;
    uint64_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 255) == 0 && local.count + 2048 > local.grow_limit) {
            model.flush_local(local, local_bytes);
            local_bytes = 0;
        }
        w = (w << 8) | p[i];
        for (int l = 1, max_l = std::min<int>(ord, static_cast<int>(i) + 1); l <= max_l; ++l)
            local.add_fast(pack_ngram(w, l));
    }
}

static PyObject* PyTrainer_count_ngrams(PyTrainer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    auto model = std::make_shared<ShardedNGramModel>(self->core->order);
    const int ord = self->core->order;
    int workers = 1;
    if (!self->core->run_pipeline({args, nargs, kwnames}, workers, [&](const std::vector<std::string>& batch, int) {
        FlatU64Map local(LOCAL_NGRAM_CAP);
        uint64_t local_bytes = 0;
        for (const auto& chunk : batch) {
            const auto* p = reinterpret_cast<const uint8_t*>(chunk.data());
            if (ord == 6) count_ngrams_chunk<6>(*model, ord, p, chunk.size(), local, local_bytes);
            else count_ngrams_chunk<0>(*model, ord, p, chunk.size(), local, local_bytes);
        }
        model->flush_local(local, local_bytes);
    })) return nullptr;
    self->core->ngrams = model;
    {
        AllowThreads gil;
        model->prune(self->core->min_count, workers);
    }
    Py_RETURN_NONE;
}

static PyObject* PyTrainer_count_pieces(PyTrainer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    auto* c = self->core;
    if (!c->ngrams) return py_err(PyExc_RuntimeError, "count_ngrams must be called before count_pieces");
    auto counter = std::make_unique<ShardedPieceCounter>();
    const auto& model = *c->ngrams;
    const bool ensure_unicode = c->ensure_unicode;
    int workers = 1;
    if (!c->run_pipeline({args, nargs, kwnames}, workers, [&](const std::vector<std::string>& batch, int) {
        FlatStrMap local(LOCAL_PIECE_CAP);
        std::vector<uint8_t> routes;
        for (const auto& chunk : batch) {
            const auto* p = reinterpret_cast<const uint8_t*>(chunk.data());
            const size_t n = chunk.size();
            if (local.count + n > local.grow_limit) counter->flush_local(local);
            bnlm_count_chunk(model, ensure_unicode, p, n, local, *counter, routes);
        }
        counter->flush_local(local);
    })) return nullptr;
    c->pieces = std::move(counter);
    c->ngrams.reset();
    Py_RETURN_NONE;
}

static PyObject* PyTrainer_prune_pieces(PyTrainer* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    auto* c = self->core;
    if (!c->pieces) return py_err(PyExc_RuntimeError, "count_pieces must be called before prune_pieces");
    if (!need_args(nargs, "max_vocab_sizes is required")) return nullptr;
    PyObject* mvs = args[0];
    long workers = 1;
    if (!parse_args({args, nargs, kwnames}, {{"max_vocab_sizes", &mvs, 'O'}, {"workers", &workers, 'i'}}, 0)) return nullptr;
    std::vector<int64_t> sizes;
    if (!parse_int64_list(mvs, sizes)) return nullptr;
    auto pieces = c->pieces->extract();
    c->pieces.reset();
    return run_prune(std::move(pieces), sizes, c->max_piece_length, c->min_count, workers);
}

static PyMethodDef PyTrainer_methods[] = {
    {"count_ngrams", BP_CFUNC_CAST(PyTrainer_count_ngrams), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"count_pieces", BP_CFUNC_CAST(PyTrainer_count_pieces), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"prune_pieces", BP_CFUNC_CAST(PyTrainer_prune_pieces), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject PyTrainerType = make_type(
    "bytepiece._core.CoreTrainer", sizeof(PyTrainer), reinterpret_cast<destructor>(py_dealloc<PyTrainer>),
    reinterpret_cast<initproc>(PyTrainer_init), PyTrainer_new, PyTrainer_methods);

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

static PyObject* py_prune_pieces(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs < 2) return py_err(PyExc_TypeError, "prune_pieces(pieces, max_vocab_sizes, ...) required");
    long max_len = 36, workers = 1;
    uint64_t min_count = 2;
    if (!parse_args({args, nargs, kwnames}, {{"max_piece_length", &max_len, 'i'}, {"min_count", &min_count, 'u'},
                                            {"workers", &workers, 'i'}}, 2)) return nullptr;
    PieceCounts pieces;
    std::vector<int64_t> sizes;
    if (!parse_piece_counts(args[0], pieces) || !parse_int64_list(args[1], sizes)) return nullptr;
    return run_prune(std::move(pieces), sizes, size_t(max_len), min_count, workers);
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

static PyMethodDef module_methods[] = {
    {"prune_pieces", BP_CFUNC_CAST(py_prune_pieces), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"utf8_valid_prefix_len", BP_CFUNC_CAST(py_utf8_valid_prefix_len), METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT, "bytepiece._core", "High-performance C++ engine for BytePiece", -1, module_methods
};

static int add_type(PyObject* m, const char* name, PyTypeObject* type) {
    if (PyType_Ready(type) < 0) return -1;
    Py_INCREF(type);
    if (PyModule_AddObject(m, name, reinterpret_cast<PyObject*>(type)) < 0) {
        Py_DECREF(type);
        return -1;
    }
    return 0;
}

}  // namespace bp

PyMODINIT_FUNC PyInit__core(void) {
    bp::PyRef unicodedata(PyImport_ImportModule("unicodedata"));
    if (!unicodedata) return nullptr;
    bp::g_nfc_func = PyObject_GetAttrString(unicodedata.p, "normalize");
    bp::g_nfc_name = PyUnicode_FromString("NFC");
    if (!bp::g_nfc_func || !bp::g_nfc_name) return nullptr;
    bp::PyRef m(PyModule_Create(&bp::core_module));
    if (!m) return nullptr;
    if (bp::add_type(m.p, "CoreTokenizer", &bp::PyTokenizerType) < 0 ||
        bp::add_type(m.p, "CoreTrainer", &bp::PyTrainerType) < 0) return nullptr;
    return m.release();
}
