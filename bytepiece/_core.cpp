// BytePiece C++17 core engine and CPython extension.
// Implements XOR-addressed Double-Array Trie forward Viterbi and reservoir-based perfect
// sampling, streaming bottom-up Grow-and-Prune minimum-entropy training, and zero-copy mmap.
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
#include <cstdint>
#include <cstdlib>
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
using PieceCounts = std::vector<std::pair<std::string, uint64_t>>;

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
static void run_threads(int n_threads, F&& fn) {
    if (n_threads <= 1) { fn(0); return; }
    std::vector<std::thread> pool;
    pool.reserve(size_t(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(fn, t);
    fn(0);
    for (auto& th : pool) th.join();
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

template <bool Sample, bool Reverse = true, bool Checked = true, bool WithOffsets = false>
static int32_t unigram_decode(const DoubleArrayTrie& trie, const uint8_t* text, int32_t n,
                              Segmentation& seg, Ids& out, Offsets* offsets = nullptr, int64_t base = 0,
                              double alpha = -1.0, SplitMix64* rng = nullptr, bool last = true) {
    if (n <= 0) return 0;
    const bool compact = trie.max_len <= 255 && n > 65536;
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
            if (prefix_score == NEG_INF) continue;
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
        const int32_t stop = std::max<int32_t>(1, n - max_len);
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
                             align8(num_pieces * sizeof(uint64_t)) + align8(blob_size) +
                             align8(num_special * sizeof(BinSpecMeta)) +
                             trie.nbytes() + special_trie.nbytes();

        PyRef out(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total)));
        if (!out) return nullptr;
        char* buf = PyBytes_AS_STRING(out.p);
        std::memset(buf, 0, total);

        BinHeader hdr{};
        std::memcpy(hdr.magic, kModelMagic, sizeof(hdr.magic));
        hdr.version = 3;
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
        w.put(counts.data(), num_pieces);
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
        if (std::memcmp(hdr.magic, kModelMagic, sizeof(hdr.magic)) != 0 ||
            (hdr.version != 2 && hdr.version != 3) || hdr.num_pieces < kNumMetaTokens)
            return fail("invalid or unsupported binary model format");
        BinReader r{data, size};
        const auto* lens = r.take<uint32_t>(hdr.num_pieces);
        const auto* is_str = r.take<uint8_t>(hdr.num_pieces);
        const auto* sc = r.take<double>(hdr.num_pieces);
        const auto* cnt = hdr.version == 3 ? r.take<uint64_t>(hdr.num_pieces) : nullptr;
        const char* blob = r.take<char>(hdr.blob_size);
        const auto* smeta = r.take<BinSpecMeta>(hdr.num_special);
        r.take_trie(trie, hdr.trie_size, int32_t(hdr.trie_max_len));
        r.take_trie(special_trie, hdr.special_trie_size, int32_t(hdr.special_trie_max_len));
        if (!r.ok) return fail("corrupted binary model: section out of bounds");

        resize_vocab(hdr.num_pieces);
        scores.assign(sc, sc + hdr.num_pieces);
        if (cnt) counts.assign(cnt, cnt + hdr.num_pieces);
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

static PyObject* PyTokenizer_new(PyTypeObject* type, PyObject*, PyObject*) {
    auto* self = reinterpret_cast<PyTokenizer*>(type->tp_alloc(type, 0));
    if (self) self->core = nullptr;
    return reinterpret_cast<PyObject*>(self);
}

static void PyTokenizer_dealloc(PyTokenizer* self) {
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
        if (pa.params.char_offsets && !text.nfc_same) Py_RETURN_NOTIMPLEMENTED;
        thread_local Ids ids;
        thread_local Offsets offsets;
        EncodeError err;
        int rc = core->encode_text(text.data, text.len, pa.params, core->next_seed(), ids, offsets, &err);
        if (rc != kOk) {
            err.status = rc;
            return make_encode_error(core, err);
        }
        PyRef res(to_py(ids));
        if (pa.params.want_offsets) {
            if (pa.params.char_offsets && text.need_char_map) to_char_offsets(text.data, text.len, offsets);
            return pack_pair(res.release(), offsets_to_pylist(offsets));
        }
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
            if (pa.params.char_offsets && !texts[i].nfc_same) Py_RETURN_NOTIMPLEMENTED;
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
                } else if (pa.params.char_offsets && pa.params.want_offsets && texts[i].need_char_map) {
                    to_char_offsets(texts[i].data, texts[i].len, off_ptr[i]);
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

template <typename IntT>
static PyObject* decode_typed(const TokenizerCore* core, const char* raw, size_t n, bool skip_special,
                              const char* errors) {
    std::string buf;
    buf.reserve(n * 3);
    for (size_t i = 0; i < n; ++i) {
        IntT x;
        std::memcpy(&x, raw + i * sizeof(IntT), sizeof(IntT));
        if constexpr (std::is_signed_v<IntT>) {
            if (x < 0) return py_err(PyExc_IndexError, "token id out of range");
        }
        const uint64_t id = static_cast<uint64_t>(x);
        if (id >= core->pieces.size())
            return py_err(PyExc_IndexError, "token id out of range");
        if (!skip_special || (id >= kNumMetaTokens && !core->is_special_id[id]))
            buf.append(core->pieces[id].ptr, core->pieces[id].len);
    }
    return PyUnicode_DecodeUTF8(buf.data(), buf.size(), errors);
}

static PyObject* decode_ids_impl(TokenizerCore* core, PyObject* ids_obj, bool skip_special, const char* errors) {
    if (!PyList_Check(ids_obj) && !PyTuple_Check(ids_obj)) {
        Py_buffer v{};
        if (PyObject_GetBuffer(ids_obj, &v, PyBUF_CONTIG_RO | PyBUF_FORMAT) == 0) {
            const char* f = v.format ? v.format : "";
            if (*f == '@' || *f == '=') ++f;
            const char c = f[0];
            const size_t sz = size_t(v.itemsize);
            const char* raw = static_cast<const char*>(v.buf);
            const size_t n = sz ? size_t(v.len) / sz : 0;
            PyObject* out = nullptr;
            if (v.ndim == 1 && !f[1]) {
                if (sz == 4 && c == 'i') out = decode_typed<int32_t>(core, raw, n, skip_special, errors);
                else if (sz == 4 && c == 'I') out = decode_typed<uint32_t>(core, raw, n, skip_special, errors);
                else if (sz == sizeof(long) && c == 'l') out = decode_typed<long>(core, raw, n, skip_special, errors);
                else if (sz == sizeof(unsigned long) && c == 'L') out = decode_typed<unsigned long>(core, raw, n, skip_special, errors);
                else if (sz == 8 && c == 'q') out = decode_typed<int64_t>(core, raw, n, skip_special, errors);
                else if (sz == 8 && c == 'Q') out = decode_typed<uint64_t>(core, raw, n, skip_special, errors);
            }
            PyBuffer_Release(&v);
            if (out || PyErr_Occurred()) return out;
        } else {
            PyErr_Clear();
        }
    }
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
    if (!parse_args({args, nargs, kwnames}, {{"skip_special_tokens", &skip_special, 'b'}, {"errors", &err, 'O'}}))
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

static inline bool is_utf8_continuation(uint8_t b) { return (b & 0xC0) == 0x80; }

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
    struct Item { size_t idx; std::vector<std::string> docs; };
    std::queue<Item> q;
    std::mutex m;
    std::condition_variable not_empty, not_full;
    size_t max_batches;
    bool done = false;

    explicit BatchQueue(size_t cap) : max_batches(cap) {}

    void push(size_t idx, std::vector<std::string>&& batch) {
        std::unique_lock<std::mutex> lk(m);
        not_full.wait(lk, [&] { return q.size() < max_batches; });
        q.push({idx, std::move(batch)});
        not_empty.notify_one();
    }

    void close() {
        std::lock_guard<std::mutex> lk(m);
        done = true;
        not_empty.notify_all();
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
static int feed_texts_pipeline(PyObject* texts, bool isolate_digits, int workers,
                               WorkerFn&& worker_fn, Progress* prog = nullptr,
                               OnBatchFn&& on_batch = nullptr) {
    PyRef it(PyObject_GetIter(texts));
    if (!it) return -1;
    BatchQueue queue(size_t(workers) * 2 + 2);
    std::atomic<bool> failed{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < workers; ++t) {
        pool.emplace_back([&, t]() {
            BatchQueue::Item item;
            while (!failed.load(std::memory_order_relaxed) && queue.pop(item)) {
                if constexpr (std::is_invocable_v<WorkerFn, const std::vector<std::string>&, int, size_t>)
                    worker_fn(item.docs, t, item.idx);
                else
                    worker_fn(item.docs, t);
            }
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
        ++batch_docs;
        batch_bytes += text.len;
        if (batch.size() >= kBatchDocs || batch_bytes >= kBatchBytes) flush();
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

static inline void alt_viterbi_split(const DoubleArrayTrie& trie, const std::string& w, std::vector<uint32_t>& out) {
    const int32_t n = int32_t(w.size());
    out.clear();
    if (n <= 1) return;
    const auto* text = reinterpret_cast<const uint8_t*>(w.data());
    thread_local std::vector<double> dp;
    thread_local std::vector<int32_t> prev, prev_id;
    if (dp.size() < size_t(n + 1)) {
        dp.resize(n + 1);
        prev.resize(n + 1);
        prev_id.resize(n + 1);
    }
    std::fill_n(dp.begin(), n + 1, NEG_INF);
    dp[0] = 0.0;
    for (int32_t s = 0; s < n; ++s) {
        if (dp[s] == NEG_INF) continue;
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
    for (int32_t e = n; e > 0; e = prev[e]) out.push_back(uint32_t(prev_id[e]));
    std::reverse(out.begin(), out.end());
}

static inline int64_t q1e6(double x) {
    return std::llround(std::clamp(x * 1e6, -4e18, 4e18));
}

constexpr double kLooEps = 1e-4;

// Nested-split conservative upper bound on token-count increase when deleting `sel` (indices into `cand_ids`):
// temporarily disables the deleted pieces in the existing trie and runs parallel mini-Viterbi only on
// the deleted piece strings (~2 ms, zero corpus scan).
static double eval_nested_inc(DoubleArrayTrie& trie, const std::vector<int32_t>& word_node,
                              const PieceCounts& vocab, const std::vector<uint32_t>& cand_ids,
                              const std::vector<size_t>& sel, int n_workers) {
    const size_t n_sel = sel.size();
    if (n_sel == 0) return 0.0;
    std::vector<double> saved(n_sel);
    for (size_t j = 0; j < n_sel; ++j) {
        int32_t nd = word_node[cand_ids[sel[j]]];
        saved[j] = trie.fwd_score[nd];
        trie.fwd_score[nd] = NEG_INF;
    }
    const int eff_w = n_sel < 256 ? 1 : std::min<int>(n_workers, int(n_sel / 128 + 1));
    std::vector<uint64_t> thr_sum(eff_w, 0);
    parallel_for(n_sel, eff_w, [&](size_t j, int tid) {
        thread_local Segmentation seg;
        thread_local Ids ids;
        ids.clear();
        const auto& kv = vocab[cand_ids[sel[j]]];
        unigram_decode<false, false>(trie, reinterpret_cast<const uint8_t*>(kv.first.data()),
                                     int32_t(kv.first.size()), seg, ids);
        if (ids.size() > 1) thr_sum[tid] += uint64_t(ids.size() - 1) * kv.second;
    });
    for (size_t j = 0; j < n_sel; ++j)
        trie.fwd_score[word_node[cand_ids[sel[j]]]] = saved[j];
    uint64_t tot = 0;
    for (uint64_t x : thr_sum) tot += x;
    return double(tot);
}

// Unified KKT dual solver for constrained deletion:
//   min sum(dnll[i] * x_i)   s.t.   sum(x_i) >= need_del,  eval_nested_inc(S) <= budget_tok.
// For any lambda >= 0, S*(lambda) takes all items with dnll[i] + lambda * dtok[i] < 0, padded to at
// least `need_del` items by ascending (dnll[i] + lambda * dtok[i]). By KKT optimality, the token
// increase is non-increasing in lambda, covering pure-K (budget=+inf), pure-C (need_del=0),
// dual constraints, and infeasible conflicts (lambda -> +inf) in one branchless primitive.
static std::vector<size_t> solve_prune(DoubleArrayTrie& trie, const std::vector<int32_t>& word_node,
                                       const PieceCounts& vocab, const std::vector<uint32_t>& cand_ids,
                                       const std::vector<double>& dnll, const std::vector<double>& dtok,
                                       size_t need_del, double budget_tok, int n_workers) {
    const size_t n = dnll.size();
    if (n == 0) return {};
    auto tie_less = [&](size_t a, size_t b) {
        const auto &pa = vocab[cand_ids[a]].first, &pb = vocab[cand_ids[b]].first;
        return pa.size() != pb.size() ? pa.size() < pb.size() : pa < pb;
    };
    auto eval_inc = [&](const std::vector<size_t>& sel) {
        return eval_nested_inc(trie, word_node, vocab, cand_ids, sel, n_workers);
    };

    const size_t kmin = std::min(need_del, n);
    std::vector<size_t> sel0;
    for (size_t i = 0; i < n; ++i)
        if (std::isfinite(dnll[i]) && q1e6(dnll[i]) < 0) sel0.push_back(i);
    std::vector<size_t> ord;
    auto select_at = [&](double lam, bool use_inf) -> std::vector<size_t> {
        if (use_inf && kmin == 0) return {};
        if (!use_inf) {
            std::vector<size_t> neg;
            if (kmin == 0) {
                neg.reserve(sel0.size());
                for (size_t i : sel0)
                    if (q1e6(dnll[i] + lam * dtok[i]) < 0) neg.push_back(i);
                return neg;
            }
            for (size_t i = 0; i < n; ++i)
                if (std::isfinite(dnll[i]) && q1e6(dnll[i] + lam * dtok[i]) < 0) neg.push_back(i);
            if (neg.size() >= kmin) return neg;
        }
        if (ord.empty()) {
            ord.resize(n);
            std::iota(ord.begin(), ord.end(), 0);
        }
        auto key = [&](size_t i) { return q1e6(use_inf ? dtok[i] : (dnll[i] + lam * dtok[i])); };
        std::nth_element(ord.begin(), ord.begin() + kmin, ord.end(), [&](size_t a, size_t b) {
            int64_t ka = key(a), kb = key(b);
            return ka != kb ? ka < kb : tie_less(a, b);
        });
        return std::vector<size_t>(ord.begin(), ord.begin() + kmin);
    };

    if (sel0.size() < kmin) sel0 = select_at(0.0, false);
    if (!std::isfinite(budget_tok) || eval_inc(sel0) <= budget_tok) return sel0;
    if (kmin == 0 && budget_tok <= 0.0) return {};
    auto sel_inf = select_at(0.0, true);
    if (kmin > 0 && eval_inc(sel_inf) >= budget_tok) return sel_inf;

    double lo = 0.0, hi = 1.0;
    std::vector<size_t> best = std::move(sel_inf);
    while (hi < 1e12) {
        auto sh = select_at(hi, false);
        if (eval_inc(sh) <= budget_tok) {
            best = std::move(sh);
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    for (int it = 0; it < 16; ++it) {
        double mid = 0.5 * (lo + hi);
        auto sm = select_at(mid, false);
        if (eval_inc(sm) <= budget_tok) {
            hi = mid;
            best = std::move(sm);
        } else {
            lo = mid;
        }
    }
    return best;
}

static std::vector<PieceCounts> unigram_prune(PieceCounts pieces, const std::vector<int64_t>& max_vocab_sizes,
                                          size_t max_piece_length, int n_threads,
                                          bool refine_only = false, Progress* prog = nullptr,
                                          double min_compression = 0.0, uint64_t corpus_bytes = 0,
                                          const std::vector<double>* phi_loo = nullptr) {
    n_threads = std::clamp(n_threads, 1, 64);
    const bool use_loo = (phi_loo != nullptr && phi_loo->size() == pieces.size());
    std::vector<double> cur_phi;
    if (use_loo) {
        cur_phi.resize(pieces.size(), 0.0);
        for (size_t j = 0; j < pieces.size(); ++j) {
            if (pieces[j].first.size() > 1 && pieces[j].second > 0) {
                double f0 = double(pieces[j].second);
                cur_phi[j] = std::min(0.0, (*phi_loo)[j] - f0 * std::log(f0));
            }
        }
    }
    bool present[kNumBytes] = {false};
    for (const auto& kv : pieces) {
        if (kv.first.size() == 1) present[static_cast<uint8_t>(kv.first[0])] = true;
    }
    for (size_t b = 0; b < kNumBytes; ++b) {
        if (!present[b]) {
            pieces.emplace_back(std::string(1, static_cast<char>(b)), 1);
            if (use_loo) cur_phi.push_back(0.0);
        }
    }
    DoubleArrayTrie trie;
    std::vector<int32_t> id_node;
    PieceCounts keep = std::move(pieces), drop;
    auto compact_keep = [&](auto&& keep_pred, bool collect_drop) {
        PieceCounts next_keep;
        next_keep.reserve(keep.size());
        std::vector<double> next_phi;
        if (use_loo) next_phi.reserve(keep.size());
        if (collect_drop) drop.clear();
        for (size_t j = 0; j < keep.size(); ++j) {
            if (keep_pred(j)) {
                next_keep.push_back(std::move(keep[j]));
                if (use_loo) next_phi.push_back(cur_phi[j]);
            } else if (collect_drop) {
                drop.push_back(std::move(keep[j]));
            }
        }
        keep = std::move(next_keep);
        if (use_loo) cur_phi = std::move(next_phi);
    };
    auto tok_budget = [&]() -> double {
        if (min_compression <= 0.0 || corpus_bytes == 0) return std::numeric_limits<double>::infinity();
        double cur_tok = 0.0;
        for (const auto& kv : keep) cur_tok += double(kv.second);
        return std::max(0.0, double(corpus_bytes) / min_compression - cur_tok);
    };
    auto filter_at = [&](uint64_t threshold) {
        compact_keep([&](size_t j) {
            return keep[j].first.size() == 1 ||
                   (keep[j].first.size() <= max_piece_length && keep[j].second >= threshold);
        }, true);
    };
    auto refresh_trie = [&]() {
        double total = 0;
        for (const auto& kv : keep) total += kv.second;
        const double log_total = std::log(total);
        for (size_t id = 0; id < keep.size(); ++id)
            trie.fwd_score[id_node[id]] = std::log(double(keep[id].second)) - log_total;
        for (auto& r : trie.root)
            if (r.id >= 0) r.score = trie.fwd_score[r.node];
        return total;
    };
    auto build_trie = [&]() {
        if (trie.empty()) {
            TrieEntries entries;
            entries.reserve(keep.size());
            for (size_t id = 0; id < keep.size(); ++id)
                entries.emplace_back(keep[id].first, TrieVal{0.0, int32_t(id), uint32_t(keep[id].first.size())});
            trie.build(std::move(entries));
            id_node.resize(keep.size());
        } else {
            for (int32_t node : id_node) {
                trie.val_vec[node].id = -1;
                trie.fwd_score[node] = NEG_INF;
            }
            for (auto& r : trie.root) r.has_long = 0;
        }
        trie.max_len = 1;
        for (size_t id = 0; id < keep.size(); ++id) {
            const auto& piece = keep[id].first;
            int32_t node = 0;
            for (uint8_t byte : piece) node = trie.step<false>(node, byte);
            id_node[id] = node;
            trie.val_vec[node].id = int32_t(id);
            trie.max_len = std::max(trie.max_len, int32_t(piece.size()));
            if (piece.size() > 1) trie.root[uint8_t(piece[0])].has_long = 1;
        }
        for (auto& r : trie.root) r.id = r.node >= 0 ? trie.val_vec[r.node].id : -1;
        refresh_trie();
    };

    auto retokenize_counts = [&](const PieceCounts& items, bool is_self) {
        std::vector<uint64_t> counts(keep.size(), 0);
        if (!is_self && items.size() >= keep.size() * size_t(n_threads)) {
            std::vector<std::vector<uint64_t>> partial(n_threads, std::vector<uint64_t>(keep.size(), 0));
            parallel_for(items.size(), n_threads, [&](size_t i, int tid) {
                thread_local Segmentation seg;
                thread_local Ids ids;
                ids.clear();
                const std::string& s = items[i].first;
                unigram_decode<false, false>(trie, reinterpret_cast<const uint8_t*>(s.data()), int32_t(s.size()), seg, ids);
                for (int32_t id : ids) partial[tid][id] += items[i].second;
            });
            parallel_for(keep.size(), n_threads, [&](size_t j, int) {
                uint64_t sum = 0;
                for (int t = 0; t < n_threads; ++t) sum += partial[t][j];
                counts[j] = sum;
            });
        } else {
            std::vector<PackedPairMap> locals(n_threads);
            std::vector<uint8_t> self_hit(is_self ? keep.size() : 0, 0);
            parallel_for(items.size(), n_threads, [&](size_t i, int tid) {
                thread_local Segmentation seg;
                thread_local Ids ids;
                ids.clear();
                const std::string& s = items[i].first;
                unigram_decode<false, false>(trie, reinterpret_cast<const uint8_t*>(s.data()), int32_t(s.size()), seg, ids);
                if (is_self && ids.size() == 1 && ids[0] == int32_t(i)) {
                    self_hit[i] = 1;
                    return;
                }
                auto& loc = locals[tid];
                if (loc.empty()) loc.init(4096);
                for (int32_t id : ids) loc.add(uint64_t(id) + 1, items[i].second, true);
            });
            for (auto& loc : locals) {
                if (!loc.empty()) loc.for_each([&](uint64_t key, uint64_t c) { counts[key - 1] += c; });
            }
            if (is_self) {
                for (size_t i = 0; i < keep.size(); ++i)
                    if (self_hit[i]) counts[i] += keep[i].second;
            }
        }
        return counts;
    };

    auto redistribute = [&]() {
        auto counts = retokenize_counts(drop, false);
        for (size_t j = 0; j < keep.size(); ++j) keep[j].second += counts[j];
    };

    auto drop_dead = [&]() {
        build_trie();
        if (!drop.empty()) {
            redistribute();
            refresh_trie();
        }
        while (true) {
            const size_t prev_size = keep.size();
            auto counts = retokenize_counts(keep, true);
            compact_keep([&](size_t j) {
                if (counts[j] == 0) return false;
                keep[j].second = counts[j];
                return true;
            }, false);
            if (keep.size() == prev_size) break;
            build_trie();
        }
    };

    auto deletion_costs = [&](std::vector<double>* out_dtok = nullptr) {
        const double total = refresh_trie();
        const double eps = use_loo ? kLooEps : 0.0;
        const double tot_s = total + eps * double(keep.size());
        const double log_total = std::log(tot_s);
        std::vector<double> costs(keep.size(), std::numeric_limits<double>::infinity());
        if (out_dtok) out_dtok->assign(keep.size(), 0.0);
        parallel_for(keep.size(), n_threads, [&](size_t i, int) {
            if (keep[i].first.size() <= 1) return;
            thread_local std::vector<uint32_t> split;
            thread_local std::vector<std::pair<uint32_t, int32_t>> mult;
            alt_viterbi_split(trie, keep[i].first, split);
            mult.clear();
            for (uint32_t id : split) {
                auto it = std::find_if(mult.begin(), mult.end(), [&](const auto& kv) { return kv.first == id; });
                if (it != mult.end()) it->second += 1;
                else mult.emplace_back(id, 1);
            }
            const double f = double(keep[i].second), extra = double(split.size()) - 1.0;
            const double f_log_f = f * std::log(f) + (use_loo ? cur_phi[i] : 0.0);
            double cost = f_log_f - f * log_total + (total + extra * f) * std::log1p(extra * f / tot_s);
            for (const auto& [id, m] : mult) {
                const double cu = double(keep[id].second) + eps, mf = m * f;
                cost -= cu * std::log1p(mf / cu) + mf * std::log((cu + mf) / tot_s);
            }
            costs[i] = cost;
            if (out_dtok) (*out_dtok)[i] = extra * f;
        });
        return costs;
    };

    auto rank_less = [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
        return a.first < b.first;
    };
    const int64_t max_mvs = max_vocab_sizes.empty() ? 0 : *std::max_element(max_vocab_sizes.begin(), max_vocab_sizes.end());
    const size_t max_target = size_t(std::max<int64_t>(int64_t(kNumBytes), max_mvs - int64_t(kNumMetaTokens)));

    filter_at(2);
    if (!drop.empty()) {
        build_trie();
        redistribute();
    }
    const size_t switch_size = max_target > (SIZE_MAX >> 2) ? SIZE_MAX : std::max<size_t>(kNumBytes, max_target * 4);
    auto better = [&](const auto& a, const auto& b) {
        const bool sa = a.first.size() == 1, sb = b.first.size() == 1;
        if (sa != sb) return sa;
        return rank_less(a, b);
    };
    while (!refine_only && keep.size() > switch_size) {
        const size_t step = std::max(switch_size, keep.size() / 2);
        std::nth_element(keep.begin(), keep.begin() + step, keep.end(), better);
        drop.clear();
        drop.reserve(keep.size() - step);
        for (size_t j = step; j < keep.size(); ++j) drop.push_back(std::move(keep[j]));
        keep.resize(step);
        build_trie();
        redistribute();
        if (prog) prog->step(keep.size());
    }
    drop.clear();
    drop_dead();

    auto apply_drops = [&](const std::vector<uint8_t>& is_drop) {
        compact_keep([&](size_t j) { return !is_drop[j]; }, true);
        drop_dead();
    };

    auto refine_unified = [&](size_t need_del, double bud) -> bool {
        std::vector<double> dtok_all;
        auto costs = deletion_costs(&dtok_all);
        std::vector<uint32_t> multi;
        std::vector<double> dnll, dtok;
        for (size_t i = 0; i < keep.size(); ++i) {
            if (keep[i].first.size() > 1) {
                multi.push_back(uint32_t(i));
                dnll.push_back(costs[i]);
                dtok.push_back(dtok_all[i]);
            }
        }
        if (multi.empty()) return false;
        auto sel = solve_prune(trie, id_node, keep, multi, dnll, dtok, need_del, bud, n_threads);
        if (sel.empty()) return false;
        std::vector<uint8_t> is_drop(keep.size(), 0);
        for (size_t s : sel) is_drop[multi[s]] = 1;
        apply_drops(is_drop);
        return true;
    };

    auto refine_to = [&](size_t step) {
        if (use_loo || (min_compression > 0.0 && corpus_bytes > 0)) {
            refine_unified(keep.size() > step ? (keep.size() - step) : 0, tok_budget());
            return;
        }
        auto costs = deletion_costs();
        std::vector<size_t> idx(keep.size());
        std::iota(idx.begin(), idx.end(), 0);
        auto by_cost = [&](size_t a, size_t b) {
            return costs[a] != costs[b] ? costs[a] > costs[b] : rank_less(keep[a], keep[b]);
        };
        std::nth_element(idx.begin(), idx.begin() + step, idx.end(), by_cost);
        std::vector<uint8_t> is_drop(keep.size(), 0);
        for (size_t j = step; j < idx.size(); ++j) is_drop[idx[j]] = 1;
        apply_drops(is_drop);
    };

    std::vector<PieceCounts> finals;
    for (int64_t mvs : max_vocab_sizes) {
        const size_t target = size_t(std::max<int64_t>(int64_t(kNumBytes), mvs - int64_t(kNumMetaTokens)));
        while (keep.size() > target) {
            refine_to(std::max(target, keep.size() / 2));
            if (prog) prog->step(keep.size());
        }
        if (use_loo) {
            for (int rnd = 0; rnd < 2; ++rnd) {
                const double bud = tok_budget();
                if (!refine_unified(0, bud / double(2 - rnd))) break;
                if (prog) prog->step(keep.size());
            }
        }
        finals.push_back(keep);
    }
    return finals;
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

    template <typename F>
    void for_each_spill_batch(std::atomic<size_t>& next_bi, std::atomic<bool>& io_err, F&& on_batch) const {
        std::vector<uint8_t> rbuf;
        const size_t nb = spill_batches.size();
        for (size_t bi = next_bi.fetch_add(1, std::memory_order_relaxed);
             bi < nb && !io_err.load(std::memory_order_relaxed);
             bi = next_bi.fetch_add(1, std::memory_order_relaxed)) {
            const auto [lo, hi] = spill_batches[bi];
            const uint64_t base_off = spill_offs[lo];
            const size_t span_len = size_t(spill_offs[hi] - base_off);
            if (span_len == 0) continue;
            if (rbuf.size() < span_len) rbuf.resize(span_len);
            if (!spill.pread_all(rbuf.data(), span_len, base_off)) {
                io_err.store(true, std::memory_order_relaxed);
                break;
            }
            on_batch(bi, lo, hi, base_off, span_len, rbuf.data());
        }
    }

    void release() {
        std::vector<BigVec<uint8_t>>().swap(slabs);
        std::vector<SlabChunk>().swap(ram_chunks);
        std::vector<size_t>().swap(chunk_order);
        spill.close_all();
        std::vector<uint64_t>().swap(spill_offs);
        std::vector<std::pair<size_t, size_t>>().swap(spill_batches);
        std::vector<uint8_t>().swap(io_buf);
    }
};

struct AnyGramConfig {
    using FitFn = void* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int32_t, double, double, int, int);
    using DeleteFn = int (*)(void*, const uint32_t*, const uint32_t*, size_t, const uint32_t*,
                             const uint32_t*, const uint32_t*, size_t, int32_t, double, int,
                             double*, double*, uint64_t*);
    using ScoreLooFn = double (*)(void*, const uint32_t*, const uint32_t*, size_t, int32_t, double, int, double*);
    using FreeFn = void (*)(void*);

    FitFn fit = nullptr;
    DeleteFn del = nullptr;
    ScoreLooFn score_loo = nullptr;
    FreeFn free_fn = nullptr;
    int order = 0;  // 0 = inf, >= 2 = finite n-gram order

    bool enabled() const { return fit && del && free_fn; }
};

struct TokenStream {
    BigVec<uint32_t> tokens;
    BigVec<uint32_t> lens;
};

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
}

static PyObject* py_train(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs < 2) return py_err(PyExc_TypeError, "train(texts, max_vocab_sizes, ...) required");
    PyObject* texts = args[0];
    uint64_t max_len = 36, cache_mb = 4096;
    long workers = 1;
    bool isolate_digits = false, ensure_unicode = true, verbose = false;
    PyObject* ag_obj = nullptr;
    PyObject* mc_obj = nullptr;
    if (!parse_args({args, nargs, kwnames},
                    {{"max_piece_length", &max_len, 'u'}, {"isolate_digits", &isolate_digits, 'b'},
                     {"ensure_unicode", &ensure_unicode, 'b'}, {"workers", &workers, 'i'},
                     {"cache_mb", &cache_mb, 'u'}, {"verbose", &verbose, 'b'},
                     {"anygram_config", &ag_obj, 'O'}, {"min_compressions", &mc_obj, 'O'}}, 2)) return nullptr;
    AnyGramConfig ag;
    if (ag_obj && ag_obj != Py_None) {
        unsigned long long fp = 0, dp = 0, xp = 0, sp = 0;
        if (!PyArg_ParseTuple(ag_obj, "KKK|iK:anygram_config", &fp, &dp, &xp, &ag.order, &sp))
            return nullptr;
        if (ag.order < 0 || ag.order == 1)
            return py_err(PyExc_ValueError, "anygram_config order must be 0 ('inf') or >= 2");
        ag.fit = reinterpret_cast<AnyGramConfig::FitFn>(uintptr_t(fp));
        ag.del = reinterpret_cast<AnyGramConfig::DeleteFn>(uintptr_t(dp));
        ag.free_fn = reinterpret_cast<AnyGramConfig::FreeFn>(uintptr_t(xp));
        ag.score_loo = reinterpret_cast<AnyGramConfig::ScoreLooFn>(uintptr_t(sp));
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

    constexpr size_t kStartSize = 512;
    constexpr double kGrowth = 1.5;
    constexpr size_t kMaxPackedVocab = (1u << 20) - 1;
    const int n_workers = std::clamp(int(workers), 1, 64);
    std::vector<size_t> grow_targets(sizes.size());
    std::vector<uint8_t> comp_crossed(sizes.size(), 1);
    std::vector<double> tier_prev_loo(sizes.size(), std::numeric_limits<double>::infinity());
    size_t grow_target = kNumBytes;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] <= 0 && min_comps[i] > 0.0) {
            comp_crossed[i] = 0;
            grow_targets[i] = kMaxPackedVocab;
        } else {
            size_t ti = size_t(std::max<int64_t>(int64_t(kNumBytes), sizes[i] - int64_t(kNumMetaTokens)));
            grow_targets[i] = ti <= kNumBytes ? kNumBytes : size_t(std::ceil(double(ti) * kGrowth));
        }
        grow_target = std::max(grow_target, grow_targets[i]);
    }
    if (grow_target > kMaxPackedVocab)
        return py_err(PyExc_ValueError, "target vocab size exceeds 2^20 packed limit");

    // --- Round 0: Single pass reading Python texts + corpus cache + exact 256x256 pair counts ---
    CorpusCache cache(size_t(cache_mb) << 20);
    std::vector<std::array<uint64_t, 256>> thr_b0(n_workers);
    std::vector<std::vector<uint64_t>> thr_p0(n_workers, std::vector<uint64_t>(65536, 0));
    for (auto& a : thr_b0) a.fill(0);

    {
        Progress prog("Round 0 (256 bytes)", verbose);
        int rc = feed_texts_pipeline(texts, isolate_digits, n_workers,
                                     [&](const std::vector<std::string>& batch, int t) {
            auto& bc = thr_b0[t];
            uint64_t* pc = thr_p0[t].data();
            for (const auto& s : batch) {
                const auto* p = reinterpret_cast<const uint8_t*>(s.data());
                const size_t n = s.size();
                if (n == 0) continue;
                bc[p[0]] += 1;
                bool skip_same = false;
                for (size_t i = 1; i < n; ++i) {
                    uint8_t u = p[i - 1], v = p[i];
                    bc[v] += 1;
                    if (u == v) {
                        if (skip_same) { skip_same = false; continue; }
                        skip_same = true;
                    } else {
                        skip_same = false;
                    }
                    pc[(size_t(u) << 8) | v] += 1;
                }
            }
        }, &prog, [&](const std::vector<std::string>& batch) { cache.append_batch(batch); });
        if (rc != 0) return nullptr;
    }

    // Build initial 256 single-byte vocab with exact counts.
    PieceCounts keep;
    keep.reserve(std::min<size_t>(kStartSize * 16, std::max(kStartSize, grow_target)));
    std::vector<uint64_t> byte_cnt(256, 0);
    for (int t = 0; t < n_workers; ++t)
        for (size_t b = 0; b < 256; ++b) byte_cnt[b] += thr_b0[t][b];
    uint64_t corpus_bytes = 0;
    for (size_t b = 0; b < 256; ++b) {
        corpus_bytes += byte_cnt[b];
        keep.emplace_back(std::string(1, static_cast<char>(b)), std::max<uint64_t>(1, byte_cnt[b]));
    }

    // Pure-byte targets (<= 256 pieces, empty corpus, or max_piece_length < 2) are already exact after Round 0.
    std::vector<PieceCounts> results(sizes.size());
    std::vector<uint8_t> exported(sizes.size(), 0);
    size_t remaining = sizes.size();
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (grow_targets[i] <= kNumBytes || max_len < 2 || corpus_bytes == 0) {
            results[i] = keep;
            exported[i] = 1;
            --remaining;
        }
    }
    if (remaining == 0) return pack_piece_lists(results);

    std::unordered_set<std::string> tried_set;
    tried_set.reserve(grow_target * 2);
    for (const auto& kv : keep) tried_set.insert(kv.first);

    auto xlnx = [](double x) { return x > 0.0 ? x * std::log(x) : 0.0; };
    auto score_pair_gain = [&](double total, double cu, double cv, double cnt, bool same) -> double {
        double fe = same ? std::min(cnt, std::floor(cu * 0.5)) : std::min({cnt, cu, cv});
        if (fe < 1.0) return NEG_INF;
        double g = xlnx(total) - xlnx(std::max(1.0, total - fe)) + xlnx(fe) - (xlnx(cu) - xlnx(cu - (same ? 2.0 : 1.0) * fe));
        return same ? g : g - (xlnx(cv) - xlnx(cv - fe));
    };

    struct ScoredPair { double gain; uint64_t cnt; uint32_t u, v; };
    auto by_gain = [&](const ScoredPair& a, const ScoredPair& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        if (keep[a.u].first != keep[b.u].first) return keep[a.u].first < keep[b.u].first;
        return keep[a.v].first < keep[b.v].first;
    };
    auto collect_top_pairs = [&](std::vector<ScoredPair>& scored, size_t need, PieceCounts& dst) {
        if (scored.empty() || need == 0) return;
        const size_t top_k = std::min(scored.size(), std::max(need * 3, need + 512));
        if (top_k < scored.size())
            std::nth_element(scored.begin(), scored.begin() + top_k, scored.end(), by_gain);
        std::sort(scored.begin(), scored.begin() + top_k, by_gain);
        size_t added = 0;
        auto try_range = [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi && added < need; ++i) {
                std::string m = keep[scored[i].u].first + keep[scored[i].v].first;
                if (tried_set.insert(m).second) {
                    dst.emplace_back(std::move(m), std::max<uint64_t>(1, scored[i].cnt));
                    ++added;
                }
            }
        };
        try_range(0, top_k);
        if (added < need && top_k < scored.size()) {
            std::sort(scored.begin() + top_k, scored.end(), by_gain);
            try_range(top_k, scored.size());
        }
    };

    // Apply Round 0 dense 256x256 byte-pair merges immediately (zero extra scan!).
    if (grow_target > kNumBytes) {
        std::vector<uint8_t> ukind(256);
        for (size_t b = 0; b < 256; ++b) ukind[b] = utf8_piece_kind(keep[b].first);
        double total0 = 0.0;
        for (size_t b = 0; b < 256; ++b) total0 += double(keep[b].second);
        std::vector<ScoredPair> scored0;
        scored0.reserve(8192);
        for (uint32_t u = 0; u < 256; ++u) {
            for (uint32_t v = 0; v < 256; ++v) {
                if (ensure_unicode && !utf8_merge_ok(ukind[u], ukind[v])) continue;
                uint64_t c = 0;
                for (int t = 0; t < n_workers; ++t) c += thr_p0[t][(size_t(u) << 8) | v];
                if (c < 2) continue;
                double g = score_pair_gain(total0, double(keep[u].second), double(keep[v].second),
                                           double(c), u == v);
                if (g > 0.0) scored0.push_back({g, c, u, v});
            }
        }
        collect_top_pairs(scored0, kStartSize - keep.size(), keep);
    }
    thr_p0.clear();
    thr_p0.shrink_to_fit();
    cache.prepare();

    auto strip_incomplete_utf8 = [&](PieceCounts& pcs) {
        if (!ensure_unicode) return;
        size_t byte_pos[256];
        std::fill_n(byte_pos, 256, SIZE_MAX);
        PieceCounts clean;
        clean.reserve(pcs.size());
        std::vector<std::pair<std::string, uint64_t>> bad_trans;
        for (auto& kv : pcs) {
            if (kv.first.size() == 1) {
                byte_pos[uint8_t(kv.first[0])] = clean.size();
                clean.push_back(std::move(kv));
            } else if (utf8_piece_kind(kv.first) == 0) {
                clean.push_back(std::move(kv));
            } else {
                bad_trans.push_back(std::move(kv));
            }
        }
        for (const auto& kv : bad_trans) {
            for (uint8_t b : kv.first) {
                if (byte_pos[b] != SIZE_MAX) clean[byte_pos[b]].second += kv.second;
            }
        }
        pcs = std::move(clean);
    };

    // Unified three-tier unordered corpus scan (RAM LPT slabs / POSIX pread spill / streaming pipeline).
    auto scan_corpus = [&](auto&& on_span, Progress* prog = nullptr) -> bool {
        if (cache.cached()) {
            std::atomic<size_t> next_i{0};
            std::atomic<bool> io_err{false};
            const size_t nc = cache.n_chunks();
            {
                AllowThreads gil;
                run_threads(n_workers, [&](int tid) {
                    Segmentation seg;
                    Ids ids;
                    if (cache.in_ram) {
                        for (size_t lo = next_i.fetch_add(32, std::memory_order_relaxed); lo < nc;
                             lo = next_i.fetch_add(32, std::memory_order_relaxed)) {
                            for (size_t i = lo, hi = std::min(nc, lo + 32); i < hi; ++i) {
                                const auto& rc = cache.ram_chunks[cache.chunk_order[i]];
                                on_span(cache.slabs[rc.slab].data() + rc.off, rc.len, tid, seg, ids);
                            }
                        }
                    } else {
                        cache.for_each_spill_batch(next_i, io_err,
                                                   [&](size_t, size_t lo, size_t hi, uint64_t base_off,
                                                       size_t, const uint8_t* rbuf) {
                            for (size_t i = lo; i < hi; ++i) {
                                size_t off = size_t(cache.spill_offs[i] - base_off);
                                size_t len = size_t(cache.spill_offs[i + 1] - cache.spill_offs[i]);
                                if (len > 0) on_span(rbuf + off, len, tid, seg, ids);
                            }
                        });
                    }
                });
            }
            if (io_err.load()) {
                PyErr_SetString(PyExc_OSError, "failed reading temporary spill file");
                return false;
            }
            return true;
        }
        return feed_texts_pipeline(texts, isolate_digits, n_workers,
                                   [&](const std::vector<std::string>& batch, int tid) {
            thread_local Segmentation seg;
            thread_local Ids ids;
            for (const auto& sp : batch) {
                if (!sp.empty()) on_span(reinterpret_cast<const uint8_t*>(sp.data()), sp.size(), tid, seg, ids);
            }
        }, prog) == 0;
    };

    // Encode the full corpus with `vocab` into exact counts, optionally producing a contiguous token
    // stream (`out`), returning the built trie (`out_trie`), or accumulating exact self-consistent
    // document-level 1st-order LOO log-counts (`out_phi_loo`) in the same single pass. All three
    // storage tiers share one deterministic pass independent of thread scheduling.
    auto encode_stream = [&](const PieceCounts& vocab, TokenStream* out, std::vector<uint64_t>* counts,
                             DoubleArrayTrie* out_trie = nullptr,
                             std::vector<double>* out_phi_loo = nullptr) -> bool {
        const size_t Vn = vocab.size(), nc = cache.n_chunks();
        const bool want_phi = (out_phi_loo != nullptr);
        const bool want_cnt = (counts != nullptr || want_phi);
        DoubleArrayTrie enc_trie;
        {
            AllowThreads gil;
            build_vocab_trie(vocab, enc_trie);
        }
        std::vector<BigVec<uint64_t>> thr_cnt(want_cnt ? n_workers : 0);
        if (want_cnt)
            for (int t = 0; t < n_workers; ++t) thr_cnt[t].assign(Vn, 0);
        std::vector<BigVec<uint32_t>> thr_df1(want_phi ? n_workers : 0);
        std::vector<PackedPairMap> thr_cd(want_phi ? n_workers : 0);
        std::vector<ShardedPackedPairs::FlushScratch> thr_cd_scratch(want_phi ? n_workers : 0);
        std::vector<std::vector<std::pair<uint32_t, uint64_t>>> thr_huge(want_phi ? n_workers : 0);
        ShardedPackedPairs cd_table;
        constexpr size_t kCdLocalCap = 1u << 16;
        if (want_phi) {
            for (int t = 0; t < n_workers; ++t) {
                thr_df1[t].assign(Vn, 0);
                thr_cd[t].init(kCdLocalCap);
            }
        }
        auto encode_span = [&](const uint8_t* ptr, size_t len, BigVec<uint32_t>* toks,
                               uint64_t* tcnt, int tid, std::vector<uint32_t>& doc_ids,
                               Segmentation& seg, Ids& ids) -> size_t {
            constexpr size_t kWin = 16u << 20;
            size_t emitted = 0;
            if (want_phi) doc_ids.clear();
            for (size_t pos = 0; pos < len;) {
                const int32_t clen = int32_t(std::min(kWin, len - pos));
                const bool last = (pos + size_t(clen) == len);
                ids.clear();
                int32_t used = unigram_decode<false, false, false, false>(
                    enc_trie, ptr + pos, clen, seg, ids, nullptr, 0, -1.0, nullptr, last);
                if (used <= 0) break;
                if (toks) {
                    const size_t m = ids.size(), old = toks->size();
                    toks->resize(old + m);
                    uint32_t* __restrict dst = toks->data() + old;
                    const int32_t* __restrict src = ids.data();
                    if (tcnt) {
                        for (size_t j = 0; j < m; ++j) {
                            const uint32_t id = uint32_t(src[m - 1 - j]);
                            dst[j] = id;
                            tcnt[id] += 1;
                        }
                    } else {
                        for (size_t j = 0; j < m; ++j) dst[j] = uint32_t(src[m - 1 - j]);
                    }
                } else if (want_phi) {
                    const size_t m = ids.size(), old = doc_ids.size();
                    doc_ids.resize(old + m);
                    for (size_t j = 0; j < m; ++j) {
                        const uint32_t id = uint32_t(ids[j]);
                        doc_ids[old + j] = id;
                        tcnt[id] += 1;
                    }
                } else if (tcnt) {
                    for (int32_t id : ids) tcnt[id] += 1;
                }
                emitted += ids.size();
                pos += size_t(used);
            }
            if (want_phi && !doc_ids.empty()) {
                std::sort(doc_ids.begin(), doc_ids.end());
                uint32_t* tdf1 = thr_df1[tid].data();
                PackedPairMap& tcd = thr_cd[tid];
                auto& tscr = thr_cd_scratch[tid];
                auto& thuge = thr_huge[tid];
                for (size_t i = 0, dn = doc_ids.size(); i < dn;) {
                    const uint32_t w = doc_ids[i];
                    size_t j = i + 1;
                    while (j < dn && doc_ids[j] == w) ++j;
                    const uint64_t cd = uint64_t(j - i);
                    if (cd == 1) {
                        tdf1[w] += 1;
                    } else if (cd < (1u << 20)) {
                        if (tcd.count + 512 > tcd.grow_limit) cd_table.flush_local<true>(tcd, tscr, tid);
                        tcd.add((uint64_t(w) << 20) | cd, 1, false);
                    } else {
                        thuge.emplace_back(w, cd);
                    }
                    i = j;
                }
            }
            return emitted;
        };
        if (!out) {
            if (!scan_corpus([&](const uint8_t* ptr, size_t len, int tid, Segmentation& seg, Ids& ids) {
                thread_local std::vector<uint32_t> doc_ids;
                encode_span(ptr, len, nullptr, want_cnt ? thr_cnt[tid].data() : nullptr, tid, doc_ids, seg, ids);
            })) return false;
        } else {
            struct FlatBatch { BigVec<uint32_t> toks; std::vector<uint32_t> lens; };
            const size_t kRamBatch = std::clamp(nc / std::max<size_t>(1, size_t(n_workers) * 8),
                                                size_t(64), size_t(4096));
            const size_t n_ram_batches = (nc + kRamBatch - 1) / kRamBatch;
            std::vector<FlatBatch> batches(cache.in_ram ? n_ram_batches : cache.in_spill ? cache.spill_batches.size() : 0);
            if (cache.cached()) {
                std::atomic<size_t> next_i{0};
                std::atomic<bool> io_err{false};
                {
                    AllowThreads gil;
                    run_threads(n_workers, [&](int tid) {
                        uint64_t* tcnt = want_cnt ? thr_cnt[tid].data() : nullptr;
                        std::vector<uint32_t> doc_ids;
                        Segmentation seg;
                        Ids ids;
                        if (cache.in_ram) {
                            for (size_t bi = next_i.fetch_add(1, std::memory_order_relaxed); bi < n_ram_batches;
                                 bi = next_i.fetch_add(1, std::memory_order_relaxed)) {
                                const size_t lo = bi * kRamBatch, hi = std::min(nc, lo + kRamBatch);
                                auto& fb = batches[bi];
                                size_t est = 0;
                                for (size_t i = lo; i < hi; ++i) est += cache.ram_chunks[i].len;
                                fb.toks.reserve(est / 2 + (hi - lo) * 4);
                                fb.lens.reserve(hi - lo);
                                for (size_t i = lo; i < hi; ++i) {
                                    const auto& rc = cache.ram_chunks[i];
                                    fb.lens.push_back(uint32_t(encode_span(
                                        cache.slabs[rc.slab].data() + rc.off, rc.len, &fb.toks, tcnt, tid, doc_ids,
                                        seg, ids)));
                                }
                            }
                        } else {
                            cache.for_each_spill_batch(next_i, io_err,
                                                       [&](size_t bi, size_t lo, size_t hi, uint64_t base_off,
                                                           size_t span_len, const uint8_t* rbuf) {
                                auto& fb = batches[bi];
                                fb.toks.reserve(span_len / 2 + (hi - lo) * 4);
                                fb.lens.reserve(hi - lo);
                                for (size_t i = lo; i < hi; ++i) {
                                    size_t off = size_t(cache.spill_offs[i] - base_off);
                                    size_t len = size_t(cache.spill_offs[i + 1] - cache.spill_offs[i]);
                                    size_t n_tok = len ? encode_span(rbuf + off, len, &fb.toks,
                                                                     tcnt, tid, doc_ids, seg, ids) : 0;
                                    fb.lens.push_back(uint32_t(n_tok));
                                }
                            });
                        }
                    });
                }
                if (io_err.load()) {
                    PyErr_SetString(PyExc_OSError, "failed reading temporary spill file");
                    return false;
                }
            } else {
                std::mutex mu;
                int rc = feed_texts_pipeline(texts, isolate_digits, n_workers,
                                             [&](const std::vector<std::string>& batch, int tid, size_t bidx) {
                    FlatBatch fb;
                    size_t est_bytes = 0;
                    for (const auto& sp : batch) est_bytes += sp.size();
                    fb.toks.reserve(est_bytes / 2 + batch.size() * 4);
                    fb.lens.reserve(batch.size());
                    std::vector<uint32_t> doc_ids;
                    Segmentation seg;
                    Ids ids;
                    uint64_t* tcnt = want_cnt ? thr_cnt[tid].data() : nullptr;
                    for (const auto& sp : batch) {
                        if (sp.empty()) continue;
                        size_t n_tok = encode_span(reinterpret_cast<const uint8_t*>(sp.data()), sp.size(),
                                                   &fb.toks, tcnt, tid, doc_ids, seg, ids);
                        if (n_tok > 0) fb.lens.push_back(uint32_t(n_tok));
                    }
                    if (!fb.lens.empty()) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (bidx >= batches.size()) batches.resize(bidx + 1);
                        batches[bidx] = std::move(fb);
                    }
                });
                if (rc != 0) { out->tokens.clear(); out->lens.clear(); return false; }
            }
            AllowThreads gil;
            const size_t nb = batches.size();
            std::vector<size_t> toff(nb + 1, 0), loff(nb + 1, 0);
            for (size_t b = 0; b < nb; ++b) {
                toff[b + 1] = toff[b] + batches[b].toks.size();
                loff[b + 1] = loff[b] + batches[b].lens.size();
            }
            out->tokens.resize(toff[nb]);
            out->lens.resize(loff[nb]);
            parallel_for(nb, n_workers, [&](size_t b, int) {
                auto& fb = batches[b];
                if (!fb.toks.empty())
                    std::memcpy(out->tokens.data() + toff[b], fb.toks.data(),
                                fb.toks.size() * sizeof(uint32_t));
                if (!fb.lens.empty())
                    std::memcpy(out->lens.data() + loff[b], fb.lens.data(),
                                fb.lens.size() * sizeof(uint32_t));
                BigVec<uint32_t>().swap(fb.toks);
                std::vector<uint32_t>().swap(fb.lens);
            });
        }
        std::vector<uint64_t> local_cnt;
        std::vector<uint64_t>& cnt_ref = counts ? *counts : local_cnt;
        if (want_cnt) {
            AllowThreads gil;
            cnt_ref.assign(Vn, 0);
            parallel_for(Vn, n_workers, [&](size_t id, int) {
                uint64_t s = 0;
                for (int t = 0; t < n_workers; ++t) s += thr_cnt[t][id];
                cnt_ref[id] = s;
            });
            std::vector<BigVec<uint64_t>>().swap(thr_cnt);
        }
        if (want_phi) {
            AllowThreads gil;
            run_threads(n_workers, [&](int t) {
                if (!thr_cd[t].empty()) cd_table.flush_local<true>(thr_cd[t], thr_cd_scratch[t], t);
            });
            std::vector<PackedPairMap>().swap(thr_cd);
            std::vector<ShardedPackedPairs::FlushScratch>().swap(thr_cd_scratch);
            std::vector<int64_t> phi_acc(Vn, 0);
            parallel_for(kNumShards, n_workers, [&](size_t s, int) {
                auto& sh = cd_table.shards[s].map;
                if (sh.empty()) return;
                sh.for_each([&](uint64_t key40, uint64_t ndocs) {
                    const uint32_t w = uint32_t(key40 >> 20);
                    const uint64_t cd = key40 & 0xFFFFFu;
                    const uint64_t cm = cnt_ref[w] > cd ? (cnt_ref[w] - cd) : 0;
                    phi_acc[w] += int64_t(ndocs) * q1e6(double(cd) * std::log(double(cm) + kLooEps));
                });
                BigVec<uint64_t>().swap(sh.table);
                sh.overflow.clear();
                sh.count = 0;
            });
            for (int t = 0; t < n_workers; ++t) {
                for (const auto& [w, cd] : thr_huge[t]) {
                    const uint64_t cm = cnt_ref[w] > cd ? (cnt_ref[w] - cd) : 0;
                    phi_acc[w] += q1e6(double(cd) * std::log(double(cm) + kLooEps));
                }
            }
            out_phi_loo->assign(Vn, 0.0);
            parallel_for(Vn, n_workers, [&](size_t id, int) {
                uint64_t d1 = 0;
                for (int t = 0; t < n_workers; ++t) d1 += thr_df1[t][id];
                double p = double(phi_acc[id]) * 1e-6;
                if (d1 > 0) {
                    const uint64_t cm1 = cnt_ref[id] > 1 ? (cnt_ref[id] - 1) : 0;
                    p += double(d1) * std::log(double(cm1) + kLooEps);
                }
                (*out_phi_loo)[id] = p;
            });
        }
        if (out_trie) *out_trie = std::move(enc_trie);
        return true;
    };

    // Unified 2-round constrained high-order pruner solving:
    //   min BPB-n(V)   s.t.   |V| <= target (if target > 0),  B/Tok(V) >= min_comp (if min_comp > 0).
    // Uses the single KKT dual solver `solve_prune` with the trie nested-split conservative upper bound.
    auto anygram_prune = [&](PieceCounts vocab, size_t target, double min_comp, Progress* prog,
                             bool& py_ok) -> PieceCounts {
        std::vector<uint64_t> counts;
        bool counts_fresh = false;
        constexpr int kMaxRounds = 2;

        for (int rnd = 0; rnd < kMaxRounds; ++rnd) {
            TokenStream stream;
            DoubleArrayTrie enc_trie;
            if (!encode_stream(vocab, &stream, &counts, &enc_trie)) { py_ok = false; return {}; }
            counts_fresh = true;
            if (stream.lens.empty()) return vocab;
            const size_t Vn = vocab.size();
            const uint64_t cur_tok = uint64_t(stream.tokens.size());
            if (rnd > 0 && min_comp > 0.0 && double(corpus_bytes) / double(cur_tok) <= min_comp &&
                (target == 0 || Vn <= target)) {
                enc_trie.reset();
                break;
            }
            double total_cnt = 0.0;
            for (size_t id = 0; id < Vn; ++id) {
                vocab[id].second = (vocab[id].first.size() == 1) ? std::max<uint64_t>(1, counts[id]) : counts[id];
                total_cnt += double(vocab[id].second);
            }
            const double log_tot = std::log(std::max(total_cnt, 1.0));
            std::vector<int32_t> word_node(Vn, -1);
            for (size_t id = 0; id < Vn; ++id) {
                int32_t node = 0;
                for (uint8_t b : vocab[id].first) node = enc_trie.step<false>(node, b);
                word_node[id] = node;
                if (node >= 0) {
                    double sc = (counts[id] > 0 || vocab[id].first.size() == 1)
                                    ? (std::log(double(vocab[id].second)) - log_tot)
                                    : NEG_INF;
                    enc_trie.fwd_score[node] = sc;
                    if (vocab[id].first.size() == 1) enc_trie.root[uint8_t(vocab[id].first[0])].score = sc;
                }
            }
            std::vector<uint32_t> multi;
            for (size_t id = 0; id < Vn; ++id)
                if (vocab[id].first.size() > 1 && counts[id] > 0) multi.push_back(uint32_t(id));
            std::vector<std::vector<uint32_t>> cand_splits(multi.size());
            parallel_for(multi.size(), n_workers, [&](size_t j, int) {
                alt_viterbi_split(enc_trie, vocab[multi[j]].first, cand_splits[j]);
            });

            std::vector<uint32_t> sw, stoks, soffs;
            sw.reserve(multi.size());
            stoks.reserve(multi.size() * 3);
            soffs.reserve(multi.size() + 1);
            soffs.push_back(0);
            for (size_t j = 0; j < multi.size(); ++j) {
                if (cand_splits[j].size() < 2) continue;
                sw.push_back(multi[j]);
                stoks.insert(stoks.end(), cand_splits[j].begin(), cand_splits[j].end());
                soffs.push_back(uint32_t(stoks.size()));
            }
            std::vector<std::vector<uint32_t>>().swap(cand_splits);

            const size_t ncand = sw.size();
            std::vector<double> lg(ncand, 0.0), rg(ncand, 0.0);
            std::vector<uint64_t> cc(ncand, 0);
            bool ok = true;
            if (ncand > 0) {
                AllowThreads gil;
                void* h = ag.fit(stream.tokens.data(), stream.lens.data(), stream.lens.size(),
                                 uint32_t(Vn), 0, 1e5, kLooEps, n_workers, 0);
                int rc = -1;
                if (h) {
                    rc = ag.del(h, stream.tokens.data(), stream.lens.data(), stream.lens.size(),
                                sw.data(), stoks.data(), soffs.data(), ncand, ag.order, 1.0,
                                n_workers, lg.data(), rg.data(), cc.data());
                    ag.free_fn(h);
                }
                ok = (rc == 0);
            }
            BigVec<uint32_t>().swap(stream.tokens);
            BigVec<uint32_t>().swap(stream.lens);
            if (!ok) {
                enc_trie.reset();
                if (verbose)
                    std::fprintf(stderr, "[Prune] any-gram scoring failed; falling back to unigram_prune\n");
                AllowThreads gil;
                const int64_t fb_k = target > 0 ? int64_t(target + kNumMetaTokens)
                                                : std::numeric_limits<int64_t>::max();
                auto out = unigram_prune(std::move(vocab), {fb_k}, size_t(max_len), n_workers, true, prog,
                                         min_comp, corpus_bytes);
                return out.empty() ? PieceCounts{} : std::move(out[0]);
            }

            std::vector<uint8_t> dead(Vn, 0);
            size_t ndel = 0;
            for (size_t id = 0; id < Vn; ++id)
                if (vocab[id].first.size() > 1 && counts[id] == 0) { dead[id] = 1; ++ndel; }
            std::vector<double> dnll(ncand), dtok(ncand);
            for (size_t i = 0; i < ncand; ++i) {
                dnll[i] = -(lg[i] + rg[i]);
                dtok[i] = double(soffs[i + 1] - soffs[i] - 1) * double(cc[i]);
            }
            const int rem = kMaxRounds - rnd;
            const size_t eff_need = (target > 0 && Vn > target + ndel) ? (Vn - target - ndel) : 0;
            const size_t step_need = (eff_need + size_t(rem) - 1) / size_t(rem);
            const double bud = (min_comp > 0.0)
                                   ? std::max(0.0, double(corpus_bytes) / min_comp - double(cur_tok))
                                   : std::numeric_limits<double>::infinity();
            const double rbud = bud / double(rem);
            auto sel = solve_prune(enc_trie, word_node, vocab, sw, dnll, dtok, step_need, rbud, n_workers);
            enc_trie.reset();
            for (size_t s : sel)
                if (uint32_t w = sw[s]; !dead[w]) { dead[w] = 1; ++ndel; }
            if (ndel == 0) break;
            PieceCounts next;
            next.reserve(Vn - ndel);
            for (size_t id = 0; id < Vn; ++id)
                if (!dead[id]) next.push_back(std::move(vocab[id]));
            vocab = std::move(next);
            counts_fresh = false;
        }
        if (!counts_fresh && !encode_stream(vocab, nullptr, &counts)) { py_ok = false; return {}; }
        PieceCounts out;
        out.reserve(vocab.size());
        for (size_t id = 0; id < vocab.size(); ++id) {
            const bool single = vocab[id].first.size() == 1;
            if (single || counts[id] > 0)
                out.emplace_back(std::move(vocab[id].first), single ? std::max<uint64_t>(1, counts[id]) : counts[id]);
        }
        AllowThreads gil;
        const int64_t cap_k = target > 0 ? int64_t(target + kNumMetaTokens)
                                         : std::numeric_limits<int64_t>::max();
        auto pruned = unigram_prune(std::move(out), {cap_k}, size_t(max_len), n_workers, true);
        return pruned.empty() ? PieceCounts{} : std::move(pruned[0]);
    };

    auto export_from = [&](PieceCounts snap, const std::vector<size_t>& due) -> bool {
        if (due.empty()) return true;
        strip_incomplete_utf8(snap);
        std::vector<double> snap_phi;
        if (!ag.enabled() && corpus_bytes > 0 && max_len >= 2) {
            std::vector<uint64_t> counts;
            if (!encode_stream(snap, nullptr, &counts, nullptr, &snap_phi)) return false;
            for (size_t id = 0; id < snap.size(); ++id)
                snap[id].second = (snap[id].first.size() == 1) ? std::max<uint64_t>(1, counts[id]) : counts[id];
        }
        for (size_t k = 0; k < due.size(); ++k) {
            const size_t idx = due[k];
            const double mc = min_comps[idx];
            const size_t target = (sizes[idx] > 0)
                                      ? size_t(std::max<int64_t>(int64_t(kNumBytes), sizes[idx] - int64_t(kNumMetaTokens)))
                                      : 0;
            char cbuf[32];
            std::snprintf(cbuf, sizeof(cbuf), "%.2f", mc);
            std::string plabel = "Prune (";
            if (sizes[idx] > 0) plabel += "K=" + std::to_string(sizes[idx]);
            if (mc > 0.0) plabel += (sizes[idx] > 0 ? ", " : "") + std::string("C>=") + cbuf;
            plabel += ")";
            Progress prog(plabel, verbose);
            PieceCounts src = (k + 1 == due.size()) ? std::move(snap) : snap;
            if (ag.enabled() && (target == 0 || target > kNumBytes) && max_len >= 2) {
                bool py_ok = true;
                results[idx] = anygram_prune(std::move(src), target, mc, &prog, py_ok);
                if (!py_ok) return false;
                prog.result = results[idx].size();
            } else {
                AllowThreads gil;
                const int64_t req_k = sizes[idx] > 0 ? sizes[idx] : std::numeric_limits<int64_t>::max();
                auto out = unigram_prune(std::move(src), {req_k}, size_t(max_len), n_workers, true, &prog,
                                         mc, corpus_bytes, snap_phi.empty() ? nullptr : &snap_phi);
                if (!out.empty()) {
                    prog.result = out[0].size();
                    results[idx] = std::move(out[0]);
                }
            }
            exported[idx] = 1;
            --remaining;
        }
        return true;
    };

    DoubleArrayTrie trie;
    std::vector<PackedPairMap> thr_loc(n_workers);
    std::vector<ShardedPackedPairs::FlushScratch> thr_scratch(n_workers);
    auto release_grow_state = [&]() {
        trie.reset();
        std::unordered_set<std::string>().swap(tried_set);
        std::vector<PackedPairMap>().swap(thr_loc);
        std::vector<ShardedPackedPairs::FlushScratch>().swap(thr_scratch);
    };
    auto release_caches = [&]() {
        cache.release();
        release_grow_state();
    };
    size_t step_cap = std::min(kMaxPackedVocab, std::max(keep.size() + 1, size_t(double(keep.size()) * kGrowth)));
    bool growing = (keep.size() < grow_target);
    int round_num = 0;

    while (remaining > 0) {
        ++round_num;
        grow_target = kNumBytes;
        for (size_t i = 0; i < sizes.size(); ++i)
            if (!exported[i]) grow_target = std::max(grow_target, grow_targets[i]);
        const bool need_more = growing && (keep.size() < grow_target);
        if (!need_more) {
            growing = false;
            thr_loc.assign(n_workers, {});
            thr_scratch.assign(n_workers, {});
        }
        const size_t V = keep.size();
        if (V >= (1u << 20)) return py_err(PyExc_ValueError, "vocab size exceeds 2^20 packed limit");
        constexpr size_t local_cap = 1u << 18;

        ShardedPackedPairs pair_table;
        double total = 0.0;
        uint64_t total_tok = 0;
        {
            std::vector<uint32_t> pmeta;  // (plen << 3) | ukind
            {
                AllowThreads gil;
                build_vocab_trie(keep, trie, &pmeta, ensure_unicode);
            }
            std::vector<BigVec<uint64_t>> thr_tok(n_workers);
            for (int t = 0; t < n_workers; ++t) thr_tok[t].assign(V, 0);

            auto process_span = [&](const uint8_t* ptr, size_t len, uint64_t* tcnt, PackedPairMap& loc,
                                    ShardedPackedPairs::FlushScratch& scratch, int tid,
                                    Segmentation& seg, Ids& ids, bool count_pairs) {
                constexpr size_t kWin = 16u << 20;  // 16 MiB safety cap (exact full-doc decode on all real docs)
                const uint32_t* __restrict meta = pmeta.data();
                int32_t prev_tail = -1;
                uint32_t prev_meta = 0;
                bool skip_same = false;
                size_t added_since_check = 0;
                auto add_pair = [&](uint32_t u, uint32_t mu, uint32_t v, uint32_t mv) {
                    if (u == v) {
                        if (skip_same) { skip_same = false; return; }
                        skip_same = true;
                    } else {
                        skip_same = false;
                    }
                    if (size_t(mu >> 3) + size_t(mv >> 3) > max_len) return;
                    if (ensure_unicode && !utf8_merge_ok(uint8_t(mu & 7u), uint8_t(mv & 7u))) return;
                    if ((++added_since_check & 127) == 0 && loc.count + 512 > loc.grow_limit)
                        pair_table.flush_local(loc, scratch, tid);
                    loc.add((uint64_t(u) << 20) | uint64_t(v), 1, false);
                };
                for (size_t pos = 0; pos < len;) {
                    const int32_t clen = int32_t(std::min(kWin, len - pos));
                    const bool last = (pos + size_t(clen) == len);
                    ids.clear();
                    int32_t used = unigram_decode<false, false, false, false>(
                        trie, ptr + pos, clen, seg, ids, nullptr, 0, -1.0, nullptr, last);
                    if (used <= 0) break;
                    const size_t m = ids.size();
                    if (count_pairs && m > 0) {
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
                    } else {
                        for (int32_t id : ids) tcnt[id] += 1;
                    }
                    pos += size_t(used);
                }
                if (count_pairs && loc.count + 512 > loc.grow_limit) pair_table.flush_local(loc, scratch, tid);
            };

            std::string label = need_more ? ("Merge R" + std::to_string(round_num) + " (V=" + std::to_string(V) + ")")
                                          : ("Final Sync (V=" + std::to_string(V) + ")");
            if (need_more) {
                for (int t = 0; t < n_workers; ++t) {
                    if (thr_loc[t].table.size() != local_cap) thr_loc[t].init(local_cap);
                    else thr_loc[t].clear();
                }
            }
            {
                Progress prog(label, verbose);
                if (!scan_corpus([&](const uint8_t* ptr, size_t len, int tid, Segmentation& seg, Ids& ids) {
                    process_span(ptr, len, thr_tok[tid].data(), thr_loc[tid], thr_scratch[tid], tid, seg, ids, need_more);
                }, &prog)) return nullptr;
                if (need_more) {
                    AllowThreads gil;
                    run_threads(n_workers, [&](int tid) {
                        if (!thr_loc[tid].empty()) pair_table.flush_local(thr_loc[tid], thr_scratch[tid], tid);
                    });
                }
            }

            // Reduce exact token counts & drop zero-count multi-byte ghosts (keeping original IDs for pair lookup).
            {
                AllowThreads gil;
                parallel_for(V, n_workers, [&](size_t id, int) {
                    uint64_t s = 0;
                    for (int t = 0; t < n_workers; ++t) s += thr_tok[t][id];
                    keep[id].second = s;
                });
                for (size_t id = 0; id < V; ++id) {
                    total_tok += keep[id].second;
                    if (keep[id].first.size() == 1 && keep[id].second == 0) keep[id].second = 1;
                    total += double(keep[id].second);
                }
            }
        }
        const double cur_comp = total_tok ? double(corpus_bytes) / double(total_tok) : 1.0;

        auto finish_export = [&](PieceCounts&& final_vocab, const std::vector<size_t>& due) -> bool {
            keep.clear();
            release_grow_state();
            if (!export_from(std::move(final_vocab), due)) return false;
            release_caches();
            return true;
        };

        if (!need_more) {
            PieceCounts alive;
            alive.reserve(V);
            for (size_t id = 0; id < V; ++id)
                if (keep[id].first.size() == 1 || keep[id].second > 0) alive.push_back(std::move(keep[id]));
            std::vector<size_t> due;
            for (size_t i = 0; i < sizes.size(); ++i)
                if (!exported[i]) due.push_back(i);
            if (!finish_export(std::move(alive), due)) return nullptr;
            break;
        }

        size_t alive_now = 0;
        for (size_t id = 0; id < V; ++id)
            if (keep[id].first.size() == 1 || keep[id].second > 0) ++alive_now;
        size_t want_total = std::max(alive_now + 1, step_cap);
        size_t need = want_total > alive_now ? (want_total - alive_now) : 0;

        // Parallel scoring across all 256 packed shards with lossless per-shard cap + eager shard release!
        PieceCounts new_pieces;
        {
            AllowThreads gil;
            const size_t shard_cap = std::max(need * 3 + 512, size_t(4096));
            std::vector<std::vector<ScoredPair>> shard_out(kNumShards);
            parallel_for(kNumShards, n_workers, [&](size_t s, int) {
                auto& sh = pair_table.shards[s].map;
                if (sh.empty()) return;
                auto& dst = shard_out[s];
                dst.reserve(std::min(sh.count, shard_cap));
                sh.for_each([&](uint64_t key40, uint64_t cnt) {
                    if (cnt < 2) return;
                    uint32_t u = uint32_t(key40 >> 20), v = uint32_t(key40 & 0xFFFFFu);
                    double g = score_pair_gain(total, double(keep[u].second), double(keep[v].second),
                                               double(cnt), u == v);
                    if (g > 0.0) dst.push_back({g, cnt, u, v});
                });
                BigVec<uint64_t>().swap(sh.table);
                sh.overflow.clear();
                sh.count = 0;
                if (dst.size() > shard_cap) {
                    std::nth_element(dst.begin(), dst.begin() + shard_cap, dst.end(), by_gain);
                    dst.resize(shard_cap);
                }
            });
            size_t tot_sc = 0;
            for (const auto& v : shard_out) tot_sc += v.size();
            std::vector<ScoredPair> scored;
            scored.reserve(tot_sc);
            for (auto& v : shard_out) {
                scored.insert(scored.end(), v.begin(), v.end());
                std::vector<ScoredPair>().swap(v);
            }
            collect_top_pairs(scored, need, new_pieces);
        }

        PieceCounts next_keep;
        next_keep.reserve(alive_now + new_pieces.size());
        for (size_t id = 0; id < V; ++id) {
            if (keep[id].first.size() == 1 || keep[id].second > 0) next_keep.push_back(std::move(keep[id]));
        }

        // For compression-only tiers (K = unbounded), probe document-level LOO NLL once cur_comp >= C
        // (after pair_table is freed) and stop growing 2 rounds after LOO NLL first worsens.
        bool need_loo_probe = false;
        if (!new_pieces.empty()) {
            for (size_t i = 0; i < sizes.size(); ++i)
                if (!exported[i] && !comp_crossed[i] && cur_comp >= min_comps[i]) need_loo_probe = true;
        }
        if (need_loo_probe) {
            PieceCounts probe = next_keep;
            strip_incomplete_utf8(probe);
            double cur_loo = std::numeric_limits<double>::infinity();
            if (!ag.enabled()) {
                std::vector<uint64_t> c1;
                std::vector<double> phi1;
                if (!encode_stream(probe, nullptr, &c1, nullptr, &phi1)) return nullptr;
                double t_tot = 0.0, sum_phi = 0.0;
                for (size_t id = 0; id < probe.size(); ++id) {
                    t_tot += double(c1[id]);
                    sum_phi += phi1[id];
                }
                cur_loo = t_tot > 0.0 ? (t_tot * std::log(t_tot + kLooEps * double(probe.size())) - sum_phi) : 0.0;
            } else if (ag.score_loo) {
                TokenStream st;
                if (!encode_stream(probe, &st, nullptr)) return nullptr;
                if (!st.lens.empty()) {
                    AllowThreads gil;
                    void* h = ag.fit(st.tokens.data(), st.lens.data(), st.lens.size(),
                                     uint32_t(probe.size()), 0, 1e5, kLooEps, n_workers, 0);
                    if (h) {
                        double bits = ag.score_loo(h, st.tokens.data(), st.lens.data(), st.lens.size(),
                                                   ag.order, 1.0, n_workers, nullptr);
                        ag.free_fn(h);
                        if (bits >= 0.0) cur_loo = bits;
                    }
                }
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (!exported[i] && !comp_crossed[i] && cur_comp >= min_comps[i]) {
                    if (cur_loo > tier_prev_loo[i]) {
                        comp_crossed[i] = 1;
                        grow_targets[i] = std::min(kMaxPackedVocab,
                                                   size_t(std::ceil(double(V) * kGrowth * kGrowth)));
                    } else {
                        tier_prev_loo[i] = cur_loo;
                    }
                }
            }
        }

        // Export any target whose growth threshold is first crossed at this round's V (or all if saturated/capped).
        std::vector<size_t> due;
        for (size_t i = 0; i < sizes.size(); ++i) {
            bool hit_cap = new_pieces.empty() || (sizes[i] <= 0 && V >= kMaxPackedVocab);
            if (!exported[i] && (hit_cap || (comp_crossed[i] && V >= grow_targets[i]))) due.push_back(i);
        }
        if (!due.empty()) {
            if (new_pieces.empty() || due.size() == remaining) {
                if (!finish_export(std::move(next_keep), due)) return nullptr;
                break;
            }
            if (!export_from(next_keep, due)) return nullptr;
        }

        for (auto& kv : new_pieces) next_keep.push_back(std::move(kv));
        keep = std::move(next_keep);
        step_cap = std::min(kMaxPackedVocab, std::max(keep.size() + 1, size_t(double(keep.size()) * kGrowth)));
    }

    return pack_piece_lists(results);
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

static PyObject* py_unigram_prune(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (nargs < 1) return py_err(PyExc_TypeError, "unigram_prune(pieces, max_vocab_sizes=None, ...) required");
    PyObject* sizes_obj = nullptr;
    uint64_t max_len = UINT64_MAX;
    long workers = 1;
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
        Progress prog("Prune", false);
        AllowThreads gil;
        return unigram_prune(std::move(pieces), sizes, eff_max_len,
                             static_cast<int>(std::max(1L, workers)), false, &prog);
    }();
    if (drop_only) {
        return vec_to_list(finals[0], [](const auto& kv) {
            return Py_BuildValue("(y#K)", kv.first.data(), static_cast<Py_ssize_t>(kv.first.size()), kv.second);
        });
    }
    return pack_piece_lists(finals);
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
