// ThreadSanitizer harness for concurrent read-only encoding across 16 threads.
// Mixes deterministic Viterbi and sampled decoding with offsets against a shared core
// loaded from a .bpk model (or an in-memory fallback vocabulary) to detect data races.
//
// Blogs:
// - https://kexue.fm/archives/9752

#include "../../bytepiece/_core.cpp"
#include <cstdio>
#include <fstream>
#include <thread>
using namespace bp;

int main(int argc, char** argv) {
    TokenizerCore core;
    std::vector<uint8_t> bin;
    if (argc > 1) {
        std::ifstream mf(argv[1], std::ios::binary);
        bin.assign(std::istreambuf_iterator<char>(mf), std::istreambuf_iterator<char>());
        if (bin.empty() || !core.load_binary(bin.data(), bin.size(), nullptr)) return 1;
    } else {
        TrieEntries entries;
        for (int i = 0; i < 256; ++i)
            entries.emplace_back(std::string(1, char(i)), TrieVal{-5.0, i + 3, 1});
        entries.emplace_back("今天天气", TrieVal{-1.0, 259, 6});
        core.resize_vocab(260);
        for (size_t i = 0; i < kNumMetaTokens; ++i) core.store_piece(i, kMetaPieces[i], true);
        core.invalidate_added();
        for (const auto& [p, v] : entries) {
            core.store_piece(v.id, p, false);
            core.scores[v.id] = v.score;
        }
        core.trie.build(std::move(entries));
        core.build_accelerators();
    }
    core.resize_vocab(std::max<size_t>(core.pieces.size(), 250001));
    core.register_added({"<s>", 250000, false, false, true, true});

    std::vector<std::thread> pool;
    std::atomic<uint64_t> total{0};
    for (int t = 0; t < 16; ++t) {
        pool.emplace_back([&, t] {
            EncodeParams params;
            params.want_offsets = (t & 1);
            params.alpha = (t & 2) ? 0.5 : -1.0;
            Ids ids;
            Offsets offs;
            std::string doc = "今天天气不错，我们去公园散步。<s>Hello, world! 12345\n第二行文本测试。";
            uint64_t local = 0;
            for (int i = 0; i < 2000; ++i) {
                core.encode_text(doc.data(), doc.size(), params, t * 100 + i, ids, offs);
                local += ids.size();
            }
            total.fetch_add(local, std::memory_order_relaxed);
        });
    }
    for (auto& th : pool) th.join();
    printf("TSan MT OK, total tokens=%llu\n", (unsigned long long)total.load());
    return 0;
}
