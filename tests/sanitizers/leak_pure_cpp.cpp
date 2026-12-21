// Pure C++ LeakSanitizer stress harness for the BytePiece engine.
// Repeatedly builds and destroys Double-Array Tries, runs Viterbi decoding with offsets,
// exercises packed sharded pair counting, and runs entropy-loss pruning to check for leaks.
//
// Blogs:
// - https://kexue.fm/archives/9752

#include "../../bytepiece/_core.cpp"
#include <cstdio>
using namespace bp;

int main() {
    for (int iter = 0; iter < 30; ++iter) {
        TrieEntries entries;
        for (int i = 0; i < 256; ++i) entries.emplace_back(std::string(1, char(i)), TrieVal{-5.0, i, 1});
        entries.emplace_back("今天天气", TrieVal{-2.0, 256, 12});
        entries.emplace_back("hello", TrieVal{-3.0, 257, 5});
        DoubleArrayTrie trie;
        trie.build(entries);
        Segmentation seg; Ids ids; Offsets offs;
        std::string s;
        for (int i = 0; i < 800; ++i) s += "hello 今天天气\n    ";
        SplitMix64 rng;
        unigram_decode(trie, reinterpret_cast<const uint8_t*>(s.data()), int32_t(s.size()),
                       seg, ids, &offs, 0, -1.0, rng, true);

        ShardedPackedPairs pairs;
        PackedPairMap local;
        local.init(1024);
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t k = (uint64_t(ids[i]) << 20) | uint64_t(ids[i + 1]);
            local.add(k, 1, true);
        }
        ShardedPackedPairs::FlushScratch scratch;
        pairs.flush_local(local, scratch, 0);

        PieceCounts pool;
        for (int i = 0; i < 256; ++i) pool.emplace_back(std::string(1, char(i)), 10);
        pool.emplace_back("hello", 800);
        pool.emplace_back("今天天气", 800);
        pool.emplace_back("今天", 400);
        pool.emplace_back("天气", 400);
        prune_counts(std::move(pool), {261}, 36, 4);
    }
    printf("Pure C++ loop done.\n");
    return 0;
}
