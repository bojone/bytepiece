// Pure C++ LeakSanitizer stress harness for the BytePiece engine.
// Repeatedly builds and destroys Double-Array Tries, runs Viterbi decoding with offsets,
// and executes sharded N-gram counting, BNLM piece counting, and pruning to check for leaks.
//
// Blogs:
// - https://kexue.fm/archives/9752

#include "../../bytepiece/_core.cpp"
#include <cstdio>
using namespace bp;

int main() {
    for (int iter = 0; iter < 30; ++iter) {
        TrieEntries entries;
        for (int i = 0; i < 256; ++i) entries.emplace_back(std::string(1, char(i)), TrieVal{-5.0, i + 3, 1});
        entries.emplace_back("今天天气", TrieVal{-2.0, 300, 6});
        entries.emplace_back("hello", TrieVal{-3.0, 301, 5});
        DoubleArrayTrie trie;
        trie.build(entries);
        Segmentation seg; Ids ids; Offsets offs;
        std::string s;
        for (int i = 0; i < 800; ++i) s += "hello 今天天气\n    ";
        unigram_decode<false, true, false, true>(trie, (const uint8_t*)s.data(), int32_t(s.size()), seg, ids, &offs);

        for (int dir = 0; dir < 4; ++dir) {
            ShardedNGramModel ng(6, dir);
            FlatU64Map local(LOCAL_NGRAM_CAP);
            uint64_t lb = 0;
            count_ngrams_chunk<6>(ng, 6, (const uint8_t*)s.data(), s.size(), local, lb);
            ng.flush_local(local, lb);
            ng.prune(1, 4);

            auto raw_pass = [&](bool backward) {
                ShardedPieceCounter counter;
                FlatStrMap slocal(LOCAL_PIECE_CAP);
                std::vector<uint8_t> routes;
                if (backward) bnlm_count_chunk<true>(ng, true, (const uint8_t*)s.data(), s.size(), slocal, counter, routes);
                else bnlm_count_chunk<false>(ng, true, (const uint8_t*)s.data(), s.size(), slocal, counter, routes);
                counter.flush_local(slocal);
                return counter.extract();
            };
            auto pass = [&]() {
                if (dir < 2) return raw_pass(dir == 1);
                PieceCounts cf, cb;
                cpp_prune(raw_pass(false), {262}, 36, 4, &cf);
                cpp_prune(raw_pass(true), {262}, 36, 4, &cb);
                return fuse_coarse_pools(std::move(cf), std::move(cb), dir == 3);
            };
            PieceCounts ref = cpp_prune(pass(), {262}, 36, 4, nullptr, dir >= 2)[0];
            if (dir != 1) ng.calibrate_boundaries<false>(ref, 4);
            if (dir != 0) ng.calibrate_boundaries<true>(ref, 4);
            ng.has_boundaries = true;
            cpp_prune(pass(), {262}, 36, 4, nullptr, dir >= 2);
        }
    }
    printf("Pure C++ loop done.\n");
    return 0;
}
