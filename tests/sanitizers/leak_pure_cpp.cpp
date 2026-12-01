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

        ShardedNGramModel ng(6);
        FlatU64Map local(LOCAL_NGRAM_CAP);
        uint64_t lb = 0;
        count_ngrams_chunk<6>(ng, 6, (const uint8_t*)s.data(), s.size(), local, lb);
        ng.flush_local(local, lb);
        ng.prune(1, 4);

        ShardedPieceCounter counter;
        FlatStrMap slocal(LOCAL_PIECE_CAP);
        std::vector<uint8_t> routes;
        bnlm_count_chunk(ng, true, (const uint8_t*)s.data(), s.size(), slocal, counter, routes);
        counter.flush_local(slocal);

        PieceCounts ref = cpp_prune_pieces(counter.extract(), {262}, 36, 1, 4)[0];
        ng.calibrate_boundaries(ref, 4);
        ng.has_boundaries = true;
        ShardedPieceCounter recounted;
        bnlm_count_chunk(ng, true, (const uint8_t*)s.data(), s.size(), slocal, recounted, routes);
        recounted.flush_local(slocal);
        cpp_prune_pieces(recounted.extract(), {262}, 36, 1, 4);
    }
    printf("Pure C++ loop done.\n");
    return 0;
}
