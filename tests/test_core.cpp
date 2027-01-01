#include "../bytepiece/_core.cpp"
#include <cassert>
#include <cstdio>
#include <stdexcept>

using namespace bp;

using ProbeV1 = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, double*);
using SplitsV1 = const char* (*)(const uint32_t*, const uint32_t*, size_t, uint32_t, int, uint32_t, int,
                                 const uint32_t*, const uint32_t*, const uint32_t*, size_t, double*);
static_assert(std::is_same_v<AnyGramConfig::ProbeFn, ProbeV1>);
static_assert(std::is_same_v<AnyGramConfig::SplitFn, SplitsV1>);

static void check_thread_errors() {
    for (int failed : {0, 2}) {
        std::atomic<int> finished{0};
        try {
            run_threads(4, [&](int tid) {
                if (tid == failed) throw std::runtime_error("thread failed");
                ++finished;
            });
            assert(false);
        } catch (const std::runtime_error& e) {
            assert(std::string_view(e.what()) == "thread failed" && finished == 3);
        }
    }
}

// Compare histogram reduction with explicit document exclusion, including both
// sides of the 20-bit count boundary, singletons, repeated counts and an unseen ID.
static void check_unigram_loo() {
    using Row = std::array<uint64_t, 6>;
    constexpr uint64_t limit = 1u << 20;
    const Row docs[] = {{1, 3, 0, 0, 5, 0}, {0, 3, 2, 0, 0, 0}, {1, 0, 0, limit - 1, 0, 0},
                        {1, 1, 2, limit, 0, 0}, {0, 1, 1, 0, 0, 0}, {}};
    std::vector<uint64_t> counts(6);
    for (const auto& doc : docs)
        for (size_t w = 0; w < doc.size(); ++w) counts[w] += doc[w];
    const auto total = std::accumulate(counts.begin(), counts.end(), uint64_t(0));
    std::vector<double> reference(counts.size());
    double loss = 0;
    for (const auto& doc : docs) {
        const auto len = std::accumulate(doc.begin(), doc.end(), uint64_t(0));
        for (size_t w = 0; w < doc.size(); ++w) {
            if (!doc[w]) continue;
            const double numerator = double(counts[w] - doc[w]) + kLooEps;
            const double denominator = double(total - len) + counts.size() * kLooEps;
            reference[w] += doc[w] * std::log(numerator);
            loss -= doc[w] * std::log(numerator / denominator);
        }
    }

    std::vector<double> serial;
    for (int workers : {1, 4}) {
        UnigramLoo loo(workers, counts.size());
        int tid = 0;
        for (const auto& doc : docs) {
            const auto len = std::accumulate(doc.begin(), doc.end(), uint64_t(0));
            if (len) ++loo.local[tid].lengths[len];
            for (size_t w = 0; w < doc.size(); ++w)
                if (doc[w]) loo.record(tid, uint32_t(w), doc[w]);
            tid = (tid + 1) % workers;
        }
        std::vector<double> phi;
        loo.finish(counts, phi);
        // Each term with c >= 2 is rounded to the nearest 1e-6 nat before reduction.
        for (size_t w = 0; w < counts.size(); ++w) assert(std::abs(phi[w] - reference[w]) < 1.1e-6);
        assert(std::abs(loo.loss(counts, phi) - loss) < 4e-6);
        if (workers == 1) serial = phi;
        else assert(serial == phi);
    }
}

static void check_paths() {
    // All edges score -1 per byte: equal scores prefer the longest final edge.
    DoubleArrayTrie trie;
    trie.build({{"a", {-1, 0, 1}}, {"b", {-1, 1, 1}}, {"ab", {-2, 2, 2}}, {"ba", {-2, 3, 2}}});
    const std::string text = "aba";
    const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
    Segmentation seg;
    Ids ids;
    Offsets offsets;
    SplitMix64 rng;
    assert(unigram_decode(trie, bytes, 3, seg, ids, &offsets, 7, -1, rng, true) == 3);
    assert((ids == Ids{0, 3}));
    assert((offsets == Offsets{{7, 8}, {8, 10}}));
    TrainingDecoder decoder;
    assert((decoder.split(trie, text) == Ids{3, 0}));
    WordIds split;
    alt_viterbi_split(trie, "ab", split);
    assert((split == WordIds{0, 1}));
    assert(decoder.split(trie, "ac").empty());
}

static void check_prune_budget() {
    const PruneTarget joint{300, 1000.0};
    const auto first = joint.share(305, 991, 2);
    assert(first.need == 3 && first.extra == 4.5);
    const auto last = joint.share(302, 998, 1);
    assert(last.need == 2 && last.extra == 2);
    const auto exhausted = joint.share(299, 1001, 1);
    assert(!exhausted.need && !exhausted.extra);
    const auto size_only = PruneTarget{300}.share(305, 999, 1);
    assert(size_only.need == 5 && std::isinf(size_only.extra));
    const auto compression_only = PruneTarget{SIZE_MAX, 1000}.share(305, 990, 2);
    assert(!compression_only.need && compression_only.extra == 5);
}

// Independently minimize the fixed-price objective over all subsets of a tiny vocabulary.
static void check_prune_ranking() {
    const PieceCounts vocab{{"a", 10}, {"ab", 5}, {"bc", 8}, {"abc", 4}, {"ba", 1}, {"ca", 6}};
    const DeletionCosts costs{{}, {-2, 5}, {-6, 8}, {-2, 8}, {0.5, 1}, {0.5, 6}};
    for (size_t need = 0; need < vocab.size(); ++need) {
        PruneRanking ranking(vocab, costs, need);
        for (double price : {0., 0.125, 0.25, 0.5, 1., 4.}) {
            double best = std::numeric_limits<double>::infinity();
            for (unsigned mask = 0; mask < (1u << (vocab.size() - 1)); ++mask) {
                size_t num = 0;
                double loss = 0;
                for (size_t w = 1; w < vocab.size(); ++w) {
                    if (!(mask & (1u << (w - 1)))) continue;
                    ++num;
                    loss += costs[w].loss + price * costs[w].extra_tokens;
                }
                if (num >= need) best = std::min(best, loss);
            }
            const auto selected = ranking.select(price);
            assert(selected.size() >= need);
            double loss = 0;
            for (auto w : selected) loss += costs[w].loss + price * costs[w].extra_tokens;
            assert(loss == best);
        }
    }
    assert(PruneRanking(vocab, costs, 1).select(INFINITY) == WordIds{4});
}

static void check_unigram_loss() {
    // Deleting aba sends two copies of a and one b to the surviving vocabulary.
    const PieceCounts vocab{{"a", 12}, {"b", 7}, {"aba", 4}, {"c", 9}};
    auto nll = [](const std::vector<double>& counts) {
        const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
        double loss = 0;
        for (double c : counts) loss -= c * std::log(c / total);
        return loss;
    };
    UnigramLoss mle(vocab, 32, 0);
    auto split = mle.evaluate(2, {0, 1, 0}, 0);
    assert(split.extra_tokens == 8);
    assert(std::abs(split.loss - (nll({20, 11, 9}) - nll({12, 7, 4, 9}))) < 1e-12);

    // The frozen correction follows the piece, even when an earlier ID is removed.
    const std::vector<double> phi{0, 0, 4 * std::log(2 + kLooEps), 0};
    UnigramPruner pruner(vocab, 1, nullptr, &phi);
    pruner.compact([](size_t i) { return i != 1; });
    assert(pruner.keep[1].first == "aba");
    const double expected = phi[2] - 4 * std::log(4.0);
    assert(std::abs(pruner.correction[1] - expected) < 1e-12);
    UnigramLoss smoothed(vocab, 32, kLooEps);
    const auto cost = smoothed.evaluate(2, {0, 1, 0}, expected);
    assert(std::abs(cost.loss - smoothed.evaluate(2, {0, 1, 0}, 0).loss - expected) < 1e-12);
}

static void check_nested_split() {
    const PieceCounts vocab{{"a", 1}, {"b", 1}, {"c", 1}, {"ab", 3}, {"abc", 5}};
    DoubleArrayTrie trie;
    build_vocab_trie(vocab, trie);
    std::vector<int32_t> nodes;
    for (const auto& [word, count] : vocab) {
        int32_t node = 0;
        for (uint8_t b : word) node = trie.step(node, b);
        nodes.push_back(node);
    }
    // Alone, abc splits as ab|c. Removing ab as well forces a|b|c at every abc.
    const auto increase = [&](WordIds words) { return eval_nested_inc(trie, nodes, vocab, words, 1); };
    assert(increase({4}) == 5);
    assert(increase({3, 4}) == 3 + 2 * 5);
    assert(increase({4}) == 5);
    const DeletionCosts costs{{}, {}, {}, {-1, 3}, {-5, 5}};
    assert(solve_prune(trie, nodes, vocab, costs, 0, 8, 1) == WordIds{4});
    assert(solve_prune(trie, nodes, vocab, costs, 0, 0, 1).empty());
    assert(solve_prune(trie, nodes, vocab, costs, 1, 0, 1) == WordIds{3});
}

static void check_split_batch() {
    PieceCounts vocab{{"a", 1}, {"ab", 1}, {"b", 1}, {"c", 1}, {"abc", 1}, {"cc", 1}, {"bca", 1}};
    DoubleArrayTrie trie;
    build_vocab_trie(vocab, trie);
    apply_counts(vocab, {0, 3, 1, 1, 5, 0, 2});
    std::vector<int32_t> nodes;
    for (const auto& piece : vocab) nodes.push_back(piece_node(trie, piece.first));
    refresh_scores(trie, vocab, nodes);
    assert(vocab[0].second == 1 && trie.fwd_score[nodes[5]] == NEG_INF);
    for (int workers : {1, 4}) {
        const SplitBatch batch(trie, vocab, workers);
        assert((batch.words == WordIds{1, 4, 6}));
        assert((batch.offsets == WordIds{0, 2, 4, 7}));
        assert((batch.pieces == WordIds{0, 2, 1, 3, 2, 3, 0}));
    }
}

static void check_utf8_snapshot() {
    PieceCounts vocab;
    for (size_t b = 0; b < kNumBytes; ++b) vocab.emplace_back(std::string(1, char(b)), 1);
    vocab.emplace_back("\xe4\xb8", 3);
    vocab.emplace_back("\xe4\xb8\xad", 5);
    vocab.emplace_back("\xf0\x9f\x98", 2);
    strip_incomplete_utf8(vocab);
    assert(vocab.size() == kNumBytes + 1 && vocab.back().second == 5);
    assert(vocab[0xe4].second == 4 && vocab[0xb8].second == 4 && vocab[0xad].second == 1);
    assert(vocab[0xf0].second == 3 && vocab[0x9f].second == 3 && vocab[0x98].second == 3);
}

static void check_training_tiers() {
    TrainingPlan plan({803, 259, 0, 403, 403}, {0, 0, 2.0, 0, 1.2}, true, false);
    const TrainingTier byte_limit(0, 0, 1.0);
    assert(byte_limit.probing && std::isinf(byte_limit.limits(1000).tokens));
    const auto automatic_limit = plan.pending[2].limits(1000);
    assert(automatic_limit.pieces == SIZE_MAX && automatic_limit.tokens == 500);
    const auto joint_limit = plan.pending[4].limits(1200);
    assert(joint_limit.pieces == 400 && joint_limit.tokens == 1000);
    auto due = plan.take_due(kNumBytes, false);
    assert(due.size() == 1 && due[0].index == 1);
    assert(plan.take_due(599, false).empty());
    due = plan.take_due(600, false);
    assert(due.size() == 2 && due[0].index == 3 && due[1].index == 4);
    assert(plan.pending.size() == 2 && plan.pending[1].probing);
    auto& automatic = plan.pending[1];
    automatic.observe(600, 10.0);
    automatic.observe(900, 10.0);
    assert(automatic.probing);
    automatic.observe(1350, 10.1);
    assert(!automatic.probing && automatic.threshold == 3038);
    assert(plan.goal() == 3038);
    due = plan.take_due(1350, false);
    assert(due.size() == 1 && due[0].index == 0);
    due = plan.take_due(1600, true);
    assert(due.size() == 1 && due[0].index == 2 && plan.pending.empty());
}

int main() {
    check_thread_errors();
    std::puts("Thread errors: caller and worker exceptions passed");
    check_paths();
    std::puts("Segmentation: ties, path direction, offsets and excluded edges passed");
    check_utf8_snapshot();
    check_training_tiers();
    std::puts("Training tiers: input order, shared milestones and compression probe passed");
    check_split_batch();
    std::puts("High-order splits: source IDs, offsets and replacement IDs passed");
    check_unigram_loss();
    check_prune_budget();
    check_prune_ranking();
    check_nested_split();
    std::puts("Pruning: split loss, frozen corrections, price selection and nested splits passed");
    check_unigram_loo();
    std::puts("Unigram LOO: per-piece terms and document denominators passed");
}
