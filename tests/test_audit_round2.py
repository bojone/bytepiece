"""Targeted regression tests for state management and vocabulary edge cases.
Verifies batch error indices reset across calls, removed added tokens clear caches and
piece slots, empty/mixed/duplicate vocabularies behave consistently, and exact deletion-NLL
pruning matches a pure-Python mathematical reference.

Blogs:
- https://kexue.fm/archives/9752
"""

import math
import warnings
from collections import Counter
from bytepiece import Tokenizer, Trainer, _core


def test_stale_batch_errors():
    tok = Tokenizer()
    tok.add_special_tokens(['<b>'])
    batch1 = ['<b>'] + ['hello world'] * 199
    for _ in range(3):
        try:
            tok.encode_batch(batch1, disallowed_special='all', num_threads=4)
            raise AssertionError('expected error')
        except ValueError as e:
            assert 'batch index 0' in str(e), e

    batch2 = ['hello world'] * 200
    batch2[150] = '<b>'
    for _ in range(3):
        try:
            tok.encode_batch(batch2, disallowed_special='all', num_threads=4)
            raise AssertionError('expected error')
        except ValueError as e:
            assert 'batch index 150' in str(e), f'stale error index: {e}'

    # kUnsegmentable stale status: missing single bytes vocab
    tok2 = Tokenizer({b'a': 10})
    try:
        tok2.encode_batch(['a'] * 50 + ['b'], num_threads=4)
        raise AssertionError('expected unsegmentable')
    except ValueError as e:
        assert 'batch index 50' in str(e), e
    try:
        tok2.encode_batch(['b'] + ['a'] * 50, num_threads=4)
        raise AssertionError('expected unsegmentable')
    except ValueError as e:
        assert 'batch index 0' in str(e), e
    print('PASS 1. Stale batch error status reset across calls (disallowed & unsegmentable)')


def test_added_tokens_removal():
    tok = Tokenizer()
    tok.add_special_tokens({'<a>': 300, '<b>': 301})
    assert 300 in tok.encode('<a>')
    assert tok.id_to_piece(300) == '<a>'

    tok._set_added_tokens([('<b>', 301, False, False, True, True)])
    assert 300 not in tok.encode('<a>')
    assert tok.decode([300]) == ''
    assert tok.id_to_piece(300) == b''
    try:
        tok.id_to_piece(tok.vocab_size + 10)
        raise AssertionError('out-of-range id should raise KeyError')
    except KeyError:
        pass
    assert tok.id_to_piece(301) == '<b>'

    tok._set_added_tokens([])
    assert tok.get_added_tokens() == []
    assert [tok.id_to_piece(i) for i in range(3)] == ['<pad>', '<bos>', '<eos>']
    assert tok.decode([301]) == ''
    assert tok.encode('<b>') == tok.encode('<b>', split_special_tokens=True)
    print('PASS 2. Removed added tokens clear piece slots & caches; built-in 0/1/2 preserved')


def test_build_items_and_order1():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t_empty = Tokenizer({})
        assert t_empty.vocab_size == 3 and t_empty.encode('') == []
        assert w == [], f'unexpected warnings: {w}'

    t_mixed = Tokenizer({'你好': 10, b'hello': 20})
    assert t_mixed.decode(t_mixed.encode('你好hello')) == '你好hello'
    t_dup = Tokenizer([(b'a', 5), (b'a', 3), (b'ab', 2)])
    assert t_dup.piece_score(b'a') > t_dup.piece_score(b'ab')

    docs = ['今天天气不错，我们一起去公园散步。', '今天天气真好！'] * 30
    tr = Trainer(order=1, max_vocab_size=300, min_count=2).train(docs, workers=4, verbose=False)
    tk = tr.to_tokenizer()
    for d in docs[:5]:
        assert tk.decode(tk.encode(d)) == d
    print('PASS 3. Empty/mixed/dup piece inputs & BNLM order=1 training roundtrip')


def _ref_prune_nll(pieces, sizes, max_len, rounds=4):

    def viterbi(vocab, s, ban_self=False):
        log_total = math.log(sum(vocab.values()))
        lp = {k: (math.log(v) - log_total) if v > 0 else -math.inf for k, v in vocab.items()}
        n = len(s)
        dp, path = [-math.inf] * (n + 1), [[] for _ in range(n + 1)]
        dp[0] = 0.0
        for i in range(n):
            for j in range(i + 1, n + 1):
                if ban_self and i == 0 and j == n:
                    continue
                sub = s[i:j]
                if sub in lp and dp[i] + lp[sub] > dp[j]:
                    dp[j], path[j] = dp[i] + lp[sub], path[i] + [sub]
        return path[n]

    def retok(vocab, items):
        out = Counter()
        for s, c in items.items():
            for u in viterbi(vocab, s):
                out[u] += c
        return out

    def compact(vocab, dropped):
        if vocab and dropped:
            rc = retok(vocab, dropped)
            for k in vocab:
                vocab[k] += rc[k]
        while vocab:
            prev = len(vocab)
            rc = retok(vocab, vocab)
            vocab = Counter({k: rc[k] for k in vocab if rc[k] > 0})
            if len(vocab) == prev:
                return vocab

    pieces = Counter(dict(pieces))
    for b in range(256):
        pieces.setdefault(bytes([b]), 1)
    keep = Counter({k: v for k, v in pieces.items() if len(k) == 1 or len(k) <= max_len})
    drop = Counter({k: v for k, v in pieces.items() if k not in keep})
    keep = compact(keep, drop)
    finals = []
    for mvs in sizes:
        target = max(0, mvs - 3)
        for r in range(1, rounds + 1):
            if len(keep) <= target:
                break
            total, costs = sum(keep.values()), {}
            for w, cw in keep.items():
                if len(w) == 1:
                    costs[w] = math.inf
                    continue
                alt = viterbi(keep, w, ban_self=True)
                k, pw = len(alt), cw / total
                g = cw * math.log(pw) + (total + (k - 1) * cw) * math.log1p((k - 1) * pw)
                for u, m in Counter(alt).items():
                    cu, pu = keep[u], keep[u] / total
                    g -= (cu + m * cw) * math.log(pu + m * pw) - cu * math.log(pu)
                costs[w] = g
            ratio = (target / len(keep))**(1.0 / (rounds - r + 1))
            step = target if r == rounds else math.floor(len(keep) * ratio + 0.5)
            step = min(len(keep) - 1, max(target, step))
            order = sorted(keep, key=lambda w: (-costs[w], -keep[w], -len(w), w))
            drop = Counter({w: keep[w] for w in order[step:]})
            keep = compact(Counter({w: keep[w] for w in order[:step]}), drop)
        finals.append(dict(keep))
    return finals


def test_exact_deletion_nll_pruning():
    cases = [
        ([(b'a', 5000), (b'b', 300), (b'ab', 900), (b'ba', 200), (b'aba', 180), (b'bab', 150),
          (b'abab', 140), (b'aaaa', 400), (b'aa', 900)], [263, 261], 36, [259, 256]),
        ([(b'x', 100), (b'y', 90), (b'z', 80), (b'xy', 70), (b'yz', 60), (b'xyz', 55), (b'zz', 50),
          (b'xzz', 45), (b'zzy', 40)], [260], 36, [257]),
        ([(b'a' * 300, 50), (b'a' * 150, 80), (b'a', 500), (b'b', 300), (b'ab', 200),
          (b'ab' * 130, 40)], [262], 1000, [259]),
    ]
    for pieces, sizes, max_len, expected_lens in cases:
        got1 = _core.prune_pieces(pieces, sizes, max_piece_length=max_len, min_count=1, workers=1)
        got4 = _core.prune_pieces(pieces, sizes, max_piece_length=max_len, min_count=1, workers=4)
        assert got1 == got4, 'pruning must be thread-count independent'
        assert [dict(o) for o in got4] == _ref_prune_nll(pieces, sizes, max_len)
        assert [len(o) for o in got4] == expected_lens
    print('PASS 4. Exact deletion-NLL pruning matches Python reference (dups, target+1, >255B)')


if __name__ == '__main__':
    test_stale_batch_errors()
    test_added_tokens_removal()
    test_build_items_and_order1()
    test_exact_deletion_nll_pruning()
    print('ALL AUDIT ROUND-2 TESTS PASSED!')
