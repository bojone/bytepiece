"""Targeted regression tests for state management and vocabulary edge cases.
Verifies batch error indices reset across calls, removed added tokens clear caches and
piece slots, empty/mixed vocabularies and list-input rejection behave consistently, and
exact deletion-NLL pruning matches a pure-Python mathematical reference.

Blogs:
- https://kexue.fm/archives/9752
"""

import math
import re
import struct
import unicodedata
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


def test_build_items_and_basic_train():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t_empty = Tokenizer({})
        assert t_empty.vocab_size == 3 and t_empty.encode('') == []
        assert w == [], f'unexpected warnings: {w}'

    t_mixed = Tokenizer({'你好': 10, b'hello': 20})
    assert t_mixed.decode(t_mixed.encode('你好hello')) == '你好hello'
    limit = 2**32 - 1
    assert t_mixed.encode_batch(['你好'], num_threads=limit) == [t_mixed.encode('你好')]
    assert _core.train([], [], workers=limit) == []
    assert _core.unigram_prune({}, [], workers=limit) == []
    try:
        Tokenizer([(b'a', 5), (b'ab', 2)])
        raise AssertionError('expected ValueError for list pieces')
    except ValueError as e:
        assert 'dict' in str(e)

    docs = ['今天天气不错，我们一起去公园散步。', '今天天气真好！'] * 30
    tk = Trainer(max_vocab_size=300).train(docs, workers=4, verbose=False)
    for d in docs[:5]:
        assert tk.decode(tk.encode(d)) == d
    print('PASS 3. Empty/mixed piece dicts, list rejection & basic training roundtrip')


def _ref_prune_nll(pieces, sizes, max_len):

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
    keep = Counter(pieces)
    drop = Counter({k: v for k, v in keep.items() if len(k) > 1 and (len(k) > max_len or v < 2)})
    keep = Counter({k: v for k, v in keep.items() if k not in drop})
    if drop:
        rc = retok(keep, drop)
        for k in keep:
            keep[k] += rc[k]
    max_target = max(256, max(sizes) - 3) if sizes else 256
    switch_size = max(256, max_target * 4)
    while len(keep) > switch_size:
        step = max(switch_size, len(keep) // 2)
        order = sorted(keep, key=lambda w: (len(w) != 1, -keep[w], -len(w), w))
        drop = Counter({w: keep[w] for w in order[step:]})
        keep = Counter({w: keep[w] for w in order[:step]})
        rc = retok(keep, drop)
        for k in keep:
            keep[k] += rc[k]
    keep = compact(keep, Counter())

    def refine(step):
        nonlocal keep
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
        order = sorted(keep, key=lambda w: (-costs[w], -keep[w], -len(w), w))
        drop = Counter({w: keep[w] for w in order[step:]})
        keep = compact(Counter({w: keep[w] for w in order[:step]}), drop)

    finals = []
    for mvs in sizes:
        target = max(256, mvs - 3)
        while len(keep) > target:
            refine(max(target, len(keep) // 2))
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
        got1 = _core.unigram_prune(pieces, sizes, max_piece_length=max_len, workers=1)
        got4 = _core.unigram_prune(pieces, sizes, max_piece_length=max_len, workers=4)
        assert got1 == got4, 'pruning must be thread-count independent'
        assert [dict(o) for o in got4] == _ref_prune_nll(pieces, sizes, max_len)
        assert [len(o) for o in got4] == expected_lens
    print('PASS 4. Exact deletion-NLL pruning matches Python reference (dups, target+1, >255B)')


def _ref_utf8_kind(s: bytes) -> int:
    n = len(s)
    if n == 0:
        return 5
    if n == 1:
        b = s[0]
        if b < 0x80:
            return 0
        if 0x80 <= b < 0xC0:
            return 1
        if 0xC2 <= b <= 0xDF:
            return 2
        if 0xE0 <= b <= 0xEF:
            return 3
        if 0xF0 <= b <= 0xF4:
            return 4
        return 5
    if n <= 3 and 0xE0 <= s[0] <= 0xF4:
        need = 3 if s[0] <= 0xEF else 4
        if n < need and all(0x80 <= b < 0xC0 for b in s[1:]):
            if (s[0] == 0xE0 and s[1] < 0xA0) or (s[0] == 0xED and s[1] >= 0xA0):
                return 5
            if (s[0] == 0xF0 and s[1] < 0x90) or (s[0] == 0xF4 and s[1] >= 0x90):
                return 5
            return 1 + (need - n)
    try:
        s.decode('utf-8')
        return 0
    except UnicodeDecodeError:
        return 5


def _ref_bottom_up_train(docs, vocab_size, ensure_unicode):
    chunks = [unicodedata.normalize('NFC', d).encode() for d in docs if d]
    target = max(256, vocab_size - 3)
    grow_target = max(target, math.ceil(target * 1.5))

    def xlnx(x):
        return x * math.log(x) if x > 0 else 0.0

    def gain(total, cu, cv, cnt, same):
        fe = min(cnt, cu // 2) if same else min(cnt, cu, cv)
        if fe < 1:
            return -math.inf
        if same:
            return xlnx(total) - xlnx(max(1.0, total - fe)) + xlnx(fe) - (xlnx(cu) - xlnx(cu - 2 * fe))
        return (xlnx(total) - xlnx(max(1.0, total - fe)) + xlnx(fe) -
                (xlnx(cu) - xlnx(cu - fe)) - (xlnx(cv) - xlnx(cv - fe)))

    def ok_merge(ku, kv):
        return (ku == 0 and kv == 0) or (2 <= ku <= 4 and kv == 1)

    bc0, p0 = Counter(), Counter()
    for ch in chunks:
        bc0[ch[0]] += 1
        skip = False
        for i in range(1, len(ch)):
            u, v = ch[i - 1], ch[i]
            bc0[v] += 1
            if u == v:
                if skip:
                    skip = False
                    continue
                skip = True
            else:
                skip = False
            p0[(u, v)] += 1

    keep = {bytes([b]): max(1, bc0[b]) for b in range(256)}
    tried = set(keep)
    total0 = float(sum(keep.values()))
    uk0 = [_ref_utf8_kind(bytes([b])) for b in range(256)]
    sc0 = []
    for (u, v), c in p0.items():
        if c < 2 or (ensure_unicode and not ok_merge(uk0[u], uk0[v])):
            continue
        g = gain(total0, keep[bytes([u])], keep[bytes([v])], c, u == v)
        if g > 0:
            sc0.append((g, c, bytes([u]), bytes([v])))
    sc0.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    need0 = 512 - len(keep) if grow_target > 256 else 0
    for _, c, pu, pv in sc0:
        if need0 <= 0:
            break
        m = pu + pv
        if m not in tried:
            tried.add(m)
            keep[m] = max(1, c)
            need0 -= 1

    def strip_bad(pcs):
        if not ensure_unicode:
            return pcs
        clean = {}
        for p, c in pcs.items():
            if len(p) == 1 or _ref_utf8_kind(p) == 0:
                clean[p] = clean.get(p, 0) + c
            else:
                for b in p:
                    clean[bytes([b])] = clean.get(bytes([b]), 0) + c
        return clean

    step_cap = max(len(keep) + 1, int(len(keep) * 1.5))
    while True:
        need_more = len(keep) < grow_target
        tok = Tokenizer(keep)
        tcnt, pcnt = Counter(), Counter()
        uk = {p: _ref_utf8_kind(p) for p in keep} if ensure_unicode else {}
        for ch in chunks:
            pcs = tok.tokenize(ch)
            for p in pcs:
                tcnt[p] += 1
            if need_more:
                skip = False
                for i in range(len(pcs) - 1):
                    u, v = pcs[i], pcs[i + 1]
                    if u == v:
                        if skip:
                            skip = False
                            continue
                        skip = True
                    else:
                        skip = False
                    if len(u) + len(v) > 36:
                        continue
                    if ensure_unicode and not ok_merge(uk[u], uk[v]):
                        continue
                    pcnt[(u, v)] += 1
        for p in list(keep):
            keep[p] = max(1, tcnt[p]) if len(p) == 1 else tcnt[p]
        total = float(sum(keep.values()))
        if not need_more:
            keep = {p: c for p, c in keep.items() if len(p) == 1 or c > 0}
            break
        alive_now = sum(1 for p, c in keep.items() if len(p) == 1 or c > 0)
        want = max(alive_now + 1, step_cap)
        need = max(0, want - alive_now)
        sc = []
        for (u, v), c in pcnt.items():
            if c < 2:
                continue
            g = gain(total, keep[u], keep[v], c, u == v)
            if g > 0:
                sc.append((g, c, u, v))
        sc.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
        added = []
        for _, c, u, v in sc:
            if len(added) >= need:
                break
            m = u + v
            if m not in tried:
                tried.add(m)
                added.append((m, max(1, c)))
        keep = {p: c for p, c in keep.items() if len(p) == 1 or c > 0}
        if not added:
            break
        for m, c in added:
            keep[m] = c
        step_cap = max(len(keep) + 1, int(len(keep) * 1.5))

    keep = strip_bad(keep)
    return _ref_prune_nll(list(keep.items()), [vocab_size], 36)[0]


def test_bottom_up_reference():
    # Counting overlapping pairs in either the byte pass or a later pass changes the
    # surviving runs of 'a'. Non-overlapping counts retain aaaaaa with frequency two.
    runs = ['bbabbaa', 'y' * 11 + 'b', 'bb', 'yyyyb', 'bbab', 'y' * 9 + 'b', 'ababab',
            'a' * 11, 'a' * 7, 'aa']
    expected = _ref_bottom_up_train(runs, 400, True)
    assert expected[b'aaaaaa'] == 2
    actual = Trainer(max_vocab_size=400).train(runs, workers=2, verbose=False)
    assert actual.to_bytes() == Tokenizer(expected).to_bytes()

    base = [
        '今天天气不错，我们一起去公园散步。',
        '今天的天气真好！',
        '这是一家不错的餐厅',
        'def foo(x):\n    return x + 12345\n',
        'The quick brown fox jumps over the lazy dog. ',
        'e\u0301 café 龘 😀\x00',
    ]
    docs = (base + ['今天天气不错，Hello world!\n    return 0;\n' * 120]) * 3
    for eu in (True, False):
        exp = _ref_bottom_up_train(docs, 400, eu)
        got = Trainer(max_vocab_size=400, ensure_unicode=eu).train(docs, workers=4, verbose=False)
        assert got.to_bytes() == Tokenizer(exp).to_bytes(), f'bottom-up ref mismatch (eu={eu})'
        # Multi-tier export preserves input order and is bit-identical to standalone single-tier training.
        ks = [259, 600, 400]
        multi = Trainer(max_vocab_size=ks, ensure_unicode=eu).train(docs, workers=4, verbose=False)
        for tok, k in zip(multi, ks):
            solo = Trainer(max_vocab_size=k, ensure_unicode=eu).train(docs, workers=4, verbose=False)
            assert tok.to_bytes() == solo.to_bytes(), f'multi vs solo mismatch (eu={eu}, K={k})'
    print('PASS 5. Bottom-up training matches Python reference & multi==solo bit-exactness')


def test_unified_pruning():
    docs = (['今天天气不错，我们一起去公园散步。'] * 30 + ['今天的天气真好！'] * 12 + ['这是一家不错的餐厅'] * 7 +
            ['这个主意不错，大家都觉得可行。'] * 4 + ['def foo(x):\n    return x + 12345\n'] * 15 +
            ['The quick brown fox jumps over the lazy dog.\n'] * 10)
    for eu in (False, True):
        a = Trainer(max_vocab_size=400, ensure_unicode=eu).train(docs, workers=1, verbose=False)
        b = Trainer(max_vocab_size=400, ensure_unicode=eu).train(docs, workers=8, verbose=False)
        assert a.to_bytes() == b.to_bytes()

    pool = Counter()
    for d in docs:
        b = d.encode()
        for n in range(1, min(9, len(b) + 1)):
            for i in range(len(b) - n + 1):
                pool[b[i:i + n]] += 1 + (i % 7 == 0)
    pieces = list(pool.items())
    assert len(pieces) > 256 + 267 * 4
    for target in (270, 400):
        got1 = _core.unigram_prune(pieces, [target], workers=1)
        got4 = _core.unigram_prune(pieces, [target], workers=4)
        assert got1 == got4
        assert [dict(o) for o in got4] == _ref_prune_nll(pieces, [target], 36)
    text = ''.join(chr(c) for c in range(1, 1024))
    tiny = Trainer(max_vocab_size=100).train([text] * 5, workers=2, verbose=False)
    byte_pieces = {p for i in range(3, tiny.vocab_size) if len(p := tiny.id_to_piece(i)) == 1}
    assert tiny.vocab_size == 259 and byte_pieces == {bytes([b]) for b in range(256)}
    assert tiny.decode(tiny.encode(text)) == unicodedata.normalize('NFC', text)
    assert len(_core.unigram_prune(pieces, [10])[0]) == 256
    print('PASS 6. Unified pruning matches Python reference, 256-byte floor & thread determinism')


def test_batch_input_lifetime():
    tok = Tokenizer()

    def source(kind):
        for i in range(24):
            text = f'item {i}: ' + 'fresh temporary input ' * 80
            if kind == 'unicode':
                text += '中文 e\u0301'
            yield text.encode() + b'\xff' if kind == 'bytes' else text

    def encode(method, texts, alpha, workers):
        tok.set_seed(123)
        out = method(texts, alpha=alpha, num_threads=workers)
        return tuple(a.tolist() for a in out) if isinstance(out, tuple) else out

    for kind in ('ascii', 'unicode', 'bytes'):
        for method in (tok.encode_batch, tok.tokenize_batch, tok.encode_batch_flat):
            for alpha in (-1, 0.2):
                expected = encode(method, list(source(kind)), alpha, 1)
                for workers in (1, 4):
                    assert encode(method, source(kind), alpha, workers) == expected
    print('PASS 7. Temporary batch inputs survive decoding (generators, Flat, sampling, threads)')


def test_symmetry_spill_and_utf8_safety():
    docs = ['今天天气不错，我们去散步。', 'Hello 123 １２３ 😀', 'ab' * 6000 + '\n\n' * 50] * 6
    raw_doc = b'raw invalid \x80\x81 bytes \xff'
    for iso in (0, 1, 2, 'inf'):
        kw = dict(max_vocab_size=[350, 280], ensure_unicode=True, isolate_digits=iso)
        t1 = Trainer(**kw).train(docs, workers=1, verbose=False)
        t2 = Trainer(**kw).train(docs, workers=8, verbose=False)
        assert [t.to_bytes() for t in t1] == [t.to_bytes() for t in t2]
        # Cross the 1 MiB spill threshold after at least one batch has entered RAM.
        corpus = ['x'] * 1000 + docs * 16
        assert sum(len(d.encode()) for d in corpus) > 1 << 20

        def train(cache_mb):
            lim = (1 << 64) - 1 if iso == 'inf' else iso
            return _core.train(corpus, [350, 280], isolate_digits=lim, ensure_unicode=True,
                               workers=4, cache_mb=cache_mb)

        assert train(64) == train(1) == train(0)
        for i in range(3, t1[0].vocab_size):
            p = t1[0].id_to_piece(i)
            if isinstance(p, bytes) and len(p) > 1:
                assert not 0x80 <= p[0] < 0xC0
                p.decode('utf-8')
        t_raw = Trainer(**kw).train(docs + [raw_doc], workers=4, verbose=False)[0]
        assert b''.join(t_raw.ids_to_pieces(t_raw.encode(raw_doc))) == raw_doc
        for i in range(3, t_raw.vocab_size):
            p = t_raw.id_to_piece(i)
            if isinstance(p, bytes) and len(p) > 1:
                assert not 0x80 <= p[0] < 0xC0
                p.decode('utf-8')
    print('PASS 8. Storage-tier parity (RAM/spill/stream), determinism & UTF-8 safety')


if __name__ == '__main__':
    test_stale_batch_errors()
    test_added_tokens_removal()
    test_build_items_and_basic_train()
    test_exact_deletion_nll_pruning()
    test_bottom_up_reference()
    test_unified_pruning()
    test_batch_input_lifetime()
    test_symmetry_spill_and_utf8_safety()
    print('ALL AUDIT ROUND-2 TESTS PASSED!')
