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


def test_build_items_and_order1():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t_empty = Tokenizer({})
        assert t_empty.vocab_size == 3 and t_empty.encode('') == []
        assert w == [], f'unexpected warnings: {w}'

    t_mixed = Tokenizer({'你好': 10, b'hello': 20})
    assert t_mixed.decode(t_mixed.encode('你好hello')) == '你好hello'
    try:
        Tokenizer([(b'a', 5), (b'ab', 2)])
        raise AssertionError('expected ValueError for list pieces')
    except ValueError as e:
        assert 'dict' in str(e)

    docs = ['今天天气不错，我们一起去公园散步。', '今天天气真好！'] * 30
    tk = Trainer(order=1, max_vocab_size=300, min_count=2).train(docs, workers=4, verbose=False)
    for d in docs[:5]:
        assert tk.decode(tk.encode(d)) == d
    print('PASS 3. Empty/mixed piece dicts, list rejection & BNLM order=1 training roundtrip')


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
        got1 = _core.prune(pieces, sizes, max_piece_length=max_len, workers=1)
        got4 = _core.prune(pieces, sizes, max_piece_length=max_len, workers=4)
        assert got1 == got4, 'pruning must be thread-count independent'
        assert [dict(o) for o in got4] == _ref_prune_nll(pieces, sizes, max_len)
        assert [len(o) for o in got4] == expected_lens
    print('PASS 4. Exact deletion-NLL pruning matches Python reference (dups, target+1, >255B)')


def _ref_calibrated_train(docs, order, vocab_size, min_count, ensure_unicode):
    chunks = [unicodedata.normalize('NFC', d).encode() for d in docs if d]

    def pack_key(w, length):
        return (length << 56) | (w & ((1 << (length * 8)) - 1))

    def argmax_state(prev):
        best = 0
        for j in range(1, len(prev)):
            if prev[j] > prev[best]:
                best = j
        return best

    counts, uni_total = Counter(), 0
    for p in chunks:
        uni_total += len(p)
        for i in range(len(p)):
            for length in range(1, min(order, i + 1) + 1):
                counts[p[i - length + 1:i + 1]] += 1
    for b in range(256):
        if bytes([b]) not in counts:
            counts[bytes([b])] = 1
            uni_total += 1
    log_total = math.log(uni_total)
    logp = {k: math.log(v) - log_total for k, v in counts.items() if len(k) == 1}
    for length in range(2, order + 1):
        for k, v in counts.items():
            if len(k) == length and v >= min_count:
                logp[k] = math.log(v) - math.log(counts[k[:-1]])

    def bnlm_segment(p, bos, lookup_eow):
        n = len(p)
        prev = [bos(p[0])] + [-math.inf] * (order - 1)
        back = [[0] * order for _ in range(n)]
        w = p[0]
        for i in range(1, n):
            b = p[i]
            w = ((w << 8) | b) & 0xFFFFFFFFFFFFFFFF
            nodes = [-math.inf] * order
            if not (ensure_unicode and 128 <= b < 192):
                nodes[0] = bos(b)
            for j in range(1, min(order - 1, i) + 1):
                nodes[j] = logp.get(p[i - j:i + 1], -1000.0)
            best_from, best_cut, cont = argmax_state(prev), -math.inf, [-math.inf] * order
            if lookup_eow is None:
                best_cut = prev[best_from]
                cont = prev
            else:
                best_from = 0
                ctx = w >> 8
                for j in range(order):
                    if prev[j] == -math.inf:
                        continue
                    le, lc = lookup_eow(ctx, j + 1)
                    cont[j] = prev[j] + lc
                    if prev[j] + le > best_cut:
                        best_cut, best_from = prev[j] + le, j
            curr = [best_cut + nodes[0]]
            back[i][0] = 0 if curr[0] == -math.inf else best_from
            for j in range(1, order):
                from_j, sc = j - 1, cont[j - 1]
                if j == order - 1 and cont[j] > sc:
                    from_j, sc = j, cont[j]
                curr.append(sc + nodes[j])
                back[i][j] = 0 if curr[j] == -math.inf else from_j
            prev = curr
        state, end, out = argmax_state(prev), n, Counter()
        for i in range(n - 1, 0, -1):
            if state == 0:
                out[p[i:end]] += 1
                end = i
            state = back[i][state]
        out[p[:end]] += 1
        return out

    def uni_bos(b):
        return logp.get(bytes([b]), -1000.0)

    pass2 = Counter()
    for p in chunks:
        pass2.update(bnlm_segment(p, uni_bos, None))
    prune_kw = dict(max_piece_length=36, workers=1)
    classic = dict(_core.prune(pass2, [vocab_size], **prune_kw)[0])
    ref_vocab = dict(_core.prune(pass2, [max(vocab_size, 259)], **prune_kw)[0])

    n_tok = sum(f for s, f in ref_vocab.items() if s and f > 0)
    n_byte = sum(len(s) * f for s, f in ref_vocab.items() if s and f > 0)
    prior_q = min(max(n_tok / max(1, n_byte), 1e-4), 0.9999)
    prior_le, prior_lc = math.log(prior_q), math.log1p(-prior_q)
    bos_denom = n_tok + 256.0
    bos_arr = [
        math.log((sum(f for s, f in ref_vocab.items() if len(s) > 0 and s[0] == b and f > 0) +
                  256.0 * math.exp(uni_bos(b))) / bos_denom) for b in range(256)
    ]
    tot, end = Counter(), Counter()
    for s, f in ref_vocab.items():
        if not s or f <= 0:
            continue
        w = 0
        for i, b in enumerate(s):
            w = ((w << 8) | b) & 0xFFFFFFFFFFFFFFFF
            key = pack_key(w, min(order, i + 1))
            tot[key] += f
            if i + 1 == len(s):
                end[key] += f

    def f32(x):
        return struct.unpack('<f', struct.pack('<f', x))[0]

    eow_len = [{} for _ in range(order + 1)]

    def lookup_eow(ctx, length):
        for l in range(length, 0, -1):
            key = pack_key(ctx, l)
            if key in eow_len[l]:
                return eow_len[l][key]
        return prior_le, prior_lc

    for length in range(1, order + 1):
        mask = (1 << (length * 8)) - 1
        for key, c_tot in tot.items():
            if key >> 56 != length:
                continue
            _, lc = lookup_eow(key & mask, length - 1)
            p = (end.get(key, 0) - math.expm1(lc)) / (c_tot + 1.0)
            eow_len[length][key] = (f32(math.log(p)), f32(math.log1p(-p)))

    pass3 = Counter()
    for p in chunks:
        pass3.update(bnlm_segment(p, lambda b: bos_arr[b], lookup_eow))
    calibrated = dict(_core.prune(pass3, [vocab_size], **prune_kw)[0])
    return classic, calibrated


def test_calibrated_bnlm_reference():
    base = [
        '今天天气不错，我们一起去公园散步。',
        '今天的天气真好！',
        '这是一家不错的餐厅',
        'def foo(x):\n    return x + 12345\n',
        'The quick brown fox jumps over the lazy dog. ',
        'e\u0301 café 龘 😀\x00',
    ]
    docs = (base + ['今天天气不错，Hello world!\n    return 0;\n' * 300]) * 3
    for order in (1, 3, 6):
        for eu in (True, False):
            exp_classic, exp_calib = _ref_calibrated_train(docs, order, 400, 2, eu)
            kw = dict(order=order, max_vocab_size=400, min_count=2, ensure_unicode=eu)
            t_off = Trainer(boundary_calibration=False, **kw).train(docs, workers=4, verbose=False)
            t_on = Trainer(boundary_calibration=True, **kw).train(docs, workers=4, verbose=False)
            assert t_off.to_bytes() == Tokenizer(
                exp_classic).to_bytes(), f'classic mismatch ({order}, {eu})'
            assert t_on.to_bytes() == Tokenizer(
                exp_calib).to_bytes(), f'calib mismatch ({order}, {eu})'
    print('PASS 5. Classic & calibrated BNLM match Python reference (incl. >8KB window)')


def test_unified_pruning():
    docs = (['今天天气不错，我们一起去公园散步。'] * 30 + ['今天的天气真好！'] * 12 + ['这是一家不错的餐厅'] * 7 +
            ['这个主意不错，大家都觉得可行。'] * 4 + ['def foo(x):\n    return x + 12345\n'] * 15)
    for mc in (1, 2, 6):
        for bc in (False, True):
            kw = dict(min_count=mc, max_vocab_size=400, boundary_calibration=bc)
            a = Trainer(**kw).train(docs, workers=1, batch_size=7, verbose=False)
            b = Trainer(**kw).train(docs, workers=8, batch_size=31, verbose=False)
            assert a.to_bytes() == b.to_bytes()

    pool = Counter()
    for d in docs:
        b = d.encode()
        for n in range(2, 13):
            for i in range(len(b) - n + 1):
                pool[b[i:i + n]] += 1 + (i % 7 == 0)
    pieces = list(pool.items())
    assert len(pieces) > 256 + 267 * 4
    for target in (270, 400):
        got1 = _core.prune(pieces, [target], workers=1)
        got4 = _core.prune(pieces, [target], workers=4)
        assert got1 == got4
        assert [dict(o) for o in got4] == _ref_prune_nll(pieces, [target], 36)
    text = ''.join(chr(c) for c in range(1, 1024))
    tiny = Trainer(max_vocab_size=100, min_count=2).train([text] * 5, workers=2, verbose=False)
    byte_pieces = {p for i in range(3, tiny.vocab_size) if len(p := tiny.id_to_piece(i)) == 1}
    assert tiny.vocab_size == 259 and byte_pieces == {bytes([b]) for b in range(256)}
    assert tiny.decode(tiny.encode(text)) == unicodedata.normalize('NFC', text)
    assert len(_core.prune(pieces, [10])[0]) == 256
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


def test_bidirectional_bnlm():
    docs = ['今天天气不错，我们去散步。', 'Hello 123 １２３ 😀', 'ab' * 6000 + '\n\n' * 50] * 6
    chunks = [c.encode() for d in docs for c in re.findall(r'\D+|\d', d)]
    rev_chunks = [c[::-1] for c in chunks]
    for bc in (False, True):
        for order in (1, 3, 6):
            kw = dict(order=order,
                      min_count=2,
                      ensure_unicode=False,
                      boundary_calibration=bc,
                      workers=4)
            fwd = _core.train(chunks, [350], direction=0, **kw)[0]
            bwd = _core.train(rev_chunks, [350], direction=1, **kw)[0]
            assert sorted(fwd) == sorted((p[::-1], c) for p, c in bwd)

    raw_doc = b'raw invalid \x80\x81 bytes \xff'
    for direction in ('l2r', 'r2l', 'bi-am', 'bi-gm'):
        for bc in (False, True):
            kw = dict(max_vocab_size=[350, 250],
                      min_count=2,
                      ensure_unicode=True,
                      isolate_digits=True,
                      direction=direction,
                      boundary_calibration=bc)
            t1 = Trainer(**kw).train(docs, workers=1, batch_size=2, verbose=False)
            t2 = Trainer(**kw).train(docs, workers=8, batch_size=11, verbose=False)
            assert [t.to_bytes() for t in t1] == [t.to_bytes() for t in t2]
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
    print('PASS 8. Backward mirror equivalence & bidirectional determinism/UTF-8 safety')


if __name__ == '__main__':
    test_stale_batch_errors()
    test_added_tokens_removal()
    test_build_items_and_order1()
    test_exact_deletion_nll_pruning()
    test_calibrated_bnlm_reference()
    test_unified_pruning()
    test_batch_input_lifetime()
    test_bidirectional_bnlm()
    print('ALL AUDIT ROUND-2 TESTS PASSED!')
