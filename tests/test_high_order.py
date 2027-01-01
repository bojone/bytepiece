"""Tests for high-order BytePiece training (Trainer(order=...)).

Covers order validation, 1st-order backward compatibility, deterministic high-order
Grow-and-Prune, multi-tier export, and round-trip encoding with special tokens.
"""

import importlib.util
from pathlib import Path
from runpy import run_path

from bytepiece import Tokenizer, Trainer

EVAL_SCRIPT = Path(__file__).resolve().parents[1] / 'benchmarks' / 'eval_high_order.py'


def sample_corpus():
    import random
    rng = random.Random(42)
    zh_words = [
        '机器学习', '人工智能', '自然语言', '计算机视觉', '深度学习', '神经网络', '重要分支', '快速发展', '数据挖掘', '模型训练', '分词器',
        '上下文', '概率分布', '条件独立', '统计推断'
    ]
    en_words = [
        'machine', 'learning', 'language', 'models', 'tokenization', 'higher', 'order', 'context',
        'probability', 'distribution', 'smoothing', 'estimation', 'transformer', 'attention',
        'neural'
    ]
    docs = []
    for i in range(300):
        zh = '，'.join(rng.sample(zh_words, 6)) + f'，实验编号{i}。'
        en = ' '.join(rng.sample(en_words, 10)) + f' value_{i} = {i * 17}.'
        code = f'def func_{i}(x_{i}, y):\n    return x_{i} * {i} + compute(y)\n'
        docs.extend([zh, en, code])
    return docs


def test_order_validation():
    for bad in (0, -1, 1.5, True, False, 'bad', None, 2**31):
        try:
            Trainer(order=bad)
            raise AssertionError(f'should reject order={bad!r}')
        except ValueError:
            pass
    for good in (1, 2, 6, 2**31 - 1, 'inf'):
        Trainer(order=good)
    print('PASS 1. order parameter validation')


def test_first_order_unchanged():
    docs = sample_corpus()
    t_default = Trainer(max_vocab_size=600).train(docs, workers=2, verbose=False)
    t_ord1 = Trainer(max_vocab_size=600, order=1, cache=False).train(docs, workers=2, verbose=False)
    assert t_default.to_bytes() == t_ord1.to_bytes()
    print('PASS 2. order=1 is identical to default Trainer')


def _comp(tok, corpus):
    nb = sum(len(s.encode('utf-8')) for s in corpus)
    nt = sum(len(tok.encode(s)) for s in corpus)
    return nb / max(nt, 1)


def test_first_order_constraints_and_loo():
    short = ['bcccccabcbcababbaaaccacabaacaaccacbcaccccabaaaabacbacbabcaca']
    loose, middle, tight = Trainer(400, min_compression=[1.0, 1.5, 2.0]).train(short, verbose=False)
    assert loose.to_bytes() == Trainer(400).train(short, verbose=False).to_bytes()
    assert loose.vocab_size < middle.vocab_size < tight.vocab_size
    assert _comp(middle, short) >= 1.5 and _comp(tight, short) >= 2.0

    docs = sample_corpus()
    for bad_kw in ({
            'max_vocab_size': 0
    }, {
            'max_vocab_size': -10
    }, {
            'max_vocab_size': True
    }, {
            'min_compression': 0.5
    }, {
            'min_compression': 0.0
    }, {
            'min_compression': True
    }, {
            'min_compression': float('nan')
    }, {
            'min_compression': float('inf')
    }, {
            'min_compression': []
    }, {
            'max_vocab_size': [400, 600],
            'min_compression': [2.0, 2.5, 3.0]
    }):
        try:
            Trainer(**bad_kw)
            raise AssertionError(f'should reject {bad_kw!r}')
        except ValueError:
            pass

    t1_c = Trainer(min_compression=2.5, order=1).train(docs, workers=2, verbose=False)
    assert _comp(t1_c, docs) >= 2.45
    t1_byte = Trainer(min_compression=1.0, order=1).train(docs, workers=2, verbose=False)
    assert t1_byte.vocab_size >= 259 and t1_byte.decode(t1_byte.encode(docs[0])) == docs[0]
    t1_empty = Trainer(min_compression=2.5, order=1).train(['', ''], workers=2, verbose=False)
    assert t1_empty.vocab_size == 259
    t1_conflict = Trainer(max_vocab_size=300, min_compression=99.0, order=1).train(docs[:40],
                                                                                   workers=2,
                                                                                   verbose=False)
    assert t1_conflict.vocab_size <= 300
    t1_bcast = Trainer(max_vocab_size=[350, 500], min_compression=2.2, order=1).train(docs,
                                                                                      workers=2,
                                                                                      verbose=False)
    assert len(t1_bcast) == 2 and t1_bcast[0].vocab_size <= 350 and t1_bcast[1].vocab_size <= 500
    # Verify 1st-order document-level Phi_LOO prunes DF=1 boilerplate (both pure-K and dual-constraint)
    # and is strictly deterministic across thread counts (1T == 4T) and storage tiers (RAM == spill == stream).
    from bytepiece import _core
    df1_docs = docs[:200] + [' '.join(['xyzzy_unique_doc_token'] * 40)]
    t_df1_1t = Trainer(max_vocab_size=800, order=1).train(df1_docs, workers=1, verbose=False)
    t_df1_4t = Trainer(max_vocab_size=800, order=1).train(df1_docs, workers=4, verbose=False)
    assert t_df1_1t.to_bytes() == t_df1_4t.to_bytes(), 'Phi_LOO order=1 must be 1T==4T bit-exact'
    p_ram = _core.train(df1_docs, [800], workers=4, cache_mb=64, verbose=False)[0]
    p_spl = _core.train(df1_docs, [800], workers=4, cache_mb=1, verbose=False)[0]
    p_str = _core.train(df1_docs, [800], workers=4, cache_mb=0, verbose=False)[0]
    assert sorted(p_ram) == sorted(p_spl) == sorted(p_str), 'Phi_LOO RAM/spill/stream mismatch'
    # The compression-only growth probe uses document lengths as well as token frequencies.
    skew = docs[:80] + [docs[-1] * 200, '', 'x']
    auto = _core.train(skew, [0], min_compressions=[1.5], workers=1, cache_mb=64, verbose=False)
    for mb in (0, 1):
        other = _core.train(skew[::-1], [0],
                            min_compressions=[1.5],
                            workers=4,
                            cache_mb=mb,
                            verbose=False)
        assert sorted(other[0]) == sorted(auto[0])
    # Verify encode(iter=True, return_offsets=True) parity on NFC and non-NFC inputs.
    ids_nfc, off_nfc = t_df1_1t.encode('hello world', iter=True, return_offsets=True)
    ids_nfd, off_nfd = t_df1_1t.encode('cafe\u0301', iter=True, return_offsets=True)
    assert ids_nfc == t_df1_1t.encode('hello world') and ids_nfd == t_df1_1t.encode('cafe\u0301')
    assert len(off_nfc) == len(ids_nfc) and off_nfd[-1][1] == 5
    for tok_chk in (t_df1_1t, Trainer(max_vocab_size=800, min_compression=1.5,
                                      order=1).train(df1_docs, workers=2, verbose=False)):
        try:
            tok_chk.piece_to_id(b'xyzzy_unique_doc_token')
            raise AssertionError('DF=1 boilerplate should be pruned by Phi_LOO')
        except KeyError:
            pass
    print(
        'PASS 2b. order=1 min_compression, dual conflict & self-consistent Phi_LOO (1T==4T, DF=1)')


def test_audit_observed_splits():
    from numpy import asarray, uint32

    splits = run_path(str(EVAL_SCRIPT))['alternative_splits']
    for weight in (10, 10.0):
        pieces = {bytes([i]): 1 for i in range(256)}
        pieces.update({b'ab': weight, b'abc': 200, b'ac': 10})
        tok = Tokenizer(pieces)
        tok.add_tokens('<x>')
        tok.add_special_tokens({'<s>': tok.vocab_size + 1})
        tok = Tokenizer.from_bytes(tok.to_bytes())
        ids = asarray(tok.encode(b'abcabc<x><s>'), dtype=uint32)
        assert splits(tok, ids) == [([tok.piece_to_id(b'abc')],
                                     [tok.piece_to_id(b'ab'), tok.piece_to_id(b'c')])]


def test_reference_documents():
    chunks = run_path(str(EVAL_SCRIPT.with_name('run_benchmark.py')))['unigram_chunks']
    first = 'a' * 2047
    rest = '中文' + '\n' * 40
    assert list(chunks([first + rest, 'b'])) == [first, rest, 'b']

    reference = run_path(str(EVAL_SCRIPT))['ReferenceTokenizer']
    adapter = {
        'vocab_size': 256,
        'piece_to_id': lambda piece: int(piece[3:5], 16),
        'encode_batch': lambda texts, n: [list(s.replace('▁', ' ').encode()) for s in texts],
        'decode': lambda ids: bytes(ids).decode(),
    }
    texts = ['▁▁', '中文▁ ', 'a\nb']
    ids, offsets = reference(adapter, 'sp_unigram').encode_batch_flat(texts, 1)
    assert ids.tolist() == list(''.join(texts).encode())
    assert offsets.tolist() == [0, 6, 16, 19]


def test_stability_sample():
    from tempfile import TemporaryDirectory

    encode = run_path(str(EVAL_SCRIPT))['encode_jsonl']
    tok = Tokenizer()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'eval.jsonl'
        path.write_text('"e\u0301"\n"é"\n"b"\n"b"\n"c"\n"d"\n', encoding='utf-8')
        for seen, expected, count in ((None, ['é', 'é'], 6), ({'é'}, ['b', 'c'], 3)):
            sample = []
            _, lengths, _ = encode(tok, path, threads=1, batch_size=1, seen=seen,
                                   sample=sample, sample_size=2)
            assert sample == expected and len(lengths) == count


def check_pruning_cache(docs):
    import ctypes
    from unittest.mock import patch
    from any_gram._binding import get_lib

    lib = get_lib()
    probe, splits = lib.ag_bp_probe_v1, lib.ag_bp_splits_v1
    calls = []

    @ctypes.CFUNCTYPE(probe.restype, *probe.argtypes)
    def record_probe(*args):
        status = probe(*args)
        calls.append((args[2], args[4], args[5], status))
        return status

    with patch.object(lib, 'ag_bp_probe_v1', record_probe):
        Trainer(min_compression=1., order=6).train(docs, workers=2, verbose=False)
    assert calls and all(row == (len(docs), 2, 6, None) for row in calls), calls

    @ctypes.CFUNCTYPE(splits.restype, *splits.argtypes)
    def record(*args):
        status = splits(*args)
        calls.append((args[10], args[2], args[4], args[5], args[6], status))
        return status

    def train(trainer):
        calls.clear()
        tok = trainer.train(docs, workers=2, verbose=False)
        order = 0 if trainer.order == 'inf' else trainer.order
        assert len(calls) == 2 and all(n > 0 for n, *_ in calls), calls
        expected = len(docs), 2, order, int(trainer.cache), None
        assert all(row[1:] == expected for row in calls), calls
        return tok.to_bytes(), calls[0][0]

    with patch.object(lib, 'ag_bp_splits_v1', record):
        for order in (2, 6, 'inf'):
            trainer = Trainer(500, order=order)
            assert trainer.cache is True
            cached, candidates = train(trainer)
            trainer.cache = False
            base, other_candidates = train(trainer)
            assert candidates == other_candidates and cached != base
            assert train(Trainer(500, order=order, cache=True))[0] == cached
    print('PASS 3b. both pruning rounds use the requested cache mode')


def check_scoring_errors(docs):
    import ctypes
    from unittest.mock import patch
    from any_gram._binding import get_lib

    lib = get_lib()

    error = ctypes.create_string_buffer(b'synthetic failure')

    def failed(*args):
        return ctypes.addressof(error)

    def invalid(*args):
        ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_double))[0] = float('nan')

    def negative(*args):
        ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_double))[0] = -1.

    for name, failure, stage in [('ag_bp_probe_v1', failed, 'growth'),
                                 ('ag_bp_probe_v1', invalid, 'growth'),
                                 ('ag_bp_probe_v1', negative, 'growth'),
                                 ('ag_bp_splits_v1', failed, 'pruning'),
                                 ('ag_bp_splits_v1', invalid, 'pruning')]:
        fn = getattr(lib, name)
        callback = ctypes.CFUNCTYPE(ctypes.c_void_p, *fn.argtypes)(failure)
        limits = dict(min_compression=1.) if stage == 'growth' else dict(max_vocab_size=400)
        with patch.object(lib, name, callback):
            try:
                Trainer(order=6, **limits).train(docs, workers=2, verbose=False)
            except RuntimeError as e:
                assert 'any-gram' in str(e) and stage in str(e), e
                if failure is failed:
                    assert 'synthetic failure' in str(e), e
            else:
                raise AssertionError(f'{name} failure ignored during {stage}')
    print('PASS 3c. failed any-gram fits, probes and deletion scores raise RuntimeError')


def check_anygram_dependency():
    import any_gram
    from any_gram import _binding
    from types import SimpleNamespace
    from unittest.mock import patch

    trainer = Trainer(400, order='inf')

    def rejected(error=RuntimeError):
        try:
            trainer.train(['abc'], verbose=False)
        except error as e:
            assert 'any-gram>=0.2.0' in str(e), e
        else:
            raise AssertionError('accepted incompatible any-gram')

    with patch.dict('sys.modules', any_gram=None):
        rejected(ImportError)
    lib = _binding.get_lib()
    with patch.object(_binding, 'get_lib') as load:
        for version in ('0.1.3', '0.2.0rc1', '0.2.0.dev1', '0.1+local.2.0', None,
                        '0.2.0.postbad', '0.2.0+', '0.2.0+cpu+test'):
            with patch.object(any_gram, '__version__', version):
                rejected()
        with patch.object(any_gram, '__version__'):
            del any_gram.__version__
            rejected()
        load.assert_not_called()
        for name in ('ag_bp_probe_v1', 'ag_bp_splits_v1'):
            load.return_value = SimpleNamespace(**{name: getattr(lib, name)})
            rejected()
    expected = trainer._build_anygram_config(0)
    for version in ('0.2', '0.2.0+local', '0.2.0.post1', '0.2.0.post2+cpu.x64'):
        with patch.object(any_gram, '__version__', version):
            assert trainer._build_anygram_config(0) == expected
    print('PASS 3a. missing package, incompatible version and missing v1 callbacks rejected')


def test_high_order_training():
    if importlib.util.find_spec('any_gram') is None:
        print('SKIP 3. any-gram not installed')
        return
    docs = sample_corpus()
    check_anygram_dependency()
    check_pruning_cache(docs[:120])
    check_scoring_errors(docs[:120])
    probes = [docs[0], docs[1], docs[2], '未登录词🙂\x00\xff test']
    trainer = Trainer(max_vocab_size=800, special_tokens=['<|end|>'])
    for order in ('inf', 6, 2, 1):
        trainer.order = order
        tok = trainer.train(docs, workers=2, verbose=False)
        fresh = Trainer(max_vocab_size=800, order=order, special_tokens=['<|end|>'])
        assert tok.to_bytes() == fresh.train(docs, workers=2, verbose=False).to_bytes()
        assert isinstance(tok, Tokenizer)
        assert 256 + 4 <= tok.vocab_size <= 800
        for s in probes:
            assert tok.decode(tok.encode(s)) == s
        raw_pieces = {
            tok.id_to_piece(i): tok.piece_count(tok.id_to_piece(i))
            for i in range(3, tok.vocab_size) if not tok.is_special_token_id(i)
        }
        assert Tokenizer(
            raw_pieces, drop_dead=True
        ).vocab_size == len(raw_pieces) + 3, 'redundant piece left after anygram_prune'
        assert tok.encode('a<|end|>b')[-2] == tok.piece_to_id('<|end|>') or tok.encode(
            '<|end|>') == [tok.piece_to_id('<|end|>')]
        print(f'PASS 3. high-order training (order={order!r}, V={tok.vocab_size})')

    a = Trainer(max_vocab_size=800, order='inf').train(docs, workers=2, verbose=False)
    b = Trainer(max_vocab_size=800, order='inf').train(docs, workers=2, verbose=False)
    assert a.to_bytes() == b.to_bytes(), 'high-order training must be deterministic'
    print('PASS 4. high-order training determinism')

    caps = [500, 900]
    options = dict(order='inf', ensure_unicode=False, isolate_digits=1)
    multi = Trainer(caps, **options).train(docs, workers=2, verbose=False)
    assert isinstance(multi, list) and len(multi) == len(caps)
    for cap, tok in zip(caps, multi):
        solo = Trainer(cap, **options).train(docs, workers=2, verbose=False)
        assert tok.vocab_size <= cap and tok.to_bytes() == solo.to_bytes()
        for s in probes:
            assert tok.decode(tok.encode(s)) == s
    print('PASS 5. multi-tier high-order export with isolate_digits / ensure_unicode=False')

    import random
    rng = random.Random(7)
    zh = [
        '机器学习', '人工智能', '自然语言', '计算机视觉', '深度学习', '神经网络', '分词器', '上下文', '概率分布', '统计推断', '条件独立',
        '模型训练'
    ]
    en = [
        'machine', 'learning', 'language', 'models', 'tokenization', 'context', 'probability',
        'smoothing', 'transformer', 'attention', 'neural', 'entropy'
    ]
    varied = []
    for i in range(1, 161):
        a = '，'.join(rng.sample(zh, 1 + i % 7)) + '。' * (1 + i % 3)
        b = ' '.join(rng.sample(en, 2 + i % 9)) + f' {i * i % 97}.'
        c = f'def f_{i % 23}(x):\n    return x + {i % 31}\n'
        varied.extend([a] * (1 + i % 4) + [b] * (1 + i % 5) + [c] * (1 + i % 3))
    shuffled = varied[:]
    random.Random(99).shuffle(shuffled)
    # 6. Order=1 strict document-order invariance & high-order full-corpus stability (no sampling).
    t1_orig = Trainer(max_vocab_size=600, order=1).train(varied, workers=4, verbose=False)
    t1_shuf = Trainer(max_vocab_size=600, order=1).train(shuffled, workers=4, verbose=False)
    assert t1_orig.to_bytes() == t1_shuf.to_bytes(
    ), 'order=1 must be strictly invariant to doc order'
    t_orig = Trainer(max_vocab_size=600, order='inf').train(varied, workers=4, verbose=False)
    t_shuf = Trainer(max_vocab_size=600, order='inf').train(shuffled, workers=4, verbose=False)
    assert abs(t_orig.vocab_size - t_shuf.vocab_size) <= 10
    assert Trainer(max_vocab_size=600,
                   order='inf').train(varied, workers=1,
                                      verbose=False).to_bytes() == t_orig.to_bytes()
    print('PASS 6. order=1 doc-order invariance & high-order full-corpus determinism')

    # 7. Streaming (cache_mb=0) parity and 3-byte UTF-8 single-char pruning coverage.
    from bytepiece import _core
    ag_cfg = Trainer(order='inf')._build_anygram_config(order=0)
    p_ram = _core.train(varied, [400], workers=4, cache_mb=64, verbose=False,
                        anygram_config=ag_cfg)[0]
    p_str = _core.train(varied, [400], workers=4, cache_mb=0, verbose=False,
                        anygram_config=ag_cfg)[0]
    assert sorted(p_ram) == sorted(p_str), 'streaming high-order path must match RAM cache'
    # Verify 3-byte single Han chars can be pruned down to target when corpus is pure Chinese.
    zh_only = [f'第{i}次测试中文生僻字覆盖率' + chr(0x4e00 + (i % 200)) * 2 for i in range(600)]
    t_zh = Trainer(max_vocab_size=320, order='inf', ensure_unicode=True).train(zh_only,
                                                                               workers=2,
                                                                               verbose=False)
    assert 256 + 3 <= t_zh.vocab_size <= 320
    # Verify invalid anygram_config and streaming exception propagation.
    for index, value in ((2, 1), (2, -1), (0, 0), (1, 0)):
        bad_cfg = ag_cfg[:index] + (value,) + ag_cfg[index + 1:]
        try:
            _core.train(['hello world'] * 5, [300], anygram_config=bad_cfg)
            raise AssertionError(f'should reject anygram_config={bad_cfg!r}')
        except ValueError:
            pass
    try:
        _core.train(docs, [400], anygram_config=ag_cfg[:-1])
        raise AssertionError('should reject the truncated callback layout')
    except TypeError:
        pass

    class _FailOnPass:

        def __init__(self, fail_pass):
            self.calls, self.fail_pass = 0, fail_pass

        def __iter__(self):
            self.calls += 1
            for i in range(60):
                if self.calls == self.fail_pass and i == 10:
                    raise RuntimeError('stream boom')
                yield f'hello world token {i % 7} foo bar baz'

    caught = False
    for fp in (1, 2, 3, 4):
        try:
            _core.train(_FailOnPass(fp), [270],
                        workers=2,
                        cache_mb=0,
                        verbose=False,
                        anygram_config=ag_cfg)
        except RuntimeError as e:
            assert 'stream boom' in str(e)
            caught = True
    assert caught
    print('PASS 7. streaming parity, error propagation & multi-segment (k>=3) UTF-8 pruning')

    # 8. High-order fixed min_compression (auto vocab_size) and dual constraints.
    t_empty = Trainer(min_compression=2.5, order='inf').train(['', ''], workers=2, verbose=False)
    assert t_empty.vocab_size == 259

    multi_c = Trainer(min_compression=[2.2, 2.8], order='inf').train(docs, workers=4, verbose=False)
    assert len(multi_c) == 2
    for c_val, tm in zip((2.2, 2.8), multi_c):
        ts = Trainer(min_compression=c_val, order='inf').train(docs, workers=2, verbose=False)
        assert tm.to_bytes() == ts.to_bytes(), f'multi!=solo for min_compression={c_val}'
        for s in probes:
            assert tm.decode(tm.encode(s)) == s
    assert _comp(multi_c[1], docs) >= _comp(multi_c[0], docs)

    t_dual = Trainer(max_vocab_size=600, min_compression=2.8, order='inf',
                     special_tokens=['<|s|>']).train(docs, workers=2, verbose=False)
    assert t_dual.vocab_size <= 600 and t_dual.special_tokens['<|s|>'] == 3
    assert _comp(t_dual, docs) >= 2.7
    t_dual_multi = Trainer(max_vocab_size=600, min_compression=[2.2, 2.8],
                           order='inf').train(docs, workers=2, verbose=False)
    assert len(t_dual_multi) == 2 and all(t.vocab_size <= 600 for t in t_dual_multi)
    t_high = Trainer(min_compression=99.0, order='inf').train(docs[:20], workers=2, verbose=False)
    assert t_high.vocab_size >= 259
    print('PASS 8. high-order min_compression (auto vocab, dual constraints, multi==solo)')


if __name__ == '__main__':
    test_order_validation()
    test_first_order_unchanged()
    test_first_order_constraints_and_loo()
    test_audit_observed_splits()
    test_reference_documents()
    test_stability_sample()
    test_high_order_training()
    print('ALL HIGH-ORDER TESTS PASSED!')
