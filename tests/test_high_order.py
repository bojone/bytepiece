"""Tests for high-order BytePiece training (Trainer(order=...)).

Covers order validation, 1st-order backward compatibility, deterministic high-order
Grow-and-Prune, multi-tier export, and round-trip encoding with special tokens.
"""

import importlib.util

from bytepiece import Tokenizer, Trainer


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
    for bad in (0, -1, 1.5, True, False, 'bad', None):
        try:
            Trainer(order=bad)
            raise AssertionError(f'should reject order={bad!r}')
        except ValueError:
            pass
    for good in (1, 2, 6, 'inf'):
        Trainer(order=good)
    print('PASS 1. order parameter validation')


def test_first_order_unchanged():
    docs = sample_corpus()
    t_default = Trainer(max_vocab_size=600).train(docs, workers=2, verbose=False)
    t_ord1 = Trainer(max_vocab_size=600, order=1).train(docs, workers=2, verbose=False)
    assert t_default.to_bytes() == t_ord1.to_bytes()
    print('PASS 2. order=1 is identical to default Trainer')


def test_high_order_training():
    if importlib.util.find_spec('any_gram') is None:
        print('SKIP 3. any-gram not installed')
        return
    docs = sample_corpus()
    probes = [docs[0], docs[1], docs[2], '未登录词🙂\x00\xff test']
    for order in ('inf', 6, 2):
        trainer = Trainer(max_vocab_size=800, order=order, special_tokens=['<|end|>'])
        tok = trainer.train(docs, workers=2, verbose=False)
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

    multi = Trainer(max_vocab_size=[500, 900],
                    order='inf',
                    ensure_unicode=False,
                    isolate_digits=True).train(docs, workers=2, verbose=False)
    assert isinstance(multi, list) and len(multi) == 2
    assert multi[0].vocab_size < multi[1].vocab_size
    for s in probes:
        assert multi[1].decode(multi[1].encode(s)) == s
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
    t_orig = Trainer(max_vocab_size=600, order='inf').train(varied, workers=4, verbose=False)
    t_shuf = Trainer(max_vocab_size=600, order='inf').train(shuffled, workers=4, verbose=False)
    assert t_orig.to_bytes() == t_shuf.to_bytes(), 'training must be invariant to document order'
    print('PASS 6. document-order invariance (no sampling)')

    # 7. Streaming (cache_mb=0) parity and 3-byte UTF-8 single-char pruning coverage.
    from bytepiece import _core
    ag_cfg = Trainer(max_vocab_size=400, order='inf')._build_anygram_config()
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
    for bad_cfg in ((1, 1, 1, 1), (1, 1, 1, -1), (0, 1, 1, 0)):
        try:
            _core.train(['hello world'] * 5, [300], anygram_config=bad_cfg)
            raise AssertionError(f'should reject anygram_config={bad_cfg!r}')
        except ValueError:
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


if __name__ == '__main__':
    test_order_validation()
    test_first_order_unchanged()
    test_high_order_training()
    print('ALL HIGH-ORDER TESTS PASSED!')
