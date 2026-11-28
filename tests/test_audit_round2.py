"""Targeted regression tests for state management and vocabulary edge cases.
Verifies batch error indices reset across calls, removed added tokens clear caches and
piece slots, and empty, mixed-type, or duplicate vocabularies behave consistently.

Blogs:
- https://kexue.fm/archives/9752
"""

import warnings
from bytepiece import Tokenizer, Trainer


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


if __name__ == '__main__':
    test_stale_batch_errors()
    test_added_tokens_removal()
    test_build_items_and_order1()
    print('ALL AUDIT ROUND-2 TESTS PASSED!')
