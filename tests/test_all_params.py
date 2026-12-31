"""Exhaustive parameter matrix for BytePiece public classes and methods.
Exercises every configuration field and keyword option across normal usage, boundary
conditions, and invalid inputs, verifying both return formats and exception contracts.

Blogs:
- https://kexue.fm/archives/9752
"""

import os
import sys
import math
import pickle
import tempfile
import subprocess
from unittest.mock import patch
import numpy as np
from bytepiece import (Trainer, Tokenizer, AddedToken, TemplateProcessor, FIMProcessor,
                       IncrementalDecoder)
from bytepiece.pipeline import _Encoded

VOCAB = {b'hello': 100, b' world': 80, b'\n\n': 50, **{bytes([i]): 1 for i in range(256)}}
passed = []


def ok(name):
    passed.append(name)
    print('  PASS', name)


def raises(exc, fn, name):
    try:
        fn()
    except exc:
        ok(name)
    else:
        raise AssertionError(f'{name}: expected {exc.__name__}')


def test_drop_dead_option(tmp):
    print('[1] Tokenizer(drop_dead=True)')
    counts = {'你好': 10, b'hello': 20, b'ab': 1, b'a': 100, b'b': 100}
    t = Tokenizer(counts, drop_dead=True)
    assert t.vocab_size == 261 and Tokenizer(counts).vocab_size == 8
    raises(KeyError, lambda: t.piece_to_id(b'ab'), 'drop_dead=True removes wasted piece')
    assert isinstance(Tokenizer(counts).piece_to_id(b'ab'), int)
    p = os.path.join(tmp, 'ext.bpk')
    t.save(p)
    assert Tokenizer(p).decode(Tokenizer(p).encode('你好hello ab')) == '你好hello ab'
    raises(ValueError, lambda: Tokenizer(list(counts.items())), 'Tokenizer with list')
    raises(ValueError, lambda: Tokenizer(list(counts.items()), drop_dead=True),
           'drop_dead=True with list')
    mixed_keys = {'a': 30, b'a': 1, 'ab': 5}
    assert Tokenizer(mixed_keys).piece_count(b'a') == 31
    assert Tokenizer(mixed_keys, drop_dead=True).piece_count(b'a') == 31
    ok('Tokenizer(drop_dead=True) removes wasted pieces & saves .bpk')

    import json
    cases = [
        (os.path.join(tmp, 'ext.json'), {}),
        (os.path.join(tmp, 'ext.dat'), dict(format='json')),
        (os.path.join(tmp, 'old_ext.model'), dict(format='json')),
    ]
    for jp, kw in cases:
        t.save(jp, **kw)
        raw = json.loads(open(jp, encoding='utf-8').read())
        assert any(v[1] == '你好' and isinstance(v[2], int) and v[2] >= 1 for v in raw.values())
        assert Tokenizer(jp).to_bytes() == t.to_bytes()
    total = sum(v[2] for v in raw.values())
    prob_json = {k: [v[0], v[1], v[2] / total] for k, v in raw.items()}
    assert Tokenizer(prob_json).encode('你好hello ab') == t.encode('你好hello ab')
    bp = os.path.join(tmp, 'default.model')
    t.save(bp)
    assert open(bp, 'rb').read(8) == b'BPC20002'
    cnt = t.piece_count('你好'.encode())
    assert cnt > 0
    for clone in (Tokenizer(bp), pickle.loads(pickle.dumps(t))):
        assert clone.piece_count('你好'.encode()) == cnt
        cp = os.path.join(tmp, 'clone.json')
        clone.save(cp)
        assert open(cp, encoding='utf-8').read() == open(cases[0][0], encoding='utf-8').read()
    t_float = Tokenizer({'你好': 0.6, 'hello': 0.4})
    assert t_float.piece_count('你好'.encode()) == 0
    assert Tokenizer.from_bytes(t_float.to_bytes()).piece_count('你好'.encode()) == 0
    fp = os.path.join(tmp, 'prob.json')
    t_float.save(fp)
    assert all(0 < v[2] < 1 for v in json.loads(open(fp, encoding='utf-8').read()).values())
    assert Tokenizer(fp).encode('你好hello') == t_float.encode('你好hello')
    raises(KeyError, lambda: t.piece_count(b'missing'), 'piece_count missing piece')
    raises(TypeError, lambda: t.piece_count('你好'), 'piece_count str rejected')
    ok('Tokenizer.save(.json) raw counts symmetric across .bpk/pickle & float fallback')
    raises(ValueError, lambda: t.save(p, format='bad'), 'save invalid format')
    raises(ValueError, lambda: Tokenizer(None, drop_dead=True), 'drop_dead=True with None')
    raises(ValueError, lambda: Tokenizer(t.to_bytes(), drop_dead=True),
           'drop_dead=True with binary')
    raises(ValueError, lambda: Tokenizer({'a': 0}, drop_dead=True),
           'drop_dead=True with zero count')
    raises(ValueError, lambda: Tokenizer({'a': 1.5}, drop_dead=True),
           'drop_dead=True with float count')
    raises(ValueError, lambda: Tokenizer({'a': True}), 'bool count rejected')
    raises(ValueError, lambda: Tokenizer({'a': True}, drop_dead=True),
           'drop_dead=True with bool count')


def test_added_token_and_processors():
    print('[2] AddedToken, TemplateProcessor, FIMProcessor, IncrementalDecoder')
    at = AddedToken('<x>',
                    single_word=True,
                    lstrip=True,
                    rstrip=True,
                    special=False,
                    normalized=True,
                    atomic=True)
    assert str(at) == '<x>'
    t = Tokenizer()
    t.add_tokens([at])
    assert t.encode('a  <x>  b') == t.encode('a') + t.encode('<x>') + t.encode('b')
    assert '<x>' in t.decode(t.encode('<x>'))
    ok('AddedToken(all 7 fields incl. HF-compat single_word/normalized)')

    pp = TemplateProcessor(single='<bos> $0 <eos>',
                           pair='$A <sep>:1 $1:1 <eos>:1',
                           special_tokens={'<sep>': 99})
    assert pp.num_added_tokens(False) == 2 and pp.num_added_tokens(True) == 2
    out = pp(_Encoded([10], [0], [(0, 1)]), _Encoded([20], [0], [(0, 1)]))
    assert out.ids == [10, 99, 20, 2] and out.type_ids == [0, 1, 1, 1]
    assert out.offsets[1] == (0, 0)
    raises(KeyError, lambda: TemplateProcessor('<unk_sp> $A')(_Encoded([1], [0])),
           'TemplateProcessor unknown special token')
    ok('TemplateProcessor(single/pair/$0/$1/:1/special_tokens)')

    fim = FIMProcessor(prefix='<PRE>', suffix='<SUF>', middle='<MID>', format='SPM')
    assert fim.build('P', 'S', 'M') == '<PRE><SUF>S<MID>PM'
    psm = FIMProcessor(format='psm').build('P', 'S')
    assert psm == '<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>'
    raises(ValueError, lambda: FIMProcessor(format='bad'), 'FIMProcessor invalid format')
    tok = Tokenizer()
    ids = tok.encode_fim('P', 'S', middle='M', fim_processor=fim)
    assert tok.decode(ids, skip_special_tokens=False) == '<PRE><SUF>S<MID>PM'
    ok('FIMProcessor(custom tokens, psm/spm) & encode_fim(middle, fim_processor)')

    t_byte = Tokenizer()
    dec = IncrementalDecoder(t_byte, skip_special_tokens=False, errors='strict')
    ids = t_byte.encode('你好') + [1] + t_byte.encode('世')
    assert ''.join(dec.decode(i) for i in ids) == '你好<bos>世'
    dec.decode(t_byte.encode('好')[0])
    raises(UnicodeDecodeError, dec.flush, 'IncrementalDecoder errors=strict on incomplete tail')
    dec.reset()
    assert dec.flush() == ''
    dec_ig = t_byte.stream_decoder(skip_special_tokens=True, errors='ignore')
    for i in t_byte.encode('你好')[:2]:
        dec_ig.decode(i)
    assert dec_ig.flush() == ''
    raises(ValueError, lambda: t_byte.stream_decoder(errors='bad'),
           'IncrementalDecoder invalid errors')
    assert list(t_byte.decode_stream(t_byte.encode('你好')[:2], flush=False)) == []
    ok('IncrementalDecoder & decode_stream(skip_special, errors, reset, flush=False)')


def test_trainer_params(tmp):
    print('[3] Trainer parameters')
    docs = ['今天天气不错123，我们去散步。', '今天天气真好456！'] * 40
    for mpl in ('inf', 8):
        tr = Trainer(max_vocab_size=(400, ),
                     max_piece_length=mpl,
                     isolate_digits=1,
                     ensure_unicode=False,
                     special_tokens={'<sp>': 3})
        tok, = tr.train(docs, workers=0, verbose=True)
        assert tok.piece_to_id('<sp>') == 3
    ok("Trainer(1-tuple -> list[Tokenizer], mpl='inf'/int, workers=0)")

    raises(ValueError, lambda: Trainer(max_vocab_size=[]), 'Trainer empty max_vocab_size list')
    invalid = (True, False, None, math.inf, -math.inf, math.nan, 8.0, 2.9, '2', -1)
    for name in ('max_piece_length', 'isolate_digits', 'order'):
        for bad in invalid + (() if name == 'isolate_digits' else (0, )):
            case = f'{name}={bad!r}'
            raises(ValueError, lambda: Trainer(**{name: bad}), f'Trainer rejects {case}')
            tr = Trainer(500)
            setattr(tr, name, bad)
            raises(ValueError, lambda: tr.train(docs, verbose=False), f'Trainer revalidates {case}')
    for bad in (0, 1, 'False', None):
        raises(ValueError, lambda: Trainer(cache=bad), f'Trainer rejects cache={bad!r}')
        tr = Trainer(500, order='inf')
        tr.cache = bad
        raises(ValueError, lambda: tr.train(docs, verbose=False), f'Trainer revalidates cache={bad!r}')
    for good_iso in (0, 1, 2, 'inf'):
        Trainer(isolate_digits=good_iso)
    ok("Trainer max_piece_length & isolate_digits validation (int or 'inf')")

    repeated = ['abc123456xyz' * 20] * 128
    tr = Trainer(500)
    baseline = tr.train(repeated, verbose=False).to_bytes()
    for limit, digits in [(36, 1), (2, 0), ('inf', 3)]:
        tr.max_piece_length, tr.isolate_digits = limit, digits
        fresh = Trainer(500, max_piece_length=limit, isolate_digits=digits)
        actual = tr.train(repeated, verbose=False).to_bytes()
        assert actual != baseline and actual == fresh.train(repeated, verbose=False).to_bytes()
    ok('Trainer uses current piece length and digit limits on every call')

    mixed = ['abc１２３xyz', 'a١٢b3'.encode(), b'\xff4\x00'] * 64
    chunks = ['abc１２３xyz', 'a١٢b', '3', b'\xff', b'4', b'\x00'] * 64
    expected = Trainer(500).train(chunks, verbose=False).to_bytes()
    assert Trainer(500, isolate_digits=1).train(mixed, verbose=False).to_bytes() == expected
    ok('isolate_digits=1 separates only ASCII digits')
    raises(TypeError, lambda: Trainer().train((x for x in docs), verbose=False),
           'Trainer one-shot generator')

    toks = Trainer(max_vocab_size=[400, 300]).train(docs, workers=-1, verbose=False)
    for s, tok in zip((400, 300), toks):
        p_bin = os.path.join(tmp, f'multi.{s}.bpk')
        tok.save(p_bin)
        assert Tokenizer(p_bin).vocab_size <= s
    # Early byte-only outputs and duplicate caps must keep the caller's order.
    caps = [400, 259, 300, 400]
    mixed = Trainer(max_vocab_size=caps).train(docs, workers=2, verbose=False)
    expected = [toks[0], Trainer(max_vocab_size=259).train(docs, verbose=False), toks[1], toks[0]]
    assert [t.to_bytes() for t in mixed] == [t.to_bytes() for t in expected]
    ok('Trainer multi-vocab list[Tokenizer] & Tokenizer.save & workers=-1')

    from bytepiece import _core
    direct = _core.train(docs, [400, 300], workers=2)
    assert [Tokenizer(dict(p)).to_bytes() for p in direct] == [t.to_bytes() for t in toks]
    spill = _core.train(docs, [400, 300], workers=2, cache_mb=1)
    stream = _core.train(docs, [400, 300], workers=2, cache_mb=0)
    assert direct == spill == stream
    raises(TypeError, lambda: _core.train(iter(docs), [400]), 'train one-shot iterator')
    raises(OverflowError, lambda: _core.unigram_prune(VOCAB, [300], max_piece_length=-1),
           'unigram_prune negative max_piece_length')
    assert dict(_core.unigram_prune({
        b'a': 10,
        b'b': 10,
        b'ab': 1
    })) == {
        **{
            bytes([i]): 1
            for i in range(256)
        }, b'a': 11,
        b'b': 11
    }
    ok('Stateless _core.train parity (RAM == pread spill == streaming) & validation')

    prog_code = (
        "import sys; from bytepiece import Trainer; "
        "Trainer(max_vocab_size=350).train("
        "['今天天气不错123，我们去散步。', '今天的天气真好456！'] * 40, workers=2, verbose=(sys.argv[1] != '0'))")
    p_quiet = subprocess.run([sys.executable, '-c', prog_code, '0'],
                             capture_output=True,
                             text=True,
                             check=True)
    assert p_quiet.stderr == '', p_quiet.stderr
    p_verb = subprocess.run([sys.executable, '-c', prog_code, '1'],
                            capture_output=True,
                            text=True,
                            check=True)
    for tag in ('[Round 0 (256 bytes)] done:', '[Merge R1', '[Prune (K=350)] done:'):
        assert tag in p_verb.stderr, (tag, p_verb.stderr)
    ok('Built-in C++ progress logging (verbose & quiet mode)')

    big_docs = ['今天天气不错123，我们去散步。\n'] * 6000
    t_1w = Trainer(max_vocab_size=300).train(big_docs, workers=1, verbose=False)
    t_4w = Trainer(max_vocab_size=300).train(big_docs, workers=4, verbose=False)
    assert t_1w.to_bytes() == t_4w.to_bytes()
    ok('Trainer multi-thread determinism (1 vs 4 workers)')


def test_tokenizer_init_and_serialization(tmp):
    print('[4] Tokenizer __init__ / config / serialization')
    vocab = {'a': 5, b'b': 3}
    t = Tokenizer(vocab,
                  seed=42,
                  pad_token_id=7,
                  padding_side='left',
                  truncation_side='left',
                  chat_template='{{ messages }}')
    assert t.pad_token_id == 7 and t.bos_token_id == 1 and t.eos_token_id == 2
    raises(ValueError, lambda: Tokenizer(bos_token_id=8), 'non-default bos_token_id rejected')
    raises(ValueError, lambda: Tokenizer(eos_token_id=9), 'non-default eos_token_id rejected')
    a1 = t.encode('ab', alpha=0.5)
    t2 = pickle.loads(pickle.dumps(t))
    assert t2.encode('ab', alpha=0.5) == a1 and t2.pad_token_id == 7
    ok('Tokenizer(seed, config metadata fields, pickle state)')

    raises(TypeError, lambda: Tokenizer(bad_key=1), 'Tokenizer unknown config')
    raises(ValueError, lambda: Tokenizer(padding_side='bad'), 'invalid padding_side')
    raises(ValueError, lambda: Tokenizer(truncation_side='bad'), 'invalid truncation_side')

    bpk = os.path.join(tmp, 'm.bpk')
    t.save(bpk)
    assert Tokenizer(bpk, mmap=False).encode('ab') == t.encode('ab')
    assert Tokenizer.load_mmap(bpk, padding_side='left').padding_side == 'left'
    bad_json = os.path.join(tmp, 'not_bpk.json')
    with open(bad_json, 'w') as f:
        f.write('{}')
    raises(ValueError, lambda: Tokenizer.load_mmap(bad_json), 'load_mmap non-binary')
    assert Tokenizer.from_bytes(bytearray(t.to_bytes()), seed=1).encode('ab') == t.encode('ab')
    ok('Tokenizer(mmap=False), load_mmap(+config & error), from_bytes(bytearray, seed)')

    d = os.path.join(tmp, 'pretrained')
    t.save_pretrained(d, save_hf=True)
    assert os.path.exists(os.path.join(d, 'tokenizer.json'))
    loaded = Tokenizer.from_pretrained(d)
    assert loaded.pad_token_id == 7 and loaded.encode('ab') == t.encode('ab')
    ok('save_pretrained(save_hf=True) / from_pretrained')


def test_encode_and_options():
    print('[5] Encode methods & all _Options / C-level kwargs')
    t = Tokenizer(VOCAB)
    t.add_special_tokens([AddedToken('<sp>', lstrip=True, rstrip=True)])

    assert t.encode('hello', add_bos=True, add_eos=True) == [1] + t.encode('hello') + [2]
    assert list(t.encode('hello', iter=True)) == t.encode('hello')
    assert t.tokenize('hello') == [b'hello'] and t.tokenize_batch(['hello']) == [[b'hello']]
    ok('encode(add_bos/add_eos/iter), tokenize, tokenize_batch')

    split_ids = t.encode('x<sp>y', split_special_tokens=True)
    assert split_ids == t.encode('x<sp>y', allowed_special=set())
    sp_id = t.piece_to_id('<sp>')
    assert sp_id in t.encode('<sp>', allowed_special='all')
    assert sp_id in t.encode('<sp>', disallowed_special=set())
    raises(ValueError, lambda: t.encode('<sp>', disallowed_special='all'), 'disallowed_special=all')

    assert t.encode('hello', max_length=0) == []
    assert t.encode('hello', add_bos=True, max_length=0) == []
    assert t.encode('hello', add_bos=True, add_eos=True, max_length=1) == [1]
    assert t.encode('hello', add_bos=True, add_eos=True, max_length=2) == [1, 2]
    t_l = Tokenizer({b'hello': 100}, truncation_side='left')
    assert t_l.encode('hello', add_bos=True, add_eos=True, max_length=1) == [2]
    assert t_l.encode('hello', add_bos=True, add_eos=True, max_length=2) == [3, 2]
    t_tp = Tokenizer({b'hello': 100}, post_processor=TemplateProcessor('<bos> $A <eos>'))
    assert t_tp.encode('hello', max_length=1) == [1]
    assert t_tp.encode('hello', max_length=2) == [1, 2]
    t_tp.truncation_side = 'left'
    assert t_tp.encode('hello', max_length=1) == [2]
    assert t_tp.encode('hello', max_length=2) == [3, 2]
    raises(ValueError, lambda: t.encode('a', return_offsets=True, offset_type='bad'),
           'invalid offset_type')
    ok('special masks & extreme max_length (left/right, TemplateProcessor), offset_type')

    _, offs_char = t.encode('e\u0301a', return_offsets=True, offset_type='char')
    _, offs_byte = t.encode('e\u0301a', return_offsets=True, offset_type='byte')
    assert offs_char == [(0, 2), (0, 2), (2, 3)]
    assert offs_byte == [(0, 1), (1, 2), (2, 3)]
    ok('offset_type=char/byte with NFC alignment')

    text = 'hello world hello world'
    long_ids = t.encode(text)
    ml = len(long_ids) - 2
    assert len(t.encode(text, truncation=True, max_length=ml)) == ml
    t_left = Tokenizer(VOCAB, truncation_side='left')
    assert t_left.encode(text, max_length=ml) == long_ids[-ml:]
    main, over = t.encode(text, max_length=3, stride=1, return_overflowing_tokens=True)
    assert main == long_ids[:3] and len(over) > 0
    assert t.encode(text, truncation=False, max_length=3) == long_ids
    raises(ValueError, lambda: t.encode('x', truncation=True), 'truncation without max_length')
    neg_stride = lambda: t.encode('x', max_length=3, stride=-1, return_overflowing_tokens=True)
    eq_stride = lambda: t.encode('x', max_length=3, stride=3, return_overflowing_tokens=True)
    raises(ValueError, neg_stride, 'negative stride')
    raises(ValueError, eq_stride, 'stride >= max_length')
    raises(ValueError, lambda: t.encode('hello', max_length=-1), 'negative max_length')
    ok('truncation(True/False/side), max_length, stride, return_overflowing_tokens')

    plain_batch = t(['hello', 'hello world'])
    assert plain_batch['input_ids'] == [t.encode('hello'), t.encode('hello world')]
    assert plain_batch['attention_mask'] == [[1] * len(row) for row in plain_batch['input_ids']]
    assert t([])['input_ids'] == []
    batch = t(['', 'abc', 'a'], max_length=2, return_offsets=True)
    assert batch['attention_mask'] == [[], [1, 1], [1]]
    assert [len(row) for row in batch['offset_mapping']] == [0, 2, 1]
    ids, mask = t.encode_batch(['a', ''], return_attention_mask=True)
    assert ids == [t.encode('a'), []] and mask == [[1], []]
    dense = t(['ab', 'cd'], return_tensors='np')
    assert dense['attention_mask'].shape == dense['input_ids'].shape == (2, 2)
    assert dense['attention_mask'].all()
    b = t(['hello', 'hello world'],
          padding='max_length',
          max_length=8,
          pad_to_multiple_of=4,
          return_token_type_ids=True,
          return_attention_mask=True,
          return_offsets=True,
          return_overflowing_tokens=True,
          return_dict=True,
          return_tensors='numpy')
    assert isinstance(b, dict) and b['input_ids'].shape == (2, 8)
    assert b['attention_mask'].shape == (2, 8) and b['token_type_ids'].shape == (2, 8)
    assert b['offset_mapping'].shape == (2, 8, 2)
    raises(ValueError, lambda: t(['hello'], padding='max_length'),
           'padding=max_length without max_length')
    raises(ValueError, lambda: t.encode('hello', return_tensors='bad'), 'invalid return_tensors')
    raises(ValueError, lambda: t(['hello'], padding='bogus'), 'invalid padding strategy')
    neg_mult = lambda: t(['hello'], padding=True, pad_to_multiple_of=-4)
    raises(ValueError, neg_mult, 'non-positive pad_to_multiple_of')
    longest = t(['hello', 'hello world'], padding='longest')
    assert len(longest['input_ids'][0]) == len(longest['input_ids'][1])
    ok('padding(True/longest/max_length), pad_to_multiple_of, return_* flags, return_tensors')

    t_pad = Tokenizer(pad_token_id=300, padding_side='left')
    t_pad.add_special_tokens({'<p>': 300})
    bp = t_pad(['a', 'ab'], padding=True)
    assert bp['input_ids'][0][0] == 300 and bp['attention_mask'][0] == [0, 1]
    ok('custom pad_token_id & padding_side=left')

    pair = t('hello', 'world', return_token_type_ids=True, return_dict=True)
    assert pair['token_type_ids'] == [0] + [1] * 5
    pp_fn = lambda a, b: [1] + a + (([2] + b + [2]) if b else [2])
    t_pp = Tokenizer(VOCAB, post_processor=pp_fn)
    expected = [1] + t.encode('hello') + [2] + t.encode('world') + [2]
    assert t_pp.encode_pair('hello', 'world') == expected
    raises(ValueError, lambda: t_pp.encode('hello', return_offsets=True), 'callable lacks offsets')
    t_pp.post_processor = lambda a, b: a[::-1] + ([2] if b is not None else [])
    assert t_pp.encode('world', max_length=2) == t.encode('world')[::-1][:2]
    assert t_pp.encode_pair('hello', '') == t.encode('hello')[::-1] + [2]
    ok('encode_pair / __call__(text_pair) / callable post_processor')

    flat, foffs = t.encode_batch_flat(['hello', 'hello world'],
                                      add_bos=True,
                                      add_eos=True,
                                      num_threads=1)
    assert flat.dtype == np.int32 and foffs.tolist() == [0, 3, 7]
    ok('encode_batch_flat(add_bos/add_eos/num_threads)')


def test_lookup_decode_chat_export(tmp):
    print('[6] Lookup, decode, chat_template, export')
    t = Tokenizer()
    t.add_special_tokens({'<sp300>': 300})
    assert t.ids_to_pieces(t.pieces_to_ids([b'a', b'b'])) == [b'a', b'b']
    assert isinstance(t.piece_score(b'a'), float)
    assert t.is_special_token_id(0) and t.is_special_token_id(300)
    assert not t.is_special_token_id(3)
    assert set(t.all_special_ids) >= {0, 1, 2, 300}
    raises(KeyError, lambda: t.piece_to_id(b'missing'), 'piece_to_id missing')
    raises(IndexError, lambda: t.decode([99999]), 'decode out-of-range id')
    ok('lookup APIs, properties, error types')

    raw = t.encode('你好')[:2]
    assert t.decode(raw, errors='ignore') == ''
    assert t.decode(raw, errors='replace') == '�'
    raises(UnicodeDecodeError, lambda: t.decode(raw, errors='strict'), 'decode errors=strict')
    assert t.decode_batch([t.encode('a'), t.encode('b')]) == ['a', 'b']
    mixed = [t.encode('中文' * 100), (), np.asarray(t.encode('x'), dtype=np.int64), iter(())]
    assert t.decode_batch(mixed) == ['中文' * 100, '', 'x', '']
    raises(TypeError, lambda: t.decode_batch([[], [None]]), 'invalid token in batch')
    raises(OverflowError, lambda: t.decode_batch([[2**100]]), 'integer overflow in batch')
    bos_ids = t.encode('a', add_bos=True, add_eos=True)
    assert t.decode(bos_ids, False) == '<bos>a<eos>'
    assert t.decode_batch([bos_ids], False) == ['<bos>a<eos>']
    ok('decode(errors=ignore/replace/strict), decode_batch')

    t.chat_template = '{{ messages|tojson }}|{{ add_generation_prompt }}|{{ custom_var }}'
    rendered = t.apply_chat_template([{'role': 'user'}], tokenize=False, custom_var='V')
    assert rendered == '[{"role": "user"}]|False|V'
    fn_tpl = lambda messages, add_generation_prompt, **kw: 'FN'
    assert t.decode(t.apply_chat_template([], chat_template=fn_tpl)) == 'FN'
    bad_mask = lambda: t.apply_chat_template(
        [], chat_template=fn_tpl, return_assistant_tokens_mask=True)
    raises(ValueError, bad_mask, 'mask requires Jinja template')
    ok('apply_chat_template(tokenize=False, callable, template_kwargs, tojson)')

    hf_p = os.path.join(tmp, 'hf.json')
    sp_p = os.path.join(tmp, 'sp.model')
    t.to_hf_tokenizer()
    with patch.dict(sys.modules, {'tokenizers.pre_tokenizers': None}):
        raises(ImportError, t.to_hf_tokenizer, 'HF export requires the ByteLevel pre-tokenizer')
    t.convert_to_hf(hf_p)
    t.convert_to_sentencepiece(sp_p)
    assert t.to_transformers(padding_side='left').padding_side == 'left'
    ok('to_hf_tokenizer / convert_to_hf / convert_to_sentencepiece / to_transformers')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test_drop_dead_option(tmp)
        test_added_token_and_processors()
        test_trainer_params(tmp)
        test_tokenizer_init_and_serialization(tmp)
        test_encode_and_options()
        test_lookup_decode_chat_export(tmp)
    print(f'ALL {len(passed)} PARAMETER GROUPS PASSED!')
