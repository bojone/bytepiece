"""Tests for BytePiece special-token design and native SFT assistant masks.
Covers ID collision guards with atomic rollback, actionable batch errors, orthogonal
atomic/special flags, training-time ID reservation, and cached Jinja2 generation blocks.

Blogs:
- https://kexue.fm/archives/9752
"""

import os
import pickle
import struct
import tempfile
import unicodedata
import numpy as np
import sentencepiece as spm

from bytepiece import Tokenizer, Trainer, AddedToken, TemplateProcessor


def make_tok():
    pieces = {bytes([i]): 1 for i in range(256)}
    pieces.update({b'hello': 100, b'world': 100, b'assistant': 50, b'user': 50})
    return Tokenizer(pieces)


def test_id_guards():
    tok = make_tok()
    hello_id = tok.piece_to_id(b'hello')
    before = tok.to_bytes()

    for bad in ({'<evil>': hello_id}, {'<evil>': 1}, {'<a>': 300, '<b>': 300}):
        try:
            tok.add_special_tokens(bad)
            raise AssertionError(f'should reject {bad}')
        except ValueError as e:
            print('  guard:', e)
        assert tok.to_bytes() == before, 'failed registration must not mutate state'

    tok.add_special_tokens({'<pad>': 0})
    assert tok.id_to_piece(0) == '<pad>'

    tok.add_special_tokens({'<old>': 300})
    assert tok.id_to_piece(300) == '<old>'
    tok._set_added_tokens([('<new>', 300, False, False, True, True)])
    assert tok.id_to_piece(300) == '<new>'
    assert tok.encode('<new>') == [300]
    print('PASS 1. ID collision guards & atomic rollback & cache invalidation')


def test_actionable_errors():
    tok = make_tok()
    tok.add_special_tokens(['<a>', '<b>'])
    try:
        tok.encode('hi <b> there', disallowed_special={'<b>'})
        raise AssertionError('should raise')
    except ValueError as e:
        msg = str(e)
        assert "'<b>'" in msg and 'byte offset 3' in msg and 'allowed_special' in msg
        print('  single:', msg)

    # A slow first row lets another worker discover the later error first.
    batch = ['clean'] * 256
    batch[0], batch[1], batch[128] = 'x' * (128 * 1024), 'bad <b> here', 'later <a> here'
    for encode in (tok.encode_batch, tok.tokenize_batch, tok.encode_batch_flat):
        for threads in (1, 4):
            try:
                encode(batch, num_threads=threads, disallowed_special='all')
                raise AssertionError('should raise')
            except ValueError as e:
                assert "'<b>' at batch index 1 (byte offset 4)" in str(e), str(e)
    print('PASS 2. Actionable error with token, byte offset & deterministic batch index')


def test_orthogonal_flags_and_serialization():
    tok = make_tok()
    tok.add_special_tokens(['<ctrl>'])
    tok.add_tokens(['OpenAI o3'])
    tok.add_special_tokens([AddedToken('<|struct|>', atomic=False)])

    ids = tok.encode('<ctrl> OpenAI o3 <|struct|>')
    c_id = tok.piece_to_id('<ctrl>')
    w_id = tok.piece_to_id('OpenAI o3')
    s_id = tok.piece_to_id('<|struct|>')
    assert c_id in ids and w_id in ids and s_id not in ids

    only_word = tok.encode('<ctrl> OpenAI o3', allowed_special={'OpenAI o3'})
    assert w_id in only_word and c_id not in only_word
    try:
        tok.encode('<ctrl>', disallowed_special={'<ctrl>'})
        raise AssertionError('should block <ctrl>')
    except ValueError as e:
        assert "'<ctrl>'" in str(e)
    assert c_id in tok.encode('<ctrl>', disallowed_special={'OpenAI o3'})

    assert tok.decode([c_id, w_id, s_id], skip_special_tokens=True) == 'OpenAI o3'
    assert tok.decode([c_id, w_id, s_id], skip_special_tokens=False) == '<ctrl>OpenAI o3<|struct|>'
    assert '<ctrl>' in tok.special_tokens and '<|struct|>' in tok.special_tokens
    assert 'OpenAI o3' not in tok.special_tokens

    tok.post_processor = TemplateProcessor('<|struct|> $A <ctrl>')
    out = tok('hello', return_token_type_ids=True)
    assert out['input_ids'][0] == s_id and out['input_ids'][-1] == c_id

    for restored in (Tokenizer.from_bytes(tok.to_bytes()), pickle.loads(pickle.dumps(tok))):
        expected = [s_id] + ids + [c_id] if restored.post_processor else ids
        assert restored.encode('<ctrl> OpenAI o3 <|struct|>') == expected
        assert restored.decode([c_id, w_id, s_id]) == 'OpenAI o3'
        assert len(restored.get_added_tokens()) == 3
        assert len(restored.get_special_tokens()) == 2

    raw = bytearray(tok.to_bytes())
    hdr = struct.unpack_from('<8sIIIIQIIQQQ', raw, 0)
    num_pieces, num_special = hdr[3], hdr[4]
    lens_len = (num_pieces * 4 + 7) & ~7
    str_len = (num_pieces * 1 + 7) & ~7
    sc_len = (num_pieces * 8 + 7) & ~7
    blob_len = (hdr[9] + 7) & ~7
    # Version 2 places the string blob immediately after scores, omitting raw counts.
    count_start = 64 + lens_len + str_len + sc_len
    v2 = raw[:count_start] + raw[count_start + sc_len:]
    struct.pack_into('<I', v2, 8, 2)
    restored = Tokenizer.from_bytes(v2)
    assert restored.get_added_tokens() == tok.get_added_tokens()
    assert restored.encode('<ctrl> OpenAI o3 <|struct|>') == ids
    assert restored.piece_count(b'h') == 0
    upgraded = restored.to_bytes()
    assert upgraded == raw[:count_start] + bytes(sc_len) + raw[count_start + sc_len:]

    off_spec = count_start + sc_len + blob_len
    for k in range(num_special):
        raw[off_spec + k * 12 + 10] = 0
    legacy = Tokenizer.from_bytes(bytes(raw))
    assert all(at and sp for _, _, _, _, at, sp in legacy.get_added_tokens())

    with tempfile.TemporaryDirectory() as d:
        tok.save_pretrained(d)
        loaded = Tokenizer.from_pretrained(d)
        assert loaded.encode('<ctrl> OpenAI o3 <|struct|>') == [s_id] + ids + [c_id]

        hf = loaded.to_hf_tokenizer()
        assert hf.decode([c_id, w_id, s_id], skip_special_tokens=True) == 'OpenAI o3'
        assert w_id in hf.encode('OpenAI o3', add_special_tokens=False).ids

        sp_path = os.path.join(d, 'm.model')
        loaded.convert_to_sentencepiece(sp_path)
        sp = spm.SentencePieceProcessor(model_file=sp_path)
        assert sp.piece_to_id('OpenAI▁o3') in sp.encode('OpenAI o3')
        assert s_id not in sp.encode('<|struct|>')
        assert sp.decode([s_id, sp.piece_to_id('hello')]) == 'hello'
        del loaded

    print('PASS 3. Orthogonal atomic x special flags, binary/legacy/pickle/HF/SP roundtrip')


def test_trainer_reservation():
    import random
    rng = random.Random(42)
    rand_chr = lambda: chr(0x4e00 + rng.randint(0, 5000))
    words = sorted({''.join(rand_chr() for _ in range(3)) for _ in range(600)})
    docs = [' '.join(rng.choice(words) for _ in range(15)) for _ in range(500)]
    specials = ['<|im_start|>', '<|im_end|>', AddedToken('<|eot|>', atomic=False)]
    t400, t200 = Trainer(max_vocab_size=[500, 300], special_tokens=specials).train(docs,
                                                                                   workers=4,
                                                                                   verbose=False)
    assert t400.vocab_size == 500 and t200.vocab_size == 300
    for t in (t400, t200):
        assert t.special_tokens['<|im_start|>'] == 3
        assert t.special_tokens['<|im_end|>'] == 4
        assert t.special_tokens['<|eot|>'] == 5
        assert t.encode('<|im_start|>')[0] == 3
        assert 5 not in t.encode('<|eot|>')
        assert t.decode(t.encode('今天天气不错 hello')) == '今天天气不错 hello'

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'model.bpk')
        t400.save(p + '.500')
        t200.save(p + '.300')
        b400, b200 = Tokenizer(p + '.500'), Tokenizer(p + '.300')
        assert b400.vocab_size == 500 and b200.vocab_size == 300
        assert b400.special_tokens == t400.special_tokens
        assert b400.encode(docs[0]) == t400.encode(docs[0])
        del b400, b200

    sparse = Trainer(max_vocab_size=261, special_tokens={'<x>': 4, '<y>': 9})
    tok = sparse.train(['hello'], verbose=False)
    expected = [i for i in range(3, 261) if i not in (4, 9)]
    assert [tok.piece_to_id(bytes([b])) for b in range(256)] == expected
    assert tok.encode('<x><y>') == [4, 9]
    print('PASS 4. Trainer special token ID reservation (exact vocab_size, stable IDs)')


CHATML = ("{% for m in messages %}"
          "<|im_start|>{{ m['role'] }}\n"
          "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n"
          "{% endgeneration %}{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}"
          "{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def test_assistant_masks():
    byte_out = Tokenizer().apply_chat_template(
        [], chat_template='中{% generation %}A{% endgeneration %}',
        return_assistant_tokens_mask=True, offset_type='byte', return_offsets=True, return_dict=True)
    assert byte_out['offset_mapping'][-1] == (3, 4)
    assert byte_out['assistant_masks'] == [0, 0, 0, 1]
    template = 'A{% generation %}e\u0301中{% endgeneration %}End'
    for unit in ('byte', 'char'):
        encoded = Tokenizer().apply_chat_template(
            [], chat_template=template, offset_type=unit, return_tensors='np',
            return_offsets=False, return_assistant_tokens_mask=True)
        assert 'offset_mapping' not in encoded
        assert encoded['assistant_masks'].tolist() == [0] + [1] * 5 + [0] * 3
    empty = Tokenizer({b'ab': 500}).apply_chat_template(
        [], chat_template='a{% generation %}{% endgeneration %}b', return_assistant_tokens_mask=True)
    assert empty['assistant_masks'] == [0]

    tok = make_tok()
    tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
    roles = ['system', 'user', 'assistant', 'user', 'assistant']
    contents = ['You are helpful.', '你好', 'hello world', '再来一次', '今天天气不错']
    msgs = [dict(role=r, content=c) for r, c in zip(roles, contents)]

    plain = tok.apply_chat_template(msgs, chat_template=CHATML, tokenize=False)
    out = tok.apply_chat_template(msgs, chat_template=CHATML, return_assistant_tokens_mask=True)
    ids, mask = out['input_ids'], out['assistant_masks']
    assert ids == tok.encode(plain)
    assert len(ids) == len(mask) == len(out['attention_mask'])

    buf = bytearray()
    for tid, m in zip(ids, mask):
        if m:
            piece = tok.id_to_piece(tid)
            buf.extend(piece.encode() if isinstance(piece, str) else piece)
    reconstructed = buf.decode()
    assert reconstructed == 'hello world<|im_end|>\n今天天气不错<|im_end|>\n', repr(reconstructed)

    tok.post_processor = TemplateProcessor('<bos> $A <eos>')
    out_bos = tok.apply_chat_template(msgs, chat_template=CHATML, return_assistant_tokens_mask=True)
    assert out_bos['input_ids'][0] == 1 and out_bos['input_ids'][-1] == 2
    assert out_bos['assistant_masks'][0] == 0 and out_bos['assistant_masks'][-1] == 0
    assert out_bos['assistant_masks'][1:-1] == mask

    out_np = tok.apply_chat_template(msgs,
                                     chat_template=CHATML,
                                     return_assistant_tokens_mask=True,
                                     max_length=20,
                                     return_tensors='np')
    assert isinstance(out_np['assistant_masks'], np.ndarray)
    assert out_np['assistant_masks'].shape == out_np['input_ids'].shape == (20, )

    try:
        tok.apply_chat_template(msgs,
                                chat_template='{{ messages }}',
                                return_assistant_tokens_mask=True)
        raise AssertionError('should require {% generation %}')
    except ValueError:
        pass

    print('PASS 5. {% generation %} & assistant_masks (BOS/EOS, truncation, tensors)')


def test_unicode_rare_chars():
    corpus = [
        '今天天气还行',
        '今天的天气真好！',
        '这是一家不错的餐厅',
        '这个主意不错，大家都觉得可行。',
    ] * 10
    tok = Trainer(max_vocab_size=1000).train(corpus, workers=4, verbose=False)
    assert tok.decode(tok.encode('今天天气不错')) == '今天天气不错'

    # Rare chars sharing prefixes ('个'/'不'/'一' share E4 B8) + orphan continuation bytes in raw bytes:
    # every learned multi-byte piece must be valid standalone UTF-8 and raw bytes roundtrip losslessly.
    raw_docs = [t.encode() for t in corpus] + [b'\x80\x81abc', '今天天气不错'.encode()] * 5
    tk = Trainer(max_vocab_size=1000, ensure_unicode=True).train(raw_docs, workers=4, verbose=False)
    for i in range(3, tk.vocab_size):
        p = tk.id_to_piece(i)
        if isinstance(p, bytes) and len(p) > 1:
            p.decode('utf-8')
    for b in raw_docs:
        assert b''.join(tk.ids_to_pieces(tk.encode(b))) == b
    for s in corpus[:4]:
        assert tk.decode(tk.encode(s)) == unicodedata.normalize('NFC', s)
    print('PASS 6. ensure_unicode UTF-8 merge gating & lossless raw-byte roundtrip')


def test_pipeline_rows():
    texts = ['', 'e\u0301中', 'hello world' * 3]
    tok = make_tok()
    tok.post_processor = TemplateProcessor('<bos> $A <eos>', '<bos> $A <eos> $B:1 <eos>:1')
    options = dict(return_dict=True,
                   return_offsets=True,
                   return_attention_mask=True,
                   return_token_type_ids=True,
                   return_overflowing_tokens=True,
                   max_length=6,
                   stride=2)
    for side in ('left', 'right'):
        tok.padding_side = tok.truncation_side = side
        batch = tok.encode_batch(iter(texts), padding=True, pad_to_multiple_of=4, **options)
        for i, text in enumerate(texts):
            row = tok.encode(text, **options)
            mask = batch['attention_mask'][i]
            assert len(mask) == 8 and sum(mask) == len(row['input_ids'])
            for field in ('input_ids', 'token_type_ids', 'offset_mapping'):
                values = batch[field][i]
                assert len(values) == len(mask)
                assert [v for v, valid in zip(values, mask) if valid] == row[field]
            assert batch['overflowing_tokens'][i] == row['overflowing_tokens']
            assert tok.encode_pair(text, 'world', **options) == tok(text, 'world', **options)
    print('PASS 7. Single, paired and padded rows agree across truncation directions')


def test_chat_template_cache():
    from jinja2.exceptions import SecurityError
    from bytepiece.pipeline import _compile_chat_template

    tok = make_tok()
    tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
    tok.chat_template = CHATML + '{{ marker }}'
    messages = [dict(role='user', content='hi'), dict(role='assistant', content='hello')]
    for alpha in (-1, 0.2):
        opts = dict(alpha=alpha, return_assistant_tokens_mask=True)
        _compile_chat_template.cache_clear()
        tok.set_seed(123)
        cold = tok.apply_chat_template(messages, marker=1, **opts)
        tok.set_seed(123)
        assert tok.apply_chat_template(messages, marker=1, **opts) == cold
        assert _compile_chat_template.cache_info().hits == 1
        assert tok.apply_chat_template(messages, marker=2, tokenize=False).endswith('2')
        restored = pickle.loads(pickle.dumps(tok))
        restored.set_seed(123)
        assert restored.apply_chat_template(messages, marker=1, **opts) == cold

    tok.chat_template = '{{ marker }}'
    try:
        tok.apply_chat_template([], return_assistant_tokens_mask=True)
        raise AssertionError('generation tag must not leak across templates')
    except ValueError:
        pass
    for _ in range(2):
        messages = []
        try:
            tok.apply_chat_template(messages,
                                    chat_template='{{ messages.append(1) }}',
                                    tokenize=False)
            raise AssertionError('cached sandbox must block mutation')
        except SecurityError:
            assert messages == []
    _compile_chat_template.cache_clear()
    print('PASS 8. Template cache preserves dynamic args, masks, pickle & sandboxing')


if __name__ == '__main__':
    test_id_guards()
    test_actionable_errors()
    test_orthogonal_flags_and_serialization()
    test_trainer_reservation()
    test_assistant_masks()
    test_unicode_rare_chars()
    test_pipeline_rows()
    test_chat_template_cache()
    print('ALL INNOVATION TESTS PASSED!')
