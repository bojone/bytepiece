"""Deterministic stress and fuzz testing for the BytePiece engine and Python pipeline.
Covers random byte vocabularies, sampling losslessness, special-token injection, NFC
offsets, truncation/padding windows, corrupted binary headers, and thread determinism.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/9811
"""

import random
import struct
import unicodedata

from bytepiece import Tokenizer, Trainer, AddedToken, TemplateProcessor

CHAR_POOL = ('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n\r'
             '今天天气不错我们一起去公园散步你好世界机器学习分词器测试压缩率字节'
             '😀😂🤣👍🏽👨‍👩‍👧‍👦🇨🇳'
             'e\u0301a\u0300\u1100\u1161\u11a8ﬁ①１２３٠١٢'
             'αβγδЖЖЮЯمرحبا')


def rand_text(rng, max_len=80):
    return ''.join(rng.choice(CHAR_POOL) for _ in range(rng.randint(0, max_len)))


def rand_bytes(rng, max_len=80):
    return bytes(rng.randint(0, 255) for _ in range(rng.randint(0, max_len)))


def rand_vocab(rng, n=None):
    vocab = {bytes([i]): rng.randint(1, 50) for i in range(256)}
    n = n if n is not None else rng.randint(0, 300)
    for _ in range(n):
        if rng.random() < 0.5:
            p = rand_bytes(rng, rng.randint(1, 12))
        else:
            p = rand_text(rng, rng.randint(1, 6)).encode()
        if p:
            vocab[p] = rng.randint(1, 10000)
    return vocab


def test_byte_and_vocab_fuzz(iters=3000):
    rng = random.Random(20261127)
    for it in range(iters):
        vocab = rand_vocab(rng)
        if it % 3 == 0:
            mixed = {}
            for k, v in vocab.items():
                try:
                    k = k.decode() if rng.random() < 0.5 else k
                except UnicodeDecodeError:
                    pass
                mixed[k] = v
            tok = Tokenizer(mixed)
        else:
            tok = Tokenizer(vocab)

        data = rand_text(rng) if rng.random() < 0.6 else rand_bytes(rng)
        norm = unicodedata.normalize('NFC', data) if isinstance(data, str) else None
        expected_bytes = norm.encode() if norm is not None else data

        ids = tok.encode(data)
        pieces = tok.tokenize(data)
        assert b''.join(pieces) == expected_bytes, f'iter {it}: lossy tokenize'
        assert tok.ids_to_pieces(ids) == pieces
        assert tok.pieces_to_ids(pieces) == ids
        assert tok.encode(data, add_bos=True, add_eos=True) == [1] + ids + [2]

        for alpha in (0.0, 0.3, 1.5):
            s_ids = tok.encode(data, alpha=alpha)
            assert b''.join(tok.ids_to_pieces(s_ids)) == expected_bytes

        if norm is not None:
            assert tok.decode(ids) == norm

        if it % 100 == 0:
            clone = Tokenizer.from_bytes(tok.to_bytes())
            assert clone.encode(data) == ids
            hf = tok.to_hf_tokenizer()
            s = rand_text(rng, 40)
            assert hf.encode(s, add_special_tokens=False).ids == tok.encode(s)
    print(f'PASS A. Byte/vocab/sampling/HF fuzz ({iters} iters)')


def test_special_and_offset_fuzz(iters=3000):
    rng = random.Random(99173)
    specials = [
        AddedToken('<sp_a>', lstrip=True),
        AddedToken('<sp_b>', rstrip=True),
        AddedToken('<sp_c>', lstrip=True, rstrip=True),
        AddedToken('<word>', special=False),
        AddedToken('<|ctrl|>', atomic=False),
        AddedToken('é', lstrip=False),
    ]
    fragments = ['<sp_a>', '<sp_b>', '<sp_c>', '<word>', '<|ctrl|>', '  ', '\n', 'e\u0301', 'é']

    for it in range(iters):
        tok = Tokenizer(rand_vocab(rng, 80))
        chosen = rng.sample(specials, rng.randint(1, len(specials)))
        tok.add_tokens(chosen)

        parts = [rand_text(rng, 20) for _ in range(rng.randint(1, 4))]
        for _ in range(rng.randint(0, 4)):
            parts.insert(rng.randint(0, len(parts)), rng.choice(fragments))
        text = ''.join(parts)
        norm = unicodedata.normalize('NFC', text)
        norm_bytes = norm.encode()

        add_bos, add_eos = rng.random() < 0.5, rng.random() < 0.5
        mode = rng.choice(['default', 'split', 'allow_one', 'disallow_none'])
        kw = {}
        if mode == 'split':
            kw['split_special_tokens'] = True
        elif mode == 'allow_one':
            kw['allowed_special'] = {rng.choice(chosen).content}
        elif mode == 'disallow_none':
            kw['disallowed_special'] = ()

        ids, char_offs = tok.encode(text,
                                    add_bos=add_bos,
                                    add_eos=add_eos,
                                    return_offsets=True,
                                    **kw)
        _, byte_offs = tok.encode(text,
                                  add_bos=add_bos,
                                  add_eos=add_eos,
                                  return_offsets=True,
                                  offset_type='byte',
                                  **kw)
        assert len(ids) == len(char_offs) == len(byte_offs)

        idx0 = 1 if add_bos else 0
        idx1 = len(ids) - (1 if add_eos else 0)
        if add_bos:
            assert ids[0] == 1 and char_offs[0] == (0, 0)
        if add_eos:
            assert ids[-1] == 2 and char_offs[-1] == (0, 0)

        prev_cs, prev_bs = 0, 0
        reconstructed = bytearray()
        for i in range(idx0, idx1):
            tid = ids[i]
            cs, ce = char_offs[i]
            bs, be = byte_offs[i]
            assert 0 <= cs <= ce <= len(text), (text, cs, ce)
            assert 0 <= bs <= be <= len(norm_bytes), (norm_bytes, bs, be)
            assert prev_cs <= ce and prev_bs <= bs
            prev_cs, prev_bs = ce, be
            piece = tok.id_to_piece(tid)
            if isinstance(piece, str):
                assert norm_bytes[bs:be] == piece.encode(), (text, piece, bs, be, norm)
                reconstructed.extend(piece.encode())
            else:
                assert norm_bytes[bs:be] == piece, (text, piece, bs, be)
                reconstructed.extend(piece)

        for skip in (True, False):
            stream_out = ''.join(tok.decode_stream(ids, skip_special_tokens=skip))
            assert stream_out == tok.decode(ids, skip_special_tokens=skip)

        if mode == 'default':
            tok.set_seed(7)
            s_ids = tok.encode(text, alpha=0.5)
            assert ''.join(tok.decode_stream(s_ids)) == tok.decode(s_ids)
    print(f'PASS B. Special-token injection / NFC / offset / streaming fuzz ({iters} iters)')


def test_pipeline_and_mask_fuzz(iters=2000):
    rng = random.Random(777)
    template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
        "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n"
        "{% endgeneration %}{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}{% endfor %}")
    for it in range(iters):
        side_t = rng.choice(['left', 'right'])
        side_p = rng.choice(['left', 'right'])
        tok = Tokenizer(rand_vocab(rng, 40), truncation_side=side_t, padding_side=side_p)
        tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
        if rng.random() < 0.5:
            tok.post_processor = TemplateProcessor('<bos> $A <eos>')

        texts = [rand_text(rng, 40) for _ in range(rng.randint(1, 5))]
        max_len = rng.randint(1, 30)
        stride = rng.randint(0, max_len - 1)
        mult = rng.choice([None, 4, 8])

        out = tok(texts,
                  truncation=True,
                  max_length=max_len,
                  stride=stride,
                  return_overflowing_tokens=True,
                  padding=True,
                  pad_to_multiple_of=mult,
                  return_tensors='np')
        ids_arr, mask_arr, over = out['input_ids'], out['attention_mask'], out['overflowing_tokens']
        longest = min(max_len, max(len(tok.encode(t)) for t in texts))
        expected_len = ((longest + mult - 1) // mult) * mult if mult else longest
        assert ids_arr.shape == mask_arr.shape == (len(texts), expected_len)
        for row_i, ids_row in enumerate(ids_arr):
            valid = ids_row[mask_arr[row_i] == 1].tolist()
            assert len(valid) <= max_len
            full = tok.encode(texts[row_i])
            if len(full) > max_len:
                expected_first = full[-max_len:] if side_t == 'left' else full[:max_len]
                assert valid == expected_first
                step = max_len - stride
                if side_t == 'right':
                    starts = []
                    for s in range(0, len(full), step):
                        starts.append(s)
                        if s + max_len >= len(full):
                            break
                    windows = [full[s:s + max_len] for s in starts]
                else:
                    windows, end = [expected_first], len(full) - step
                    while end > 0:
                        windows.append(full[max(0, end - max_len):end])
                        if end <= max_len:
                            break
                        end -= step
                assert [windows[0]] + over[row_i] == windows

        msgs = []
        for _ in range(rng.randint(1, 4)):
            msgs.append({'role': rng.choice(['system', 'user']), 'content': rand_text(rng, 20)})
            if rng.random() < 0.8:
                msgs.append({'role': 'assistant', 'content': rand_text(rng, 20)})
        rendered = tok.apply_chat_template(msgs, chat_template=template, tokenize=False)
        m_out = tok.apply_chat_template(msgs,
                                        chat_template=template,
                                        return_assistant_tokens_mask=True,
                                        truncation=True,
                                        max_length=max_len)
        m_ids, m_mask = m_out['input_ids'], m_out['assistant_masks']
        assert len(m_ids) == len(m_mask)
        if tok.post_processor:
            if side_t == 'right' and len(m_ids) == max_len:
                assert m_mask[-1] == 0 or max_len == 1
        plain_ids = tok.apply_chat_template(msgs,
                                            chat_template=template,
                                            add_bos=True,
                                            add_eos=True)
        assert plain_ids[0] == 1 and plain_ids[-1] == 2
        assert plain_ids[1:-1] == tok.encode(rendered)
    print(f'PASS C. Truncation/overflow/padding/chat-mask fuzz ({iters} iters)')


def test_corrupted_binary_fuzz(iters=5000):
    rng = random.Random(31337)
    tok = Tokenizer(rand_vocab(rng, 120))
    tok.add_special_tokens(['<a>', AddedToken('<b>', atomic=False)])
    tok.add_tokens(['xyz'])
    good = tok.to_bytes()

    for it in range(iters):
        buf = bytearray(good)
        kind = it % 4
        if kind == 0:
            buf = buf[:rng.randint(0, len(buf))]
        elif kind == 1:
            off = rng.randint(0, 63)
            buf[off] ^= rng.randint(1, 255)
        elif kind == 2:
            offsets = {
                'num_pieces': 16,
                'num_special': 20,
                'trie_size': 24,
                'special_trie_size': 40,
                'blob_size': 48,
            }
            field = rng.choice(list(offsets))
            val = rng.choice([0, 1, 2, 3, 100, 1 << 20, (1 << 32) - 1, (1 << 64) - 1])
            if field in ('num_pieces', 'num_special'):
                struct.pack_into('<I', buf, offsets[field], val & 0xFFFFFFFF)
            else:
                struct.pack_into('<Q', buf, offsets[field], val)
        else:
            for _ in range(rng.randint(1, 8)):
                buf[rng.randint(0, len(buf) - 1)] ^= rng.randint(1, 255)
            try:
                loaded = Tokenizer.from_bytes(bytes(buf))
                assert loaded.vocab_size >= 3
            except ValueError:
                pass
            continue

        try:
            loaded = Tokenizer.from_bytes(bytes(buf))
            assert loaded.vocab_size >= 3
        except ValueError:
            pass
    print(f'PASS D. Corrupted/truncated binary header fuzz ({iters} iters)')


def test_trainer_and_concurrency_determinism():
    rng = random.Random(2024)
    pool = 'abc今天天气123４５６\n 😀'
    corpus = [''.join(rng.choice(pool) for _ in range(120)) for _ in range(250)]
    for order in (1, 3, 6, 7):
        for iso in (False, True):
            for eu in (False, True):
                for direction in ('l2r', 'r2l', 'bi-am', 'bi-gm'):
                    kw = dict(order=order,
                              max_vocab_size=350,
                              min_count=2,
                              isolate_digits=iso,
                              ensure_unicode=eu,
                              direction=direction,
                              special_tokens=['<s1>', AddedToken('<s2>', atomic=False)])
                    t1 = Trainer(**kw).train(corpus, workers=1, batch_size=7, verbose=False)
                    t2 = Trainer(**kw).train(corpus, workers=16, batch_size=31, verbose=False)
                    assert t1.to_bytes() == t2.to_bytes(), (order, iso, eu, direction)

    tok = Tokenizer(rand_vocab(rng, 200))
    tok.add_special_tokens(['<sp_a>', '<sp_b>'])
    texts = ['<sp_a>' + rand_text(rng, 60) + '<sp_b>' for _ in range(500)]
    for alpha in (-1, 0.0, 0.7):
        tok.set_seed(123)
        r1 = tok.encode_batch(texts, alpha=alpha, num_threads=1)
        tok.set_seed(123)
        r2 = tok.encode_batch(texts, alpha=alpha, num_threads=16)
        assert r1 == r2
    print('PASS E. Trainer (order 1..7 x iso x unicode) & batch determinism (1 vs 16 threads)')


if __name__ == '__main__':
    test_byte_and_vocab_fuzz()
    test_special_and_offset_fuzz()
    test_pipeline_and_mask_fuzz()
    test_corrupted_binary_fuzz()
    test_trainer_and_concurrency_determinism()
    print('ALL STRESS & FUZZ TESTS PASSED!')
