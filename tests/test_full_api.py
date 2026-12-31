"""End-to-end API coverage for BytePiece training, tokenization, and ecosystem export.
Tests module helpers, multi-size trainers, JSON/binary/mmap serialization, pickle,
multithreaded batching, offsets, truncation/padding, FIM, chat templates, and converters.

Blogs:
- https://kexue.fm/archives/9752
"""

import json
import math
import mmap
import os
import pickle
import random
import sys
import tempfile
import unicodedata
from pathlib import Path
import numpy as np

import bytepiece
from bytepiece import (Trainer, Tokenizer, AddedToken, TemplateProcessor, FIMProcessor,
                       IncrementalDecoder)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import write_sample_json

passed = []


def ok(name):
    passed.append(name)
    print(f"  PASS {name}")


def test_module_and_helpers():
    assert isinstance(bytepiece.__version__, str)
    ok("__version__")

    at = AddedToken("<s>", lstrip=True, rstrip=True)
    assert str(at) == "<s>" and at.special and at.lstrip and at.rstrip
    ok("AddedToken")

    fim_psm = FIMProcessor(format="psm")
    assert fim_psm.build("P", "S", "M") == "<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>M"
    fim_spm = FIMProcessor(format="spm")
    assert fim_spm.build("P", "S") == "<|fim_prefix|><|fim_suffix|>S<|fim_middle|>P"
    ok("FIMProcessor (psm / spm / build)")

    tp = TemplateProcessor("<bos> $A <eos>", "<bos> $A <eos> $B:1 <eos>:1")
    assert tp.num_added_tokens(False) == 2
    assert tp.num_added_tokens(True) == 3
    ok("TemplateProcessor (num_added_tokens)")


def test_trainer_and_save(tmp):
    docs = ["今天天气不错，我们一起去公园散步。今天天气真好！"] * 30
    t400, t200 = Trainer(max_vocab_size=[400, 200]).train(docs, workers=4, verbose=False)
    assert t400.vocab_size > t200.vocab_size
    for s, tok in ((400, t400), (200, t200)):
        p = os.path.join(tmp, f"multi.{s}.bpk")
        tok.save(p)
        assert Tokenizer(p).to_bytes() == tok.to_bytes()
        jp = os.path.join(tmp, f"multi.{s}.json")
        tok.save(jp)
        assert Tokenizer(jp).to_bytes() == tok.to_bytes()
        jp2 = os.path.join(tmp, f"multi.{s}.from_bpk.json")
        Tokenizer(p).save(jp2)
        assert open(jp2, encoding="utf-8").read() == open(jp, encoding="utf-8").read()
    ok("Trainer.train (multi-vocab -> list[Tokenizer]) & Tokenizer.save (.bpk/.json)")

    t_single = Trainer(max_vocab_size=300).train(docs, workers=1, verbose=False)
    bpk_path = os.path.join(tmp, "single.bpk")
    t_single.save(bpk_path)
    with open(bpk_path, "rb") as f:
        assert f.read(8) == b"BPC20002"
    t_bpk = Tokenizer(bpk_path)
    t_nommap = Tokenizer(bpk_path, mmap=False)
    assert t_bpk.encode("今天天气不错") == t_nommap.encode("今天天气不错") == t_single.encode("今天天气不错")
    ok("Tokenizer.save (.bpk binary) + Tokenizer(mmap=True/False)")

    for iso in (0, 1, 2, "inf"):
        for eu in (True, False):
            tk = Trainer(max_vocab_size=280, isolate_digits=iso,
                         ensure_unicode=eu).train(["abc123中文１２３"] * 10, workers=2, verbose=False)
            assert tk.decode(tk.encode("abc123中文")) == "abc123中文"
            if iso:
                for i in range(3, tk.vocab_size):
                    p = tk.id_to_piece(i)
                    digits = [48 <= b <= 57 for b in p]
                    assert not any(digits) or (all(digits) and (iso == "inf" or len(p) <= iso))
    ok("Trainer (isolate_digits=0/1/2/'inf' x ensure_unicode combinations)")

    try:
        Trainer().train((x for x in docs), verbose=False)
        raise AssertionError("generator should fail")
    except TypeError:
        pass
    try:
        Trainer(max_piece_length=0)
        raise AssertionError("max_piece_length=0 should fail")
    except ValueError:
        pass
    ok("Trainer error checks")

    freq = {"你好": 100, "世界": 80, "hello": 50}
    tc1 = Tokenizer(freq, drop_dead=True)
    tc2 = Tokenizer({k.encode(): v for k, v in freq.items()}, drop_dead=True)
    assert tc1.to_bytes() == tc2.to_bytes()
    assert tc1.decode(tc1.encode("你好世界hello")) == "你好世界hello"
    ok("Tokenizer(drop_dead=True) (str & bytes keys)")


def test_tokenizer_loading_and_serialization(tmp):
    model_path = str(write_sample_json(Path(tmp) / "sample.json"))
    text = "今天天气不错，Hello world! 123 😀\n\n第二行测试"

    with open(model_path, encoding="utf-8") as f:
        tok_file = Tokenizer(f)
    tok_path = Tokenizer(model_path)
    assert tok_file.encode(text) == tok_path.encode(text)
    ok("Tokenizer(file-like & JSON path)")

    with open(model_path, encoding="utf-8") as f:
        raw_dict = json.load(f)
    tok_dict = Tokenizer(raw_dict)
    count_dict = {tok_path.id_to_piece(i): 1 for i in range(3, min(500, tok_path.vocab_size))}
    tok_counts = Tokenizer(count_dict)
    assert tok_dict.encode(text) == tok_path.encode(text)
    assert tok_counts.vocab_size == len(count_dict) + 3
    ok("Tokenizer(dumped JSON dict & {bytes: count} dict)")

    bpk = os.path.join(tmp, "m.bpk")
    tok_path.save(bpk)
    tok_mm = Tokenizer.load_mmap(bpk)
    with open(bpk, "rb") as f:
        raw_bpk = f.read()
    tok_bytes = Tokenizer.from_bytes(raw_bpk)
    tok_ba = Tokenizer.from_bytes(bytearray(raw_bpk))
    for t in (tok_mm, tok_bytes, tok_ba):
        assert t.encode(text) == tok_path.encode(text)
        assert t.to_bytes() == raw_bpk
    with open(bpk, 'rb') as f:
        mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    mapped = Tokenizer.from_bytes(mapping)
    try:
        mapping.close()
        raise AssertionError('the model must retain the exported buffer')
    except BufferError:
        assert mapped.encode(text) == tok_bytes.encode(text)
    del mapped
    mapping.close()
    ok("save / load_mmap / from_bytes (bytes, bytearray & mmap lifetime)")

    tok_cp = pickle.loads(pickle.dumps(tok_mm))
    assert tok_cp.encode(text) == tok_path.encode(text)
    ok("__reduce__ (pickle)")

    assert tok_path.vocab_size == len(raw_dict) + 3
    pieces = tok_path.tokenize("今天天气")
    p = pieces[0]
    tid = tok_path.piece_to_id(p)
    assert tok_path.id_to_piece(tid) == p
    assert isinstance(tok_path.piece_score(p), float)
    assert tok_path.piece_count(p) > 0 and tok_mm.piece_count(p) == tok_path.piece_count(p)
    assert tok_path.id_to_piece(0) == "<pad>"
    assert tok_path.id_to_piece(1) == "<bos>"
    assert tok_path.id_to_piece(2) == "<eos>"
    ids = tok_path.pieces_to_ids(pieces)
    assert tok_path.ids_to_pieces(ids) == pieces
    assert tok_path.is_special_token_id(0) and tok_path.is_special_token_id(2)
    assert not tok_path.is_special_token_id(tid)
    ok("vocab_size / piece_to_id / id_to_piece / piece_score / pieces_to_ids / "
       "ids_to_pieces / is_special_token_id")

    return tok_path, text


def test_tokenizer_encode_and_batch(tok, text):
    ids = tok.encode(text)
    assert tok.decode(ids) == unicodedata.normalize("NFC", text)
    assert tok.encode(text, add_bos=True, add_eos=True) == [1] + ids + [2]
    assert list(tok.encode(text, iter=True)) == ids
    assert list(tok.tokenize("今天天气", iter=True)) == tok.tokenize("今天天气")
    ok("encode / decode / tokenize (bos/eos/iter)")

    tok.set_seed(42)
    r1 = tok.encode("今天天气真不错，我们出去散步吧", alpha=0.5)
    tok.set_seed(42)
    r2 = tok.encode("今天天气真不错，我们出去散步吧", alpha=0.5)
    assert r1 == r2
    tok.set_seed(None)
    ok("set_seed + sampling reproducibility")

    texts = ["你好世界", "好", "今天天气真不错呀我们出去玩吧", ""]
    batch = tok.encode_batch(texts, num_threads=4)
    assert batch == [tok.encode(t) for t in texts]
    b_toks = tok.tokenize_batch(texts, num_threads=4)
    assert b_toks == [tok.tokenize(t) for t in texts]
    b_toks_off = tok.tokenize_batch(texts[:2], return_offsets=True)
    assert b_toks_off[0] == [tok.tokenize(t) for t in texts[:2]]
    assert len(b_toks_off[1][0]) == len(b_toks_off[0][0])
    ok("encode_batch / tokenize_batch (with offsets)")

    flat_ids, flat_offs = tok.encode_batch_flat(texts, add_bos=True, add_eos=True, num_threads=4)
    assert flat_ids.dtype == np.int32 and flat_offs.dtype == np.int64
    first_ids = tok.encode(texts[0], add_bos=True, add_eos=True)
    empty, starts = tok.encode_batch_flat([])
    assert empty.size == 0 and starts.tolist() == [0]
    docs = [b'', b'\x00' * 32768, b'', b'abc'] * 10
    expected = tok.encode_batch(docs, num_threads=1)
    for nt in (1, 4):
        flat, bounds = tok.encode_batch_flat(docs, num_threads=nt)
        assert bounds.tolist() == np.cumsum([0] + list(map(len, expected))).tolist()
        assert flat.tolist() == [i for row in expected for i in row]
    assert flat_ids[flat_offs[0]:flat_offs[1]].tolist() == first_ids
    ok("encode_batch_flat")

    dec_b = tok.decode_batch(batch)
    assert dec_b == [tok.decode(x) for x in batch]
    assert tok.decode([1] + batch[0] + [2], skip_special_tokens=False).startswith("<bos>")
    assert tok.decode_batch([[1] + batch[0]], skip_special_tokens=False)[0].startswith("<bos>")
    ok("decode / decode_batch (skip_special_tokens=True/False)")

    s0 = tok.decode(first_ids, skip_special_tokens=False)
    assert tok.decode(flat_ids[flat_offs[0]:flat_offs[1]], skip_special_tokens=False) == s0
    for dt in (np.int32, np.int64, np.uint32, np.uint64):
        arr = np.asarray(first_ids, dtype=dt)
        assert tok.decode(arr, skip_special_tokens=False) == s0
        assert tok.decode(arr[::2],
                          skip_special_tokens=False) == tok.decode(first_ids[::2],
                                                                   skip_special_tokens=False)
    assert tok.decode_batch([np.asarray(x, dtype=np.int32) for x in batch]) == dec_b
    for bad_arr in (np.array([-1], dtype=np.int32), np.array([1 << 63], dtype=np.uint64)):
        try:
            tok.decode(bad_arr)
            raise AssertionError(f"invalid id {bad_arr} should raise IndexError")
        except IndexError:
            pass
    ok("decode buffer fast path (NumPy int32/int64/uint32/uint64, slices, errors)")

    ids_c, _ = tok.encode("今天abc😀", return_offsets=True)
    ids_b, _ = tok.encode("今天abc😀", return_offsets=True, offset_type="byte")
    assert ids_c == ids_b
    b_ids, b_offs = tok.encode_batch(["今天abc", "😀好"], return_offsets=True)
    assert b_ids[0] == tok.encode("今天abc")
    assert len(b_offs[0]) == len(b_ids[0])
    byte_tok = Tokenizer({bytes([i]): 1 for i in range(256)})
    long_cluster = "a" + "\u0316" * 32 + "\u0301Z"
    _, spans = byte_tok.encode(long_cluster, return_offsets=True)
    assert spans == [(0, 34)] * 66 + [(34, 35)]
    assert byte_tok.encode_batch([long_cluster], return_offsets=True)[1] == [spans]
    reordered = "a" + "\u0316" * 32 + "\u0f73Z"
    assert byte_tok.encode(reordered, return_offsets=True)[1] == (
        [(0, 1)] + [(1, 34)] * 70 + [(34, 35)])
    assert byte_tok.encode("\u1100\u1161\u11a8Z", return_offsets=True)[1] == [(0, 3)] * 3 + [(3, 4)]
    ok("encode / encode_batch return_offsets (char & byte)")

    mixed_off = ['今天abc😀', 'café é', 'ascii only', '', '今天'.encode('utf-8'), b'a\x80\x81\xffb']
    for ot in ('char', 'byte'):
        for sample in mixed_off:
            ref = tok._encode_with_options(sample, return_offsets=True, offset_type=ot)
            assert tok.encode(sample, return_offsets=True, offset_type=ot) == ref
        exp = [tok.encode(x, return_offsets=True, offset_type=ot) for x in mixed_off]
        got_ids, got_offs = tok.encode_batch((x for x in mixed_off),
                                             return_offsets=True,
                                             offset_type=ot)
        assert got_ids == [e[0] for e in exp] and got_offs == [e[1] for e in exp]
    ok("offsets fast path & non-NFC/bytes generator fallback parity")

    long_s = "今天天气真不错呀我们一起去公园散步聊天吧"
    full = tok.encode(long_s)
    assert tok.encode(long_s, truncation=True, max_length=5) == full[:5]
    assert tok.encode(long_s, max_length=5) == full[:5]
    tok.truncation_side = "left"
    assert tok.encode(long_s, truncation=True, max_length=5) == full[-5:]
    tok.truncation_side = "right"

    w_ids, w_over = tok.encode(long_s,
                               truncation=True,
                               max_length=6,
                               stride=2,
                               return_overflowing_tokens=True)
    assert w_ids == full[:6] and len(w_over) >= 1
    assert w_over[0] == full[4:10]
    bw = tok.encode_batch([long_s, "好"],
                          truncation=True,
                          max_length=6,
                          stride=2,
                          padding=True,
                          return_overflowing_tokens=True,
                          return_dict=True)
    assert bw["input_ids"][0] == full[:6]
    assert bw["overflowing_tokens"][0][0] == full[4:10]
    assert bw["overflowing_tokens"][1] == []
    ok("truncation (left/right/direct max_length) + overflow windows (single & batch)")

    tok.padding_side = "left"
    left_pad = tok.encode_batch(["你好世界", "好"], padding=True, return_dict=True, return_tensors="np")
    assert left_pad["input_ids"][1, 0] == 0 and left_pad["attention_mask"][1, 0] == 0
    tok.padding_side = "right"
    max_pad = tok.encode_batch(["好", "你好"],
                               padding="max_length",
                               max_length=5,
                               pad_to_multiple_of=8,
                               return_dict=True)
    assert len(max_pad["input_ids"][0]) == 8
    ok("padding (left/right / max_length / pad_to_multiple_of)")

    d1 = tok.encode("你好", return_dict=True, return_token_type_ids=True)
    n1 = len(d1["input_ids"])
    assert d1["input_ids"] == tok.encode("你好") and d1["token_type_ids"] == [0] * n1
    t1 = tok.encode("你好", return_tensors="np", return_attention_mask=True)
    assert isinstance(t1["input_ids"], np.ndarray) and t1["attention_mask"].tolist() == [1] * n1
    ok("encode return_dict / return_token_type_ids / return_tensors / return_attention_mask")

    assert tok("你好") == tok.encode("你好")
    c1 = tok("你好", return_dict=True)
    assert c1["input_ids"] == tok.encode("你好")
    assert c1["attention_mask"] == [1] * len(c1["input_ids"])
    c2 = tok(["你好", "世界你好啊"], padding=True, truncation=True, max_length=4, return_tensors="np")
    assert c2["input_ids"].shape[0] == 2
    ok("Tokenizer.__call__ (plain / dict / batch)")


def test_special_templates_and_export(tok, tmp):
    tok.add_special_tokens("<|single|>")
    n = tok.add_special_tokens([AddedToken("<|im_start|>"), AddedToken("<|im_end|>")])
    assert n == 2
    tok.add_special_tokens({"<|explicit|>": tok.vocab_size + 10})
    st = tok.special_tokens
    assert st["<pad>"] == 0 and "<|im_start|>" in st and "<|explicit|>" in st
    exp_id = tok.piece_to_id("<|explicit|>")
    assert exp_id in tok.all_special_ids
    assert ("<|explicit|>", exp_id, False, False) in tok.get_special_tokens()
    s = "<|im_start|>你好<|im_end|>"
    assert tok.encode(s)[0] == st["<|im_start|>"]
    assert st["<|im_start|>"] not in tok.encode(s, split_special_tokens=True)
    assert tok.encode(s, allowed_special={"<|im_start|>"})[0] == st["<|im_start|>"]
    try:
        tok.encode(s, allowed_special=set(), disallowed_special="all")
        raise AssertionError("should fail")
    except ValueError:
        pass
    ok("add_special_tokens (str/list/AddedToken/dict) + special_tokens / all_special_ids / "
       "get_special_tokens / matching controls")

    pair_tpl = "<bos> $A <eos> <eos> $B:1 <eos>:1"
    tok.post_processor = TemplateProcessor("<bos> $A <eos>", pair_tpl)
    p_ids, p_types, _ = tok.encode_pair("你好", "世界", return_token_type_ids=True, return_offsets=True)
    assert p_ids[0] == 1 and p_ids[-1] == 2 and 1 in p_types
    ok("encode_pair + TemplateProcessor")

    tok.post_processor = None
    fim = FIMProcessor().register(tok)
    assert tok.encode_fim("P", "S", "M", fim_processor=fim)[0] == tok.piece_to_id("<|fim_prefix|>")
    spm = FIMProcessor(format="spm").register(tok)
    assert tok.piece_to_id("<|fim_suffix|>") in tok.encode_fim("P", "S", fim_processor=spm)
    ok("encode_fim (psm / spm)")

    tok.chat_template = "{% for m in messages %}<|im_start|>{{ m['content'] }}<|im_end|>{% endfor %}"
    msgs = [{"role": "user", "content": "你好"}]
    r_jinja = tok.apply_chat_template(msgs, tokenize=False)
    assert r_jinja == "<|im_start|>你好<|im_end|>"
    assert tok.apply_chat_template(msgs)[0] == tok.piece_to_id("<|im_start|>")
    r_call = tok.apply_chat_template(msgs,
                                     chat_template=lambda ms, **kw: "X" + ms[0]["content"],
                                     tokenize=False)
    assert r_call == "X你好"
    ok("apply_chat_template (Jinja2 & callable)")

    dec = tok.stream_decoder(skip_special_tokens=False)
    assert isinstance(dec, IncrementalDecoder)
    raw = Tokenizer({bytes([i]): 1 for i in range(256)})
    raw_dec = raw.stream_decoder(skip_special_tokens=False)
    parts = [raw_dec.decode(i) for i in raw.encode("你好👋")]
    tail = raw_dec.flush()
    assert "".join(parts) + tail == "你好👋"
    raw_dec.reset()
    assert raw_dec.flush() == ""
    partial_ids = raw.encode("你好")[:-1]
    assert "".join(raw.decode_stream(partial_ids, flush=False)) == "你"
    flushed = "".join(raw.decode_stream(partial_ids, flush=True))
    assert flushed.startswith("你") and len(flushed) == 2
    assert "".join(raw.decode_stream(partial_ids, flush=True, errors="ignore")) == "你"
    dec.reset()
    ok("stream_decoder / IncrementalDecoder (decode/flush/reset/special) + "
       "decode_stream (flush=True/False)")

    ckpt = os.path.join(tmp, "ckpt_full")
    tok.save_pretrained(ckpt, save_hf=True)
    assert os.path.exists(os.path.join(ckpt, "tokenizer.json"))
    loaded = Tokenizer.from_pretrained(ckpt)
    assert loaded.apply_chat_template(msgs) == tok.apply_chat_template(msgs)
    assert loaded.encode(s) == tok.encode(s)
    ok("save_pretrained / from_pretrained (with HF export)")

    hf_tok = tok.to_hf_tokenizer()
    assert hf_tok.encode("今天天气不错", add_special_tokens=False).ids == tok.encode("今天天气不错")
    hf_fast = tok.to_transformers()
    assert hf_fast("今天天气不错")["input_ids"] == tok.encode("今天天气不错")
    ok("to_hf_tokenizer / convert_to_hf / to_transformers")

    sp_path = os.path.join(tmp, "conv.model")
    tok.convert_to_sentencepiece(sp_path)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(sp_path)
    s_zh = "今天天气不错"
    assert sp.decode(sp.encode(s_zh)) == tok.decode(tok.encode(s_zh))
    for i in range(3, tok.vocab_size):
        if tok.is_special_token_id(i):
            continue
        p = tok.id_to_piece(i)
        if not p:
            continue
        try:
            sp_str = p.decode("utf-8").replace(" ", "▁")
        except UnicodeDecodeError:
            continue
        if "\x00" not in sp_str:
            assert sp.piece_to_id(sp_str) == i
    ok("convert_to_sentencepiece (with added special tokens)")


def test_cross_line_chunks():
    vocab = {
        b'\n    ': 1000,
        b'x': 100,
        b'y': 100,
        b'xx': 90,
        b'xxx': 80,
        b'xy': 70,
        b'\n\n': 500,
        '今天'.encode(): 300,
        '今天天'.encode(): 200,
        '天天'.encode(): 250,
        **{
            bytes([i]): 1
            for i in range(256)
        }
    }
    tok = Tokenizer(vocab)
    assert b'\n    ' in tok.ids_to_pieces(tok.encode('x\n    y'))

    logp = {
        p: tok.piece_score(p)
        for i in range(3, tok.vocab_size)
        if not tok.is_special_token_id(i) and (p := tok.id_to_piece(i))
    }
    maxlen = max(map(len, logp))

    def unbounded_viterbi(data):
        dp = [-math.inf] * (len(data) + 1)
        best = [b''] * (len(data) + 1)
        dp[0] = 0.0
        for s in range(len(data)):
            for e in range(s + 1, min(len(data), s + maxlen) + 1):
                sc = logp.get(data[s:e])
                if sc is not None and dp[s] + sc > dp[e]:
                    dp[e] = dp[s] + sc
                    best[e] = data[s:e]
        out, e = [], len(data)
        while e > 0:
            out.append(best[e])
            e -= len(best[e])
        return out[::-1]

    rng = random.Random(42)
    texts = [
        'x' * 8190 + '\n    ' + 'y' * 5000,
        '今天' * 6000,
        '\n' * 10000,
        ''.join(rng.choice(['x', 'y', 'xx', '\n    ', '今天', '天天']) for _ in range(6000)),
    ]
    for text in texts:
        data = text.encode()
        pieces = tok.ids_to_pieces(tok.encode(text))
        assert pieces == unbounded_viterbi(data)
        offsets = tok.encode(text, return_offsets=True, offset_type='byte',
                             return_dict=True)['offset_mapping']
        assert b''.join(data[s:e] for s, e in offsets) == data

    long_docs = [texts[0], texts[3]]
    tok.set_seed(7)
    s1 = tok.encode_batch(long_docs, alpha=0.2, num_threads=1)
    tok.set_seed(7)
    s4 = tok.encode_batch(long_docs, alpha=0.2, num_threads=4)
    assert s1 == s4
    assert all(tok.decode(ids) == doc for ids, doc in zip(s1, long_docs))

    huge_piece = '超长'.encode() * 150  # 900 bytes > 255: falls back to int32 node backpointers
    base = {bytes([i]): 1 for i in range(256)}
    htok = Tokenizer({huge_piece: 1000, '超长': 50, '尾': 50, **base})
    hids = htok.encode(huge_piece.decode() * 3 + '尾')
    assert htok.ids_to_pieces(hids) == [huge_piece] * 3 + ['尾'.encode()]
    assert htok.decode(hids) == huge_piece.decode() * 3 + '尾'
    ok('cross-line tokens, ring-buffer full-length Viterbi & >255B piece fallback')


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print("[Group 1] Module & helpers")
        test_module_and_helpers()
        test_cross_line_chunks()
        print("[Group 2] Trainer & save")
        test_trainer_and_save(tmp)
        print("[Group 3] Tokenizer loading & lookup")
        tok, text = test_tokenizer_loading_and_serialization(tmp)
        print("[Group 4] Encode / batch / offsets / truncation / padding")
        test_tokenizer_encode_and_batch(tok, text)
        print("[Group 5] Special tokens / templates / streaming / export")
        test_special_templates_and_export(tok, tmp)
    print(f"\nALL {len(passed)} API GROUPS PASSED!")
