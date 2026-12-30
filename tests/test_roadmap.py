"""Integration checks for BytePiece v0.8.x engineering and LLM pipeline capabilities.
Validates millisecond mmap loading, pickle, per-document HuggingFace export parity,
pair/FIM/chat templates, NFC-aligned char/byte offsets, and split-UTF8 streaming decode.

Blogs:
- https://kexue.fm/archives/9752
"""

import json
import os
import pickle
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import bytepiece
from bytepiece import Tokenizer, AddedToken, TemplateProcessor, FIMProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import write_sample_json, OPEN_EVAL_DIR, SAMPLE_DOCS

print('version:', bytepiece.__version__)
ref_text = '今天天气不错，Hello world! 123 😀\n\n第二行测试'

with tempfile.TemporaryDirectory() as d:
    tok = Tokenizer(str(write_sample_json(Path(d) / 'sample.json')))
    ref_ids = tok.encode(ref_text)

    # ============ Point 1: Engineering & Ecosystem ============
    bpk = os.path.join(d, 'model.bpk')
    tok.save(bpk)
    t0 = time.perf_counter()
    tok_mm = Tokenizer(bpk)
    print(f'[1] mmap load: {(time.perf_counter() - t0) * 1000:.2f} ms')
    assert tok_mm.encode(ref_text) == ref_ids

    tok2 = pickle.loads(pickle.dumps(tok_mm))
    assert tok2.encode(ref_text) == ref_ids
    print('[1] pickle OK, size:', len(pickle.dumps(tok_mm)), 'bytes')

    hf_path = os.path.join(d, 'tokenizer.json')
    tok_mm.convert_to_hf(hf_path)
    hf_tok = tok_mm.to_hf_tokenizer()
    if OPEN_EVAL_DIR.exists():
        with open(OPEN_EVAL_DIR / 'eval_zh.jsonl', encoding='utf-8') as f:
            test_docs = [json.loads(l)['text'] for _, l in zip(range(200), f)]
    else:
        test_docs = SAMPLE_DOCS
    for i, t in enumerate(test_docs):
        a = tok_mm.encode(t)
        b = hf_tok.encode(t, add_special_tokens=False).ids
        assert a == b, f'HF mismatch on doc {i}: {t[:40]!r}'
    print(f'[1] HF export exact match: {len(test_docs)}/{len(test_docs)} docs')
    hf_fast = tok_mm.to_transformers()
    assert hf_fast(ref_text)['input_ids'] == ref_ids
    assert hf_fast.decode(ref_ids, skip_special_tokens=True) == tok_mm.decode(ref_ids)
    print('[1] PreTrainedTokenizerFast adapter OK!')

    # ============ Point 2: Special Tokens & Templates ============
    tok_mm.add_special_tokens([
        AddedToken('<|im_start|>'),
        AddedToken('<|im_end|>'),
        AddedToken('<|strip|>', lstrip=True, rstrip=True),
    ])
    im_s = tok_mm.piece_to_id('<|im_start|>')
    im_e = tok_mm.piece_to_id('<|im_end|>')
    s = '<|im_start|>今天<|im_end|>'
    enc = tok_mm.encode(s)
    assert enc[0] == im_s and enc[-1] == im_e
    assert im_s not in tok_mm.encode(s, split_special_tokens=True)
    strip_ids = [tok_mm.piece_to_id('<|strip|>')]
    assert tok_mm.encode('a  <|strip|>  b') == tok_mm.encode('a') + strip_ids + tok_mm.encode('b')
    try:
        tok_mm.encode(s, allowed_special=set(), disallowed_special='all')
        assert False
    except ValueError:
        pass
    print('[2] special tokens, lstrip/rstrip, allowed/disallowed OK!')

    len_a, len_b = len(tok_mm.encode('你好')), len(tok_mm.encode('世界'))
    pair_tpl = '<bos> $A <eos> <eos> $B:1 <eos>:1'
    tok_mm.post_processor = TemplateProcessor('<bos> $A <eos>', pair_tpl)
    ids_p, tids_p, _ = tok_mm.encode_pair('你好',
                                          '世界',
                                          return_offsets=True,
                                          return_token_type_ids=True)
    exp_tids = [0] * (len_a + 3) + [1] * (len_b + 1)
    assert ids_p[0] == 1 and ids_p[-1] == 2
    assert tids_p == exp_tids, (ids_p, tids_p)
    print('[2] TemplateProcessor pair OK:', ids_p, tids_p)

    tok_mm.post_processor = None
    fim = FIMProcessor().register(tok_mm)
    fim_ids = tok_mm.encode_fim('def add(a, b):\n    ', 'return c', fim_processor=fim)
    assert fim_ids[0] == tok_mm.piece_to_id('<|fim_prefix|>')
    print('[2] FIM OK!')

    chat_tpl = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tok_mm.chat_template = chat_tpl
    msgs = [{'role': 'user', 'content': '你好'}]
    rendered = tok_mm.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    print('[2] chat rendered:', repr(rendered))
    chat_ids = tok_mm.apply_chat_template(msgs, add_generation_prompt=True)
    assert chat_ids[0] == im_s and im_e in chat_ids
    print('[2] Chat Template (Jinja2) OK!')

    tok_mm.save_pretrained(os.path.join(d, 'ckpt'), save_hf=True)
    loaded = Tokenizer.from_pretrained(os.path.join(d, 'ckpt'))
    assert loaded.apply_chat_template(msgs, add_generation_prompt=True) == chat_ids
    del loaded
    print('[1/2] save_pretrained / from_pretrained OK!')

    # ============ Point 3: Offsets, Truncation, Padding, Masks ============
    for text in ['今天abc😀', 'e\u0301 cafe\u0301 ﬁ', '第一行\n\n第二行', ''] + test_docs[:50]:
        ids_o, offs = tok_mm.encode(text, return_offsets=True)
        ids_b, offs_b = tok_mm.encode(text, return_offsets=True, offset_type='byte')
        assert ids_o == ids_b
        pieces = tok_mm.ids_to_pieces(ids_o)
        norm_bytes = unicodedata.normalize('NFC', text).encode()
        pieces_b = [p.encode() if isinstance(p, str) else p for p in pieces]
        for p, (s_b, e_b) in zip(pieces_b, offs_b):
            assert norm_bytes[s_b:e_b] == p, (text, p, s_b, e_b)
        if norm_bytes == text.encode():
            for p, (s_c, e_c) in zip(pieces_b, offs):
                assert p in text[s_c:e_c].encode(), (text, p, s_c, e_c)
            assert b''.join(pieces_b) == text.encode()
    print('[3] char & byte offsets (incl. NFC + 50 docs) OK!')

    long_s = '今天天气真不错呀我们出去玩吧'
    assert len(tok_mm.encode(long_s, truncation=True, max_length=4)) == 4
    tok_mm.truncation_side = 'left'
    full = tok_mm.encode(long_s)
    assert tok_mm.encode(long_s, truncation=True, max_length=4) == full[-4:]
    tok_mm.truncation_side = 'right'
    print('[3] truncation (left/right) OK!')

    pad_texts = ['你好世界', '好', '今天天气真不错呀']
    batch = tok_mm.encode_batch(pad_texts,
                                padding=True,
                                pad_to_multiple_of=8,
                                return_tensors='np',
                                return_attention_mask=True)
    rows, width = batch['input_ids'].shape
    assert rows == 3 and width >= 8 and width % 8 == 0
    for i, t in enumerate(pad_texts):
        n = len(tok_mm.encode(t))
        assert batch['attention_mask'][i].tolist() == [1] * n + [0] * (width - n)
    call_out = tok_mm(['你好', '世界你好啊'],
                      padding=True,
                      truncation=True,
                      max_length=6,
                      return_tensors='np')
    assert call_out['input_ids'].shape[0] == 2
    assert call_out['input_ids'].shape[1] <= 6 and 'attention_mask' in call_out
    call_max = tok_mm(['你好', '世界你好啊'],
                      padding='max_length',
                      truncation=True,
                      max_length=6,
                      return_tensors='np')
    assert call_max['input_ids'].shape == (2, 6)
    long_trunc = tok_mm([long_s, '好'],
                        padding='max_length',
                        truncation=True,
                        max_length=6,
                        return_tensors='np')
    assert long_trunc['input_ids'].shape == (2, 6)
    assert long_trunc['attention_mask'][1].sum() == len(tok_mm.encode('好'))
    del tok_mm
    print('[3] padding, pad_to_multiple_of, attention_mask, __call__ tensors OK!')

    # ============ Point 4: Streaming Decoding ============
    raw_tok = Tokenizer({bytes([i]): 1 for i in range(256)})
    for text in ['你好👋世界 café', '🚀🚀🚀', '纯ASCII文本 abc 123', '汉字🙂混合é̀']:
        byte_ids = raw_tok.encode(text)
        chunks = list(raw_tok.decode_stream(byte_ids))
        assert ''.join(chunks) == text, (text, chunks)
    raw2 = Tokenizer({
        '你'.encode()[:1]: 5,
        '你'.encode()[1:]: 5,
        '好'.encode(): 10,
        **{
            bytes([i]): 1
            for i in range(256)
        },
    })
    ids_split = raw2.encode('你好')
    assert len(ids_split) == 3  # \xe4, \xbd\xa0, 好
    assert ''.join(raw2.decode_stream(ids_split)) == '你好'
    print('[4] streaming decode (single-byte & split-UTF8 tokens) OK!')

print('ALL ROADMAP POINTS 1-4 PASSED!')
