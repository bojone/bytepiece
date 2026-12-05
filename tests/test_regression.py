"""Bit-exact regression anchors guarding against unintended algorithmic drift.
Checks an open-corpus .bpk SHA256 digest and spawn-pool pickling, and, when local WuDao
fixtures are present, verifies pure-C++ training digests and legacy 80k encoding parity.

Blogs:
- https://kexue.fm/archives/9752
"""

import sys
import json
import time
import hashlib
import unicodedata
import multiprocessing as mp
from pathlib import Path

import bytepiece
from bytepiece import Tokenizer, Trainer, _core

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OPEN_50K_BPK, OPEN_EVAL_DIR, MODEL_80K, WUDAO_00000, SAMPLE_DOCS

OPEN_SHA256 = '5f92cdaa3edf0374dd90077c08a66473e1a8847b88ecacc88bce0be65d4671af'
# JSON and .bpk both score via libm log (math.log / std::log), exact across Python/NumPy versions.
LEGACY_SHA256 = '4798bd61ad2d635af38005942c22c066e48d15791b96d0065de0387b550657b5'
# WuDao 10k anchors (order=6, max_vocab_size=50000, min_count=32; classic 2-pass vs calibrated BOW/EOW):
# pure-C++ piece:count digests and .bpk digests lock unified halving pruning + float64 scores (libm log).
TRAIN_CLASSIC_SHA256 = {
    True: '010f7c920c88b7e2f80b9b1265cf1d7647478cb1438aaaf286ecf1b47de67a51',
    False: '8735e9ff9f678b6ac7bd477fce386e84607c97fcd2878e85072971506a38cce3',
}
TRAIN_CALIBRATED_SHA256 = {
    True: '4ecd56b2424a233b35f9078c0f7eed689dd58fef23bb709e1a178bc88774b30c',
    False: '09056694780a7aec1515e4f3424db2530c13966e8c6265138562ccd26d374821',
}
TRAIN_CLASSIC_BPK_SHA256 = {
    True: '695eadbd05c8f0449569359dd7dfcdd8c2d6fe120614c12f835f621cf082180b',
    False: '7cb202b96425fc4673bb03032f1790d8026c98cdc22efd393e899a601409a821',
}
TRAIN_CALIBRATED_BPK_SHA256 = {
    True: 'b2d0cd8fca0d96c93c3b4200523ff15afaed1b202b0d2bfa0fd403b2f91b3aad',
    False: '23aeb17dadd45184f27600323892885c40e4c33741bf51945afe504a7e5c4faa',
}


def worker_encode(tok, text):
    return tok.encode(text)


def digest_docs(tok, docs):
    h = hashlib.sha256()
    for t in docs:
        h.update(b','.join(str(i).encode() for i in tok.encode(t)) + b';')
    return h.hexdigest()


def digest_pieces(pieces):
    h = hashlib.sha256()
    for p, c in sorted(pieces.items()):
        h.update(p + b':' + str(c).encode() + b';')
    return h.hexdigest()


if __name__ == '__main__':
    assert bytepiece.__version__ == '0.9.1'
    ran = 0

    if OPEN_50K_BPK.exists() and OPEN_EVAL_DIR.exists():
        tok = Tokenizer(str(OPEN_50K_BPK))  # exact float64 scores, independent of NumPy version
        docs = []
        for d in ('zh', 'en', 'code'):
            with open(OPEN_EVAL_DIR / f'eval_{d}.jsonl', encoding='utf-8') as f:
                docs += [json.loads(l)['text'] for _, l in zip(range(500), f)]
        digest = digest_docs(tok, docs)
        print(f'[open] 1500 open ZH/EN/Code docs SHA256: {digest}')
        assert digest == OPEN_SHA256, 'open-corpus regression hash mismatch!'
        ctx = mp.get_context('spawn')
        with ctx.Pool(2) as pool:
            actual = pool.starmap(worker_encode, [(tok, t) for t in docs[:100]])
            assert actual == [tok.encode(t) for t in docs[:100]]
        print('[open] Multiprocessing spawn + pickle OK!')
        ran += 1
    else:
        print('[skip] open anchor cache missing (run docs/run_benchmark.py to regenerate)')

    if MODEL_80K.exists() and WUDAO_00000.exists():
        tok = Tokenizer(str(MODEL_80K))
        with open(WUDAO_00000, encoding='utf-8') as f:
            texts = [json.loads(l)['content'] for _, l in zip(range(10000), f)]
        edge = [
            '', '\n', '\n\nabc\n', 'abc\n\ndef\n\n', '今天天气不错', 'Hello, world! 123 ﬁｶﾞ 😀\x00',
            'e\u0301', 'a' * 5000
        ]
        digest = digest_docs(tok, edge + texts)
        print(f'[legacy] 10008 WuDao docs SHA256: {digest}')
        assert digest == LEGACY_SHA256, f'legacy-vocab inference hash mismatch: {digest}'

        nb = sum(len(t.encode()) for t in texts)
        t0 = time.perf_counter()
        for t in texts:
            tok.encode(t)
        speed = nb / (time.perf_counter() - t0) / 1e6
        print(f'[legacy] Single-thread encode speed: {speed:.2f} MB/s')

        train_tables = ((False, TRAIN_CLASSIC_SHA256, TRAIN_CLASSIC_BPK_SHA256),
                        (True, TRAIN_CALIBRATED_SHA256, TRAIN_CALIBRATED_BPK_SHA256))
        for bc, table, bpk_table in train_tables:
            for eu, expected in table.items():
                kw = dict(order=6, min_count=32, ensure_unicode=eu, boundary_calibration=bc)
                raw = _core.train(texts, [50000], workers=32, **kw)[0]
                digest = digest_pieces(dict(raw))
                assert digest == expected, f'training hash mismatch (bc={bc}, eu={eu}): {digest}'
                bpk_digest = hashlib.sha256(Tokenizer(dict(raw)).to_bytes()).hexdigest()
                expected_bpk = bpk_table[eu]
                assert bpk_digest == expected_bpk, f'bpk mismatch (bc={bc}, eu={eu}): {bpk_digest}'
                print(f'[legacy] Train 10k (bc={bc}, eu={eu}): {len(raw)} pieces OK')
                sub = texts[:1000]
                sub_raw = _core.train(sub, [5000], workers=4, **kw)[0]
                tok = Trainer(max_vocab_size=5000, **kw).train(sub, workers=4, verbose=False)
                assert tok.to_bytes() == Tokenizer(dict(sub_raw)).to_bytes()
                tok_sp = Trainer(max_vocab_size=5000, special_tokens=['<x>'], **kw)
                tok_sp = tok_sp.train(sub, workers=4, verbose=False)
                assert tok_sp.vocab_size <= 5000 and tok_sp.special_tokens['<x>'] == 3
        ran += 1
    else:
        print('[skip] legacy WuDao corpus/model not present')

    if not ran:
        tok = Trainer(max_vocab_size=500, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
        print('[fallback] Offline mini-train roundtrip OK!')
    print('ALL REGRESSION CHECKS PASSED!')
