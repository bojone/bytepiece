"""Bit-exact regression anchors guarding against unintended algorithmic drift.
Checks an open-corpus .bpk SHA256 digest and spawn-pool pickling, and, when local WuDao
fixtures are present, verifies v0.8.1 training digests and legacy 80k encoding parity.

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
from bytepiece import Tokenizer, Trainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OPEN_50K_BPK, OPEN_EVAL_DIR, MODEL_80K, WUDAO_00000, SAMPLE_DOCS

OPEN_SHA256 = '5178e0d686984fdd248e450acb6fe28bcee24b2b5d8b8032febab002a470df7a'
LEGACY_SHA256 = '477be14c4e1a2a3667114096750f66b4cea1ac601696ec2d8bb4c99962b8ea98'
# WuDao 10k training anchors (order=6, max_vocab_size=50000, min_count=32):
# eu=True reflects v0.8.1's -1000 missing-N-gram fix (no dead-path loss); eu=False is unchanged from v0.6.3.
TRAIN_EU_TRUE_SHA256 = '92e442bdfc4a2e6cdea992136287f1d0f46a3199a5f018585e4a040e8bdc2a44'
TRAIN_EU_FALSE_SHA256 = 'fb3708ac419c10e26532e2bc23fffd64cb54427af95a56db4a5c5dab212bb9b1'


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
    assert bytepiece.__version__ == '0.8.1'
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
        assert digest == LEGACY_SHA256, 'hash mismatch vs v0.6.3!'

        nb = sum(len(t.encode()) for t in texts)
        t0 = time.perf_counter()
        for t in texts:
            tok.encode(t)
        speed = nb / (time.perf_counter() - t0) / 1e6
        print(f'[legacy] Single-thread encode speed: {speed:.2f} MB/s')

        anchors = ((True, TRAIN_EU_TRUE_SHA256), (False, TRAIN_EU_FALSE_SHA256))
        for eu, expected in anchors:
            tr = Trainer(order=6, max_vocab_size=50000, min_count=32, ensure_unicode=eu)
            tr.train(texts, workers=32, verbose=False)
            digest = digest_pieces(tr.pieces[0])
            assert digest == expected, f'training hash mismatch (eu={eu}): {digest}'
            print(f'[legacy] Training 10k docs (eu={eu}): {len(tr.pieces[0])} pieces, SHA256 OK!')
        ran += 1
    else:
        print('[skip] legacy WuDao corpus/model not present')

    if not ran:
        tr = Trainer(max_vocab_size=500, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
        tok = tr.to_tokenizer()
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
        print('[fallback] Offline mini-train roundtrip OK!')
    print('ALL REGRESSION CHECKS PASSED!')
