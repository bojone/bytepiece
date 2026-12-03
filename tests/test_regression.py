"""Bit-exact regression anchors guarding against unintended algorithmic drift.
Checks an open-corpus .bpk SHA256 digest and spawn-pool pickling, and, when local WuDao
fixtures are present, verifies v0.8.2 training digests and legacy 80k encoding parity.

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

OPEN_SHA256 = '5f92cdaa3edf0374dd90077c08a66473e1a8847b88ecacc88bce0be65d4671af'
# JSON models score via np.log; differs from glibc std::log only on a 1-ULP tie ('ppp' -> 'p','pp' vs 'pp','p').
LEGACY_SHA256 = '477be14c4e1a2a3667114096750f66b4cea1ac601696ec2d8bb4c99962b8ea98'
# WuDao 10k training anchors (.bpk SHA256; order=6, max_vocab_size=50000, min_count=32):
# classic 2-pass BNLM vs calibrated BOW/EOW, verified bit-identical to the v0.8.3 count-based anchors.
TRAIN_CLASSIC_SHA256 = {
    True: 'f0e28caa87a835b53cd17d9a70b548155c8ffa8f2e3cddc8f9918ca775942898',
    False: '453b5a146b28d803ee91b8f6bcf188f7854d1639a52789d3220637d10b554f69',
}
TRAIN_CALIBRATED_SHA256 = {
    True: '6e0102516437c0a270383b4320f9cb5ba76be31cffd7668b778ce43816da2661',
    False: '4f50c1711d94969bb0e3002d996665af09b6ce7fe2a932b423e0dd193714bdcd',
}


def worker_encode(tok, text):
    return tok.encode(text)


def digest_docs(tok, docs):
    h = hashlib.sha256()
    for t in docs:
        h.update(b','.join(str(i).encode() for i in tok.encode(t)) + b';')
    return h.hexdigest()


if __name__ == '__main__':
    assert bytepiece.__version__ == '0.9.0'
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
        assert digest == LEGACY_SHA256, 'legacy-vocab inference hash mismatch!'

        nb = sum(len(t.encode()) for t in texts)
        t0 = time.perf_counter()
        for t in texts:
            tok.encode(t)
        speed = nb / (time.perf_counter() - t0) / 1e6
        print(f'[legacy] Single-thread encode speed: {speed:.2f} MB/s')

        for bc, table in ((False, TRAIN_CLASSIC_SHA256), (True, TRAIN_CALIBRATED_SHA256)):
            for eu, expected in table.items():
                kw = dict(order=6, max_vocab_size=50000, min_count=32, ensure_unicode=eu)
                tok = Trainer(boundary_calibration=bc, **kw).train(texts, workers=32, verbose=False)
                digest = hashlib.sha256(tok.to_bytes()).hexdigest()
                assert digest == expected, f'training hash mismatch (bc={bc}, eu={eu}): {digest}'
                print(f'[legacy] Train 10k (bc={bc}, eu={eu}): {tok.vocab_size - 3} pieces OK')
        ran += 1
    else:
        print('[skip] legacy WuDao corpus/model not present')

    if not ran:
        tok = Trainer(max_vocab_size=500, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
        print('[fallback] Offline mini-train roundtrip OK!')
    print('ALL REGRESSION CHECKS PASSED!')
