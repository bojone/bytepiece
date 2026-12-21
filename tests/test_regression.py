"""Bit-exact regression anchors guarding against unintended algorithmic drift.
Verifies open-corpus .bpk encoding, legacy JSON model compatibility, spawn-pool pickling,
and pure-C++ training digests on an open 5,000-doc slice across isolate_digits/ensure_unicode modes.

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
from _common import OPEN_50K_BPK, OPEN_EVAL_DIR, MODEL_80K, SAMPLE_DOCS

OPEN_SHA256 = '5f92cdaa3edf0374dd90077c08a66473e1a8847b88ecacc88bce0be65d4671af'
# Legacy 80k JSON model over edge cases + the same 1,500 open docs (libm log, NumPy-independent).
LEGACY_OPEN_SHA256 = '79b7103e6b61f47029b933c3939c204074d8f797a8bee176eea5a417ef616bef'
EDGE_DOCS = [
    '', '\n', '\n\nabc\n', 'abc\n\ndef\n\n', '今天天气不错', 'Hello, world! 123 ﬁｶﾞ 😀\x00', 'e\u0301',
    'a' * 5000
]
# Open 5,000-doc slice (9,535,948 UTF-8 bytes) -> 5,000 vocab; keys: (isolate_digits, ensure_unicode).
# Locks bottom-up minimum-entropy merging, Grow-and-Prune & float64 scores.
OPEN_TRAIN_ANCHORS = {
    (False, True): ('72f71a53b2e48ade704ad53ff28a4749dba55714521924e494b9cbc2a3940a28',
                    '32900151a12995cf3db93b4230d55d25f8ee0fa64aa0b1aa2f863830bb9dd04f'),
    (False, False): ('f0d41ff1c42c40eb4f4df825b6587409417d6ec02ac6c005a7c31d2467936916',
                     '8fa9fa303e2698ef0cd32e6f8c8fe55b75ce645753f41fd44ee18a65def7c7cf'),
    (True, True): ('89518a7794c28d483b0e18c72e8f55641845bcacb323921fa52693d26eb8b897',
                   'e347fd6c476f544250066644895256ab00471833baf1d4dfd9380d6c690abaa0'),
    (True, False): ('745b67fb885634a3838e9fac217880e36b272ff17b1fe8252a801830bf6519cb',
                    '43e67a2dfbce104212ab891f1f82004725c508fafe0c3cfc46305c4189fe26e2'),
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
    assert bytepiece.__version__ == '1.0.0'
    ran = 0

    if OPEN_50K_BPK.exists() and OPEN_EVAL_DIR.exists():
        tok = Tokenizer(str(OPEN_50K_BPK))  # exact float64 scores, independent of NumPy version
        assert tok.piece_count(tok.id_to_piece(3)) == 0  # legacy v2 .bpk has no counts section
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

        if MODEL_80K.exists():
            legacy = Tokenizer(str(MODEL_80K))
            legacy_digest = digest_docs(legacy, EDGE_DOCS + docs)
            assert legacy_digest == LEGACY_OPEN_SHA256, f'legacy 80k hash mismatch: {legacy_digest}'
            print('[legacy] 80k JSON model on open docs SHA256 OK!')

        with open(OPEN_EVAL_DIR / 'train_mix.jsonl', encoding='utf-8') as f:
            train_docs = [json.loads(l)['text'] for _, l in zip(range(5000), f)]
        for (iso, eu), (exp_pieces, exp_bpk) in OPEN_TRAIN_ANCHORS.items():
            kw = dict(isolate_digits=iso, ensure_unicode=eu)
            t0 = time.perf_counter()
            raw = _core.train(train_docs, [5000], workers=32, isolate_digits=iso,
                              ensure_unicode=eu)[0]
            bpk = Tokenizer(dict(raw)).to_bytes()
            assert digest_pieces(dict(raw)) == exp_pieces, f'pieces mismatch ({iso}, {eu})'
            assert hashlib.sha256(bpk).hexdigest() == exp_bpk, f'bpk mismatch ({iso}, {eu})'
            tok = Trainer(max_vocab_size=5000, **kw).train(train_docs, workers=4, verbose=False)
            assert tok.to_bytes() == bpk
            if not iso and eu:
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    jp, bp, jp2 = (Path(td) / n for n in ('m.json', 'm.bpk', 'm2.json'))
                    tok.save(jp)
                    tok.save(bp)
                    assert Tokenizer(jp).to_bytes() == bpk, 'JSON count roundtrip must be bit-exact'
                    Tokenizer(bp).save(jp2)
                    assert jp.read_text(encoding='utf-8') == jp2.read_text(encoding='utf-8')
            tok_sp = Trainer(max_vocab_size=5000, special_tokens=['<x>'],
                             **kw).train(train_docs[:500], workers=4, verbose=False)
            assert tok_sp.vocab_size <= 5000 and tok_sp.special_tokens['<x>'] == 3
            print(f'[open-train] iso={iso} eu={eu}: {len(raw)} pieces OK '
                  f'({time.perf_counter() - t0:.2f}s)')
    else:
        print('[skip] open anchor cache missing (run benchmarks/run_benchmark.py to regenerate)')

    if not ran:
        tok = Trainer(max_vocab_size=500).train(SAMPLE_DOCS, workers=2, verbose=False)
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
    print('ALL REGRESSION CHECKS PASSED!')
