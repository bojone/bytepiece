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
    (False, True): ('3d038b0cf64023471ed7326f2e9708e9047ec0f00c127932057e0803026aa222',
                    '7040f804f813cea4cc8c66de318e982f709621411cc171c752c6e3045fe9dcb5'),
    (False, False): ('a693c7e6613f38a14f6516ee827cac9cbdd7024608453a62132ad32574737915',
                     'a33c15699b3bbf1277cdd7d2973766ccdfb422ef270b5e36f634f30d98c18022'),
    (True, True): ('e148d624033c966ccdde5b5a2bfc053688cc6241520e539930c1789da4748957',
                   '8a37a2fc69c6d5be097aa78718d43e09067403633caca1f8faa10ffba98d5f0f'),
    (True, False): ('d52c4874bb888dc380f35c139d909b1e17991385ed8050f257756d6b26af7df0',
                    '35cecb2a5c4d1a88ee3522b40ae0bbc54bc06371a67a4118d5646a17c8984b4a'),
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
    assert bytepiece.__version__ == '0.9.4'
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
        print('[skip] open anchor cache missing (run docs/run_benchmark.py to regenerate)')

    if not ran:
        tok = Trainer(max_vocab_size=500, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
    print('ALL REGRESSION CHECKS PASSED!')
