"""Bit-exact regression anchors guarding against unintended algorithmic drift.
Verifies open-corpus .bpk encoding, legacy JSON model compatibility, spawn-pool pickling,
and pure-C++ training digests on an open 5,000-doc slice across calibration/unicode modes.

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
# Open 5,000-doc slice (9,535,948 UTF-8 bytes) -> 5,000 vocab; keys: (min_count, bc, eu).
# Locks BNLM counting, boundary calibration, unified pruning (no prune-stage min_count) & float64 scores.
OPEN_TRAIN_ANCHORS = {
    ('auto', False, True): ('42f23081fca4297097b9df24206e1da00687728303f6fb7596c84829be3f74f4',
                            '7f3f43ff0ef5594fd0d23e34f1245859b3e45a83ce06cc3f8d1d06e2e8bd3b70'),
    ('auto', False, False): ('475ff0267bcb3f672b61842c1a7a2c660c6af695bb44ac0345db8cdc7545975c',
                             'f3fc9698040c4992a98c53d571646c4675c8ce09f969b11b18d5af3c74ade4f4'),
    ('auto', True, True): ('8225cf28f443bbd66ebe2657b6bb64373c7b700382680b19c2fdb95a664d4f66',
                           '8fbbacaf37c473bb7ef458732d4c7a778034d0587dc097938bfeb337a17fbc8c'),
    ('auto', True, False): ('53c1fccd0b5e33b6b7c94912f176f67ce937dd7d26077f477b59ca0e154e0064',
                            'a2811cb7b1af1bc4b05e11ea1e1c3a05cd8c6a43ea4af202a4d76b5b5f808d53'),
    (16, False, True): ('258e8cea1a34ee497043305453ab05699307fdc3f2d2d40b2064db332d27549a',
                        '4f8730331894891eecc8ee988d5c6ac873a4a861737010f75c83f804ccc989f0'),
    (16, False, False): ('c779ca2889d120b9804a19cacf762748975ff83e17811f35ed1c28c29c87b891',
                         '780d8ecadf90b952f289b65b39ce0b4553fa89fc3d390e3c03cda91bcfcb302b'),
    (16, True, True): ('d5a045e2f30243f50a665a9373aec8b5cf8669ec3f03113f4144e699f66f81b5',
                       '9dfa6f00f2a02b6ba79c4e150ff31a96f37b9a904db55e0963d8c968e9e0872b'),
    (16, True, False): ('11d8a1cce5b528fc284d926d66ffd61d02903065a707aae78c3e23cd8fedef7a',
                        '8818bbf8ef3d6cbba85b47312446f3fd967eb83b4663a467f73a5037afbcd9d8'),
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
    assert bytepiece.__version__ == '0.9.3'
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
        for (mc, bc, eu), (exp_pieces, exp_bpk) in OPEN_TRAIN_ANCHORS.items():
            kw = dict(order=6, min_count=mc, ensure_unicode=eu, boundary_calibration=bc)
            t0 = time.perf_counter()
            core_mc = 0 if mc == 'auto' else mc
            raw = _core.train(train_docs, [5000],
                              workers=32,
                              order=6,
                              min_count=core_mc,
                              ensure_unicode=eu,
                              boundary_calibration=bc)[0]
            bpk = Tokenizer(dict(raw)).to_bytes()
            assert digest_pieces(dict(raw)) == exp_pieces, f'pieces mismatch ({mc}, {bc}, {eu})'
            assert hashlib.sha256(bpk).hexdigest() == exp_bpk, f'bpk mismatch ({mc}, {bc}, {eu})'
            tok = Trainer(max_vocab_size=5000, **kw).train(train_docs, workers=4, verbose=False)
            assert tok.to_bytes() == bpk
            if mc == 'auto' and bc and eu:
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
            print(f'[open-train] mc={mc} bc={bc} eu={eu}: {len(raw)} pieces OK '
                  f'({time.perf_counter() - t0:.2f}s)')
    else:
        print('[skip] open anchor cache missing (run docs/run_benchmark.py to regenerate)')

    if not ran:
        tok = Trainer(max_vocab_size=500, min_count=2).train(SAMPLE_DOCS, workers=2, verbose=False)
        for d in SAMPLE_DOCS:
            assert tok.decode(tok.encode(d)) == unicodedata.normalize('NFC', d)
    print('ALL REGRESSION CHECKS PASSED!')
