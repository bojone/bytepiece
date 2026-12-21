"""Statistical exactness and boundary tests for perfect sampling and SP export.
Compares empirical sampling against the exhaustively enumerated Boltzmann distribution,
checks cross-thread seed determinism, guards extreme alpha values, and tests SP edge cases.

Blogs:
- https://kexue.fm/archives/9768
- https://kexue.fm/archives/9811
"""

import collections
import functools
import math
import os
import re
import tempfile
import numpy as np
import sentencepiece as spm

from bytepiece import Tokenizer
from bytepiece import _core

TOY_COUNTS = {
    b'a': 20,
    b'b': 18,
    b'c': 15,
    b'ab': 12,
    b'bc': 10,
    b'abc': 7,
    b'ca': 9,
    b'bca': 4,
    b'cabc': 3,
}


def enumerate_segmentations(text, logp):

    def rec(pos):
        if pos == len(text):
            return [(0.0, ())]
        out = []
        for end in range(pos + 1, len(text) + 1):
            piece = text[pos:end]
            if piece in logp:
                for sc, tail in rec(end):
                    out.append((logp[piece] + sc, (piece, ) + tail))
        return out

    return functools.lru_cache(None)(rec)(0)


def test_perfect_sampling_distribution(n_samples=40000):
    text = b'abcabcabca'
    total = sum(TOY_COUNTS.values())
    logp = {k: math.log(v / total) for k, v in TOY_COUNTS.items()}
    segs = enumerate_segmentations(text, logp)
    assert 20 < len(segs) < 500
    idx_of = {seg: i for i, (_, seg) in enumerate(segs)}
    tok = Tokenizer(TOY_COUNTS, seed=7)

    for alpha in (0.0, 0.2, 1.0):
        weights = np.array([math.exp(alpha * sc) for sc, _ in segs])
        exact = weights / weights.sum()
        counts = collections.Counter()
        for _ in range(n_samples):
            counts[tuple(tok.ids_to_pieces(tok.encode(text, alpha=alpha)))] += 1
        emp = np.zeros(len(segs))
        for seg, c in counts.items():
            emp[idx_of[seg]] = c / n_samples
        tvd = 0.5 * float(np.abs(emp - exact).sum())
        mask = emp > 0
        kl = float((emp[mask] * np.log(emp[mask] / exact[mask])).sum())
        assert tvd < 0.045, (alpha, tvd)  # Monte Carlo floor sqrt(K / (2*pi*N)) ~= 0.032
        assert kl < 0.005, (alpha, kl)  # Monte Carlo floor (K - 1) / (2*N) ~= 0.0031
        print(f'  PASS alpha={alpha}: {len(segs)} segs, TVD={tvd:.4f}, KL={kl:.6f}')


def test_backpointer_parity():
    # Both paths a|bc and ab|c have equal scores. The longer final piece wins ties.
    counts = {b'a': 1, b'ab': 1, b'bc': 1, b'c': 1}
    # An unused piece changes only the backpointer layout on inputs longer than 64 KiB.
    short, wide = [Tokenizer({**counts, b'x' * n: 1}) for n in (255, 256)]
    assert short.tokenize(b'abc') == [b'a', b'bc']
    for n in (65536, 65537):
        text = b'a' * (n % 3) + b'abc' * (n // 3)
        for alpha in (-1., 0., 0.5):
            short.set_seed(42)
            wide.set_seed(42)
            opts = dict(alpha=alpha, return_offsets=True, offset_type='byte')
            assert short.encode(text, **opts) == wide.encode(text, **opts)
    print('  PASS Viterbi ties and sampled paths across both backpointer layouts')


def test_seed_and_thread_determinism():
    tok = Tokenizer(TOY_COUNTS)
    docs = [b'abcabcabca', b'cabcbca', b'abc', b'a'] * 20
    for alpha in (0.0, 0.2, 1.0):
        tok.set_seed(42)
        r1 = tok.encode_batch(docs, alpha=alpha, num_threads=1)
        tok.set_seed(42)
        r16 = tok.encode_batch(docs, alpha=alpha, num_threads=16)
        tok.set_seed(42)
        r16_again = tok.encode_batch(docs, alpha=alpha, num_threads=16)
        assert r1 == r16 == r16_again

        tok.set_seed(42)
        flat, offs = tok.encode_batch_flat(docs, alpha=alpha, num_threads=16)
        flat_split = [flat[offs[i]:offs[i + 1]].tolist() for i in range(len(docs))]
        assert flat_split == r1
    # Ensure the input spans multiple scheduling chunks, including multi-byte offsets.
    tok = Tokenizer({**TOY_COUNTS, '中文'.encode(): 25, '中'.encode(): 12, '文'.encode(): 13})
    batch = ['abc中文abc' * 100, '', '文abc中' * 40] * 64
    for offsets in ('byte', 'char'):
        opts = dict(alpha=0.5, return_offsets=True, offset_type=offsets)
        tok.set_seed(42)
        serial = tok.encode_batch(batch, num_threads=1, **opts)
        tok.set_seed(42)
        assert serial == tok.encode_batch(batch, num_threads=4, **opts)
    tok.set_seed(None)
    print('  PASS seed & thread determinism (1T == 16T == Flat16T, repeatable)')


def test_extreme_alpha():
    tok = Tokenizer(TOY_COUNTS, seed=1)
    text = b'abcabcabca'
    det = tok.encode(text)
    for _ in range(20):
        assert tok.encode(text, alpha=1e6) == det
        assert tok.encode(text, alpha=1e308) == det
    assert b''.join(tok.ids_to_pieces(tok.encode(text, alpha=1e308))) == text

    for bad in (float('nan'), float('inf'), float('-inf')):
        fns = [
            lambda: tok.encode(text, alpha=bad),
            lambda: tok.encode(text, False, False, bad),
            lambda: tok.tokenize(text, alpha=bad),
            lambda: tok.encode_batch([text], alpha=bad),
            lambda: tok.encode_batch([text], False, False, bad, 2),
            lambda: tok.encode_batch_flat([text], alpha=bad),
        ]
        for fn in fns:
            try:
                fn()
                raise AssertionError(f'alpha={bad} should raise ValueError')
            except ValueError:
                pass
    try:
        _core.CoreTokenizer([(b'a', 3, float('nan'), 0)])
        raise AssertionError('NaN score should raise ValueError')
    except ValueError:
        pass
    print('  PASS extreme alpha (1e6/1e308 degenerate safely; NaN/inf rejected)')


def sp_ids_to_bytes(sp, ids):
    out = bytearray()
    for i in ids:
        p = sp.id_to_piece(i)
        m = re.fullmatch(r'<0x([0-9A-F]{2})>', p)
        out.extend(bytes([int(m.group(1), 16)]) if m else p.replace('▁', ' ').encode())
    return bytes(out)


def test_sentencepiece_export_edge_cases():
    base = {bytes([i]): 1 for i in range(256)}
    v1 = {'你好': 100, 'hello': 50}
    v2 = {b'\xff\xfe': 10, b'a': 5}
    v3 = {'▁': 50, ' ': 30, 'a b': 20, **base}
    v4 = {'<0x61>': 50, 'a': 30, **base}
    vocabs = [v1, v2, v3, v4]
    samples = ['你好 hello world', 'valid text 你好', '▁ a b', '<0x61>a']
    cases = [(Tokenizer(v), s) for v, s in zip(vocabs, samples)]
    with tempfile.TemporaryDirectory() as d:
        for idx, (tok, sample) in enumerate(cases):
            path = os.path.join(d, f'edge_{idx}.model')
            tok.convert_to_sentencepiece(path)
            sp = spm.SentencePieceProcessor(path)
            rec = sp_ids_to_bytes(sp, sp.encode(sample))
            expected = sample.replace('▁', ' ') if idx == 2 else sample  # SP merges ' ' and '▁'
            assert rec == expected.encode(), (idx, rec, expected)

        for clash in ('<unk>', '<s>', '</s>', '<0x41>'):
            tok = Tokenizer()
            tok.add_special_tokens([clash])
            try:
                tok.convert_to_sentencepiece(os.path.join(d, 'clash.model'))
                raise AssertionError(f'{clash} should raise ValueError')
            except ValueError:
                pass
    print('  PASS SentencePiece export edge cases (partial/non-UTF8/space/hex/name-clash)')


if __name__ == '__main__':
    test_perfect_sampling_distribution()
    test_backpointer_parity()
    test_seed_and_thread_determinism()
    test_extreme_alpha()
    test_sentencepiece_export_edge_cases()
    print('ALL SAMPLING & EXPORT EDGE TESTS PASSED!')
