"""Optional high-order tokenizer diagnostics (requires any-gram>=0.1.3 and external corpora).

Evaluates a trained BytePiece tokenizer on three axes:
1. BPB-n spectrum (default n = 1, 3, 6, inf) on held-out JSONL corpora via AnyGram(order='inf').
2. Vocabulary fixed-point audit: residual negative LOO deletion-loss pieces on the training stream.
3. Boundary stability: F1 agreement between sampled segmentations (alpha > 0) and Viterbi decoding.

Usage:
    python benchmarks/eval_high_order.py --model model.bpk --train train_mix.jsonl --eval-dir eval/
where eval/ contains eval_{zh,en,code}.jsonl (or pass a single JSONL via --eval-dir).
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from bytepiece import Tokenizer
from bytepiece.pipeline import FIRST_PIECE_ID


def iter_jsonl(path: Path, max_docs: int = 0):
    count = 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj['text'] if isinstance(obj, dict) else obj
            if text:
                yield text
                count += 1
                if max_docs and count >= max_docs:
                    return


def encode_jsonl(tok: Tokenizer,
                 path: Path,
                 threads: int,
                 batch_size: int = 20000,
                 max_docs: int = 0):
    flats, lens, buf = [], [], []
    nbytes = 0
    for text in iter_jsonl(path, max_docs=max_docs):
        buf.append(text)
        nbytes += len(unicodedata.normalize('NFC', text).encode('utf-8'))
        if len(buf) >= batch_size:
            ids, offs = tok.encode_batch_flat(buf, num_threads=threads)
            flats.append(ids.view(np.uint32))
            lens.append(np.diff(offs).astype(np.uint32))
            buf.clear()
    if buf:
        ids, offs = tok.encode_batch_flat(buf, num_threads=threads)
        flats.append(ids.view(np.uint32))
        lens.append(np.diff(offs).astype(np.uint32))
    if not flats:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.uint32), 0
    return np.concatenate(flats), np.concatenate(lens), nbytes


def alternative_splits(tok: Tokenizer):
    """Return [(w, (u_0, ..., u_{k-1}))] for each live multi-byte piece w, forbidding w itself."""
    p2i, scores, counts = {}, {}, {}
    for i in range(FIRST_PIECE_ID, tok.vocab_size):
        if tok.is_special_token_id(i):
            continue
        piece = tok.id_to_piece(i)
        raw = piece.encode('utf-8') if isinstance(piece, str) else piece
        p2i[raw] = i
        scores[i] = tok.piece_score(piece)
        counts[i] = tok.piece_count(piece)
    splits = []
    for raw, i in p2i.items():
        n = len(raw)
        if n <= 1 or counts[i] <= 0:
            continue
        dp = [-1e300] * (n + 1)
        back = [None] * (n + 1)
        dp[0] = 0.0
        for s in range(n):
            if dp[s] < -1e290:
                continue
            for e in range(s + 1, n + 1):
                if s == 0 and e == n:
                    continue
                tid = p2i.get(raw[s:e])
                if tid is not None and dp[s] + scores[tid] > dp[e]:
                    dp[e] = dp[s] + scores[tid]
                    back[e] = (s, tid)
        if back[n] is None:
            continue
        seq, cur = [], n
        while cur > 0:
            s, tid = back[cur]
            seq.append(tid)
            cur = s
        if len(seq) >= 2:
            splits.append((i, seq[::-1]))
    return splits


def boundary_f1(tok: Tokenizer,
                texts: list[str],
                alpha: float,
                repeats: int,
                seed: int = 42) -> float:
    tok.set_seed(seed)
    scores = []
    for text in texts:
        _, ref_off = tok.encode(text, alpha=-1, return_offsets=True)
        ref_b = {e for _, e in ref_off[:-1]}
        if not ref_b:
            continue
        for _ in range(repeats):
            _, sam_off = tok.encode(text, alpha=alpha, return_offsets=True)
            sam_b = {e for _, e in sam_off[:-1]}
            if ref_b or sam_b:
                scores.append(2.0 * len(ref_b & sam_b) / (len(ref_b) + len(sam_b)))
    return float(np.mean(scores)) if scores else 1.0


def parse_orders(spec: str) -> list[int | str]:
    return ['inf' if x.strip() == 'inf' else int(x) for x in spec.split(',') if x.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='Path to a trained .bpk model')
    ap.add_argument('--train', required=True, help='Training JSONL used to fit any-gram')
    ap.add_argument('--eval-dir',
                    required=True,
                    help='Directory with eval_*.jsonl or a single eval JSONL')
    ap.add_argument('--orders',
                    default='1,3,6,inf',
                    help='Comma-separated LM orders (default: 1,3,6,inf)')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--max-train-docs',
                    type=int,
                    default=0,
                    help='Optional cap for quick smoke runs')
    ap.add_argument('--audit', action='store_true', help='Run LOO deletion-loss fixed-point audit')
    ap.add_argument('--stability-docs',
                    type=int,
                    default=0,
                    help='Docs per domain for boundary F1 (0=skip)')
    ap.add_argument('--stability-alpha', type=float, default=0.3)
    ap.add_argument('--output', default='', help='Optional path to write JSON results')
    args = ap.parse_args()

    from any_gram import AnyGram

    orders = parse_orders(args.orders)
    tok = Tokenizer(args.model)
    eval_dir = Path(args.eval_dir)
    eval_files = sorted(eval_dir.glob('eval_*.jsonl')) if eval_dir.is_dir() else [eval_dir]
    if not eval_files:
        raise FileNotFoundError(f'no eval_*.jsonl found in {eval_dir}')

    tr_f, tr_l, _ = encode_jsonl(tok, Path(args.train), args.threads, max_docs=args.max_train_docs)
    evs = {
        p.stem: encode_jsonl(tok, p, args.threads, max_docs=args.max_train_docs)
        for p in eval_files
    }
    lm = AnyGram(order='inf', n_threads=args.threads).fit((tr_f, tr_l),
                                                          vocab_size=tok.vocab_size,
                                                          compact=False)

    tot_bytes = tot_tokens = 0
    tot_bits = {o: 0.0 for o in orders}
    domains = {}
    for name, (ef, el, nb) in evs.items():
        tot_bytes += nb
        tot_tokens += len(ef)
        domains[name] = {
            'bytes': nb,
            'tokens': int(len(ef)),
            'btok': round(nb / max(len(ef), 1), 4),
            'bpb': {}
        }
        for o in orders:
            bits, _ = lm.score((ef, el), order=o, loo=-1.0)
            tot_bits[o] += bits
            domains[name]['bpb'][str(o)] = round(bits / max(nb, 1), 4)

    result = {
        'model': str(args.model),
        'vocab_size': tok.vocab_size,
        'btok': round(tot_bytes / max(tot_tokens, 1), 4),
        'bpb': {
            str(o): round(tot_bits[o] / max(tot_bytes, 1), 4)
            for o in orders
        },
        'domains': domains,
    }

    if args.audit:
        splits = alternative_splits(tok)
        if splits:
            lg, rg, _ = lm.score_delete_words((tr_f, tr_l), splits, order='inf', loo=1.0)
            loss = -(lg + rg)
            neg = loss < 0
            bot5 = np.argsort(loss)[:max(1, len(loss) // 20)]
            result['fixed_point_audit'] = {
                'candidates': len(splits),
                'negative_frac': round(float(neg.mean()), 4),
                'negative_mass_mbits': round(float(-loss[neg].sum()) / 1e6, 3),
                'bottom5pct_sum_mbits': round(float(loss[bot5].sum()) / 1e6, 3),
            }
        else:
            result['fixed_point_audit'] = {
                'candidates': 0,
                'negative_frac': 0.0,
                'negative_mass_mbits': 0.0,
                'bottom5pct_sum_mbits': 0.0,
            }
    lm.free()

    if args.stability_docs > 0:
        stab = {}
        for p in eval_files:
            texts = [t for t in iter_jsonl(p, max_docs=args.stability_docs) if len(t) > 50]
            if texts:
                stab[p.stem] = round(boundary_f1(tok, texts, args.stability_alpha, repeats=3), 4)
        result['boundary_f1'] = stab

    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
