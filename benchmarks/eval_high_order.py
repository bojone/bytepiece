"""Optional high-order tokenizer diagnostics (requires any-gram>=0.2.0 and external corpora).

Evaluates BytePiece and reference tokenizers on the same held-out BPB-n task with
and without the document-prefix cache (default n = 1, 3, 6, inf). BytePiece also
supports a vocabulary audit (estimated negative LOO split deltas) and a boundary
stability check (F1 between sampled segmentations and Viterbi decoding).

Usage:
    python benchmarks/eval_high_order.py --model model.bpk --train train_mix.jsonl --eval-dir eval/
where eval/ contains eval_{zh,en,code}.jsonl (or pass a single JSONL via --eval-dir).
"""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from itertools import chain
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
                yield unicodedata.normalize('NFC', text)
                count += 1
                if max_docs and count >= max_docs:
                    return


class ReferenceTokenizer:
    """Adapt a reference tokenizer to the same document-level scoring path."""

    def __init__(self, adapter, name):
        self.vocab_size = adapter['vocab_size']
        self.encode_batch = adapter['encode_batch']
        self.decode = adapter['decode']
        self.marker = None
        if name.startswith('sp_'):
            self.marker = [adapter['piece_to_id'](f'<0x{b:02X}>') for b in '▁'.encode()]

    def encode_batch_flat(self, texts, num_threads):
        rows = self.encode_batch(texts, num_threads)
        for i, (text, row) in enumerate(zip(texts, rows)):
            if self.marker and '▁' in text:
                parts = self.encode_batch(text.split('▁'), num_threads)
                row = rows[i] = parts[0]
                for part in parts[1:]:
                    row.extend(self.marker)
                    row.extend(part)
            if self.decode(row) != text:
                raise ValueError(f'round trip failed on document {i} in the current batch')
        offsets = np.empty(len(rows) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum([len(row) for row in rows], out=offsets[1:])
        ids = np.fromiter(chain.from_iterable(rows), dtype=np.uint32, count=offsets[-1])
        return ids, offsets


def encode_jsonl(tok: Tokenizer | ReferenceTokenizer,
                 path: Path,
                 threads: int,
                 batch_size: int = 20000,
                 max_docs: int = 0,
                 seen: set | None = None,
                 sample: list[str] | None = None,
                 sample_size: int = 0):
    if isinstance(tok, ReferenceTokenizer):
        batch_size = min(batch_size, 512)
    flats, lens, buf = [], [], []
    nbytes = 0
    for text in iter_jsonl(path, max_docs=max_docs):
        if seen is not None:
            if text in seen:
                continue
            seen.add(text)
        if sample is not None and len(sample) < sample_size:
            sample.append(text)
        buf.append(text)
        nbytes += len(text.encode('utf-8'))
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


def alternative_splits(tok: Tokenizer, train_ids):
    """Split observed tokens using all other ordinary pieces in the vocabulary."""
    observed = np.zeros(tok.vocab_size, dtype=bool)
    observed[train_ids] = True
    p2i, scores = {}, {}
    for i in range(FIRST_PIECE_ID, tok.vocab_size):
        raw = tok.id_to_piece(i)
        if not isinstance(raw, bytes) or not raw:
            continue
        p2i[raw] = i
        scores[i] = tok.piece_score(raw)
    splits = []
    for raw, i in p2i.items():
        n = len(raw)
        if n <= 1 or not observed[i]:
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
            splits.append(([i], seq[::-1]))
    return splits


def audit_splits(lm, splits, cache):
    loss = lm.delta_bits(splits, order='inf', loo=1, cache=cache)
    negative = loss < 0
    bottom = np.sort(loss)[:max(1, len(loss) // 20)]
    return {
        'candidates': len(loss),
        'negative_frac': round(float(negative.mean()), 4) if len(loss) else 0.0,
        'negative_mass_mbits': round(float(-loss[negative].sum()) / 1e6, 3),
        'bottom5pct_sum_mbits': round(float(bottom.sum()) / 1e6, 3),
    }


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
    from run_benchmark import REFERENCES, load_adapter, model_path

    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', help='Path to a trained .bpk model')
    source.add_argument('--reference', choices=REFERENCES, help='Third-party tokenizer')
    ap.add_argument('--model-dir', type=Path, default=Path('.'), help='Directory of reference models')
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
    ap.add_argument('--dedup-eval', action='store_true',
                    help='Count each distinct NFC document once across the evaluation files')
    ap.add_argument('--audit', action='store_true', help='Estimate LOO split deltas in both modes')
    ap.add_argument('--stability-docs',
                    type=int,
                    default=0,
                    help='Docs per domain for boundary F1 (0=skip)')
    ap.add_argument('--stability-alpha', type=float, default=0.3)
    ap.add_argument('--output', default='', help='Optional path to write JSON results')
    args = ap.parse_args()

    from any_gram import AnyGram

    orders = parse_orders(args.orders)
    if args.reference:
        if args.audit or args.stability_docs:
            ap.error('--audit and --stability-docs require a BytePiece model')
        os.environ['RAYON_NUM_THREADS'] = str(args.threads)
        adapter = load_adapter(args.reference, model_path(args.model_dir, args.reference))
        tok = ReferenceTokenizer(adapter, args.reference)
    else:
        tok = Tokenizer(args.model)
    eval_dir = Path(args.eval_dir)
    eval_files = sorted(eval_dir.glob('eval_*.jsonl')) if eval_dir.is_dir() else [eval_dir]
    if not eval_files:
        raise FileNotFoundError(f'no eval_*.jsonl found in {eval_dir}')

    tr_f, tr_l, train_bytes = encode_jsonl(tok, Path(args.train), args.threads,
                                          max_docs=args.max_train_docs)
    if not len(tr_f) or not orders:
        ap.error('training data and orders must be nonempty')
    splits = alternative_splits(tok, tr_f) if args.audit else None
    seen = set() if args.dedup_eval else None
    domains = {}
    result = {
        'model': args.model or args.reference,
        'vocab_size': tok.vocab_size,
        'train_bytes': train_bytes,
        'train_tokens': len(tr_f),
        'train_btok': train_bytes / len(tr_f),
        'domains': domains,
    }
    totals = {'bpb': np.zeros(len(orders)), 'bpb_cache': np.zeros(len(orders))}

    def per_byte(bits, size):
        return {str(o): float(value) / size for o, value in zip(orders, bits)}

    with AnyGram(n_threads=args.threads) as lm:
        lm.fit((tr_f, tr_l), vocab_size=tok.vocab_size)
        del tr_f, tr_l
        stab = {}
        for path in eval_files:
            sample = []
            ids, lengths, size = encode_jsonl(tok, path, args.threads, seen=seen,
                                              sample=sample, sample_size=args.stability_docs)
            if not size:
                continue
            row = {'bytes': size, 'tokens': len(ids), 'btok': size / len(ids)}
            for key, total in totals.items():
                bits = lm.bits((ids, lengths), order=orders, loo=-1, cache=key == 'bpb_cache')
                row[key] = per_byte(bits, size)
                total += bits
            domains[path.stem] = row
            texts = [t for t in sample if len(t) > 50]
            if texts:
                stab[path.stem] = round(boundary_f1(tok, texts, args.stability_alpha, repeats=3), 4)
        if not domains:
            ap.error('evaluation data must be nonempty')
        size = sum(row['bytes'] for row in domains.values())
        count = sum(row['tokens'] for row in domains.values())
        result.update(bytes=size, tokens=count, btok=size / count)
        for key, total in totals.items():
            result[key] = per_byte(total, size)
        if splits is not None:
            result['fixed_point_audit'] = audit_splits(lm, splits, False)
            result['fixed_point_audit_cache'] = audit_splits(lm, splits, True)

    if args.stability_docs > 0:
        result['boundary_f1'] = stab

    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
