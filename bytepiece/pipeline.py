"""Sequence and pipeline primitives shared by the tokenizer and trainer.
Includes orthogonal added tokens, precompiled single/pair template processors, PSM/SPM
fill-in-the-middle assembly, and stateful incremental UTF-8 stream decoding.

Blogs:
- https://kexue.fm/archives/9752
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import _core


@dataclass
class AddedToken:
    """A special or user-defined token, compatible with HuggingFace AddedToken."""
    content: str
    single_word: bool = False
    lstrip: bool = False
    rstrip: bool = False
    special: bool = True
    normalized: bool = False
    atomic: bool = True

    def __str__(self):
        return self.content


def _added_entries(tokens, lstrip=False, rstrip=False, atomic=True, special=True):
    if isinstance(tokens, (str, AddedToken)):
        tokens = [tokens]
    items = tokens.items() if isinstance(tokens, dict) else ((t, None) for t in tokens)
    entries = []
    for t, tid in items:
        if not isinstance(t, AddedToken):
            t = AddedToken(str(t), lstrip=lstrip, rstrip=rstrip, atomic=atomic, special=special)
        entries.append(
            (t.content, tid, bool(t.lstrip), bool(t.rstrip), bool(t.atomic), bool(t.special)))
    if any(not c for c, *_ in entries):
        raise ValueError('added token content must not be empty')
    if any(t is not None and t < 0 for _, t, *_ in entries):
        raise ValueError('added token id must be non-negative')
    return entries


def _assign_ids(entries, existing=(), start_id=3, overwrite=True):
    """Return the complete table and the entries assigned in this call, both in input order."""
    current = {e[0]: tuple(e) for e in existing}
    used = {e[1] for e in current.values()}
    added, next_id = [], start_id
    for content, tid, *rest in entries:
        if content in current and (tid is None or not overwrite):
            continue
        if tid is None:
            while next_id in used:
                next_id += 1
            tid = next_id
        entry = (content, int(tid), *rest)
        current[content] = entry
        used.add(tid)
        added.append(entry)
    return list(current.values()), added


@dataclass
class _Encoded:
    ids: list = field(default_factory=list)
    type_ids: list = field(default_factory=list)
    offsets: list | None = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, sl):
        offs = self.offsets[sl] if self.offsets is not None else None
        return _Encoded(self.ids[sl], self.type_ids[sl], offs)

    def __add__(self, other):
        offs = self.offsets + (other.offsets or []) if self.offsets is not None else None
        return _Encoded(self.ids + other.ids, self.type_ids + other.type_ids, offs)

    def truncate(self, limit, side, stride=None):
        if limit is None or len(self) <= limit:
            return self, []
        left = side == 'left'
        main = self[len(self) - limit:] if left else self[:limit]
        if stride is None:
            return main, []

        # Window positions are distances from the retained end of the sequence.
        step = limit - stride
        shifts = range(step, len(self) - limit + step, step)
        if left:
            ends = (len(self) - shift for shift in shifts)
            return main, [self.ids[max(0, end - limit):end] for end in ends]
        return main, [self.ids[start:start + limit] for start in shifts]

    def pad_and_mask(self, target, pad_id, side):
        mask = [1] * len(self)
        n = target - len(self)
        if n <= 0:
            return self, mask
        pads = _Encoded([pad_id] * n, [0] * n, [(0, 0)] * n if self.offsets is not None else None)
        if side == 'left':
            return pads + self, [0] * n + mask
        return self + pads, mask + [0] * n


def _parse_template(template):
    kind_map = {'$A': 'A', '$0': 'A', '$B': 'B', '$1': 'B'}
    parts = [p.partition(':') for p in (template or '').split()]
    return [(kind_map.get(b, 'S'), int(t) if sep else 0, None if b in kind_map else b)
            for b, sep, t in parts]


class TemplateProcessor:
    """Post-processor assembling single/pair sequences, e.g. '<bos> $A <eos>'."""

    def __init__(self,
                 single: str = '$A',
                 pair: str | None = None,
                 special_tokens: dict | None = None):
        self.single, self.pair = single, pair
        self.special_tokens = dict(special_tokens or {})
        self._single_steps, self._pair_steps = _parse_template(single), _parse_template(pair)

    def _steps(self, is_pair):
        return self._pair_steps if is_pair and self._pair_steps else self._single_steps

    def num_added_tokens(self, is_pair: bool = False) -> int:
        return sum(kind == 'S' for kind, _, _ in self._steps(is_pair))

    def __call__(self, enc_a, enc_b=None, special_map=None):
        id_map = {'<pad>': 0, '<bos>': 1, '<eos>': 2, **(special_map or {}), **self.special_tokens}
        out = _Encoded(offsets=[] if enc_a.offsets is not None else None)
        for kind, type_id, name in self._steps(enc_b is not None):
            if kind == 'S':
                if name not in id_map:
                    raise KeyError(f'unknown special token in template: {name}')
                ids, offs = [id_map[name]], [(0, 0)]
            else:
                src = enc_a if kind == 'A' else enc_b
                if src is None:
                    continue
                ids, offs = src.ids, src.offsets
            out.ids.extend(ids)
            out.type_ids.extend([type_id] * len(ids))
            if out.offsets is not None:
                out.offsets.extend(offs or [(0, 0)] * len(ids))
        return out


class FIMProcessor:
    """Fill-in-the-Middle helper supporting PSM and SPM formats."""

    def __init__(self,
                 prefix='<|fim_prefix|>',
                 suffix='<|fim_suffix|>',
                 middle='<|fim_middle|>',
                 format='psm'):
        format = format.lower()
        if format not in ('psm', 'spm'):
            raise ValueError("FIM format must be 'psm' or 'spm'")
        self.prefix, self.suffix, self.middle, self.format = prefix, suffix, middle, format

    def register(self, tokenizer):
        tokenizer.add_special_tokens([self.prefix, self.suffix, self.middle])
        return self

    def build(self, prefix_text: str, suffix_text: str, middle_text: str | None = None) -> str:
        parts = ((prefix_text, self.suffix, suffix_text, self.middle) if self.format == 'psm' else
                 (self.suffix, suffix_text, self.middle, prefix_text))
        return self.prefix + ''.join(parts) + (middle_text or '')


class IncrementalDecoder:
    """Streaming UTF-8 decoder that buffers incomplete multi-byte sequences."""

    def __init__(self, tokenizer, skip_special_tokens=True, errors='replace'):
        if errors not in ('replace', 'ignore', 'strict'):
            raise ValueError("errors must be 'replace', 'ignore', or 'strict'")
        self.tokenizer, self.skip_special_tokens, self.errors = tokenizer, skip_special_tokens, errors
        self._buf = bytearray()

    def reset(self):
        self._buf.clear()

    def _drain(self, valid=None):
        if not self._buf:
            return ''
        n = len(self._buf) if valid is None else valid
        out = self._buf[:n].decode('utf-8', errors=self.errors)
        del self._buf[:n]
        return out

    def decode(self, token_id: int) -> str:
        token_id = int(token_id)
        if self.tokenizer.is_special_token_id(token_id):
            text = '' if self.skip_special_tokens else str(self.tokenizer.id_to_piece(token_id))
            return self._drain() + text
        piece = self.tokenizer.id_to_piece(token_id)
        self._buf.extend(piece if isinstance(piece, bytes) else piece.encode())
        return self._drain(_core.utf8_valid_prefix_len(bytes(self._buf)))

    def flush(self) -> str:
        return self._drain()
