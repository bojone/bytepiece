"""Sequence processing for BytePiece.

For structured encoding, start at _Pipeline: single and batch calls share
one row transformation. Only a batch needs to choose a common padding width.

Blogs:
- https://kexue.fm/archives/9752
"""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import _core

# [1] Built-in IDs and added tokens
BUILTIN_TOKENS = ('<pad>', '<bos>', '<eos>')
PAD_ID, BOS_ID, EOS_ID = range(len(BUILTIN_TOKENS))
FIRST_PIECE_ID = len(BUILTIN_TOKENS)
_BUILTIN_IDS = {token: i for i, token in enumerate(BUILTIN_TOKENS)}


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


def _available_ids(used, start=FIRST_PIECE_ID):
    """Skip both initial reservations and explicit IDs added during iteration."""
    while True:
        if start not in used:
            yield start
        start += 1


def _assign_ids(entries, existing=(), start_id=FIRST_PIECE_ID, overwrite=True):
    """Return the complete table and newly registered entries in input order."""
    current = {e[0]: tuple(e) for e in existing}
    used = {e[1] for e in current.values()}
    available = _available_ids(used, start_id)
    added = []
    for content, tid, *rest in entries:
        if content in current and (tid is None or not overwrite):
            continue
        tid = next(available) if tid is None else int(tid)
        entry = (content, tid, *rest)
        current[content] = entry
        used.add(tid)
        added.append(entry)
    return list(current.values()), added


def _number_pieces(items, reserved=()):
    """Assign ordinary pieces in length order, breaking ties by byte string."""
    ids = _available_ids({entry[1] for entry in reserved})
    for piece, count in sorted(items, key=lambda item: (len(item[0]), item[0])):
        yield piece, next(ids), count


# [2] Separate post-processing options from native arguments


@dataclass
class _Options:
    offset_type: str = 'char'
    truncation: bool | None = None
    max_length: int | None = None
    stride: int = 0
    padding: bool | str = False
    pad_to_multiple_of: int | None = None
    return_offsets: bool = False
    return_overflowing_tokens: bool = False
    return_token_type_ids: bool = False
    return_attention_mask: bool = False
    return_dict: bool = False
    return_tensors: str | None = None

    @classmethod
    def pop_from(cls, kwargs):
        opts = cls(**{k: kwargs.pop(k) for k in cls.__dataclass_fields__.keys() & kwargs.keys()})
        if opts.offset_type not in ('char', 'byte'):
            raise ValueError("offset_type must be 'char' or 'byte'")
        if opts.max_length is not None and opts.max_length < 0:
            raise ValueError('max_length must be non-negative or None')
        if opts.padding not in (True, False, 'longest', 'max_length'):
            raise ValueError("padding must be True, False, 'longest', or 'max_length'")
        if opts.pad_to_multiple_of is not None and opts.pad_to_multiple_of <= 0:
            raise ValueError('pad_to_multiple_of must be a positive integer or None')
        if (opts.truncation or opts.return_overflowing_tokens) and opts.max_length is None:
            raise ValueError('truncation / return_overflowing_tokens requires max_length')
        if opts.return_overflowing_tokens and not 0 <= opts.stride < opts.max_length:
            raise ValueError('stride must satisfy 0 <= stride < max_length')
        if opts.stride < 0:
            raise ValueError('stride must be non-negative')
        return opts

    @property
    def truncate_to(self) -> int | None:
        return None if self.truncation is False else self.max_length

    def padding_width(self, rows):
        if not self.padding:
            return 0
        if self.padding == 'max_length':
            if self.max_length is None:
                raise ValueError("padding='max_length' requires max_length")
            width = self.max_length
        else:
            width = max(map(len, rows), default=0)
        multiple = self.pad_to_multiple_of
        return width + (-width % multiple) if multiple else width

    def native_limit(self, tokenizer, add_bos, add_eos, paired) -> int | None:
        """Reserve template slots before asking the native decoder for a prefix."""
        limit = self.truncate_to
        if limit is None or tokenizer.truncation_side == 'left' or self.return_overflowing_tokens:
            return None
        reserved = int(add_bos) + int(add_eos)
        processor = tokenizer.post_processor
        if isinstance(processor, TemplateProcessor):
            reserved += processor.num_added_tokens(paired)
        elif processor is not None:
            return None
        return limit - reserved if limit >= reserved else None


# [3] Original text coordinates and aligned sequence fields


def _align_nfc_chars(orig, norm):
    # Canonical ordering is stable: identical decomposed characters retain occurrence order.
    sources = {}
    for i in reversed(range(len(orig))):
        for c in unicodedata.normalize('NFD', orig[i]):
            sources.setdefault(c, []).append(i)
    blocks = []
    for ch in norm:
        indices = [sources[c].pop() for c in unicodedata.normalize('NFD', ch)]
        start, end, count = min(indices), max(indices) + 1, 1
        while blocks and blocks[-1][1] > start:
            left, right, size = blocks.pop()
            start, end, count = min(start, left), max(end, right), count + size
        blocks.append((start, end, count))
    return [(start, end) for start, end, count in blocks for _ in range(count)]


def _byte_offsets_to_char_offsets(text, byte_offsets):
    if isinstance(text, bytes) or text.isascii():
        return byte_offsets
    norm = unicodedata.normalize('NFC', text)
    arr = np.frombuffer(norm.encode('utf-8'), dtype=np.uint8)
    if arr.size == 0:
        return [(0, 0)] * len(byte_offsets)
    cp_idx = np.cumsum((arr & 0xC0) != 0x80, dtype=np.int64) - 1
    offs = np.asarray(byte_offsets, dtype=np.int64).reshape(-1, 2)
    mask = offs[:, 1] > offs[:, 0]
    starts = np.zeros(len(offs), dtype=np.int64)
    ends = np.zeros(len(offs), dtype=np.int64)
    if mask.any():
        starts[mask] = cp_idx[offs[mask, 0]]
        ends[mask] = cp_idx[offs[mask, 1] - 1] + 1
    if norm != text:
        align = _align_nfc_chars(text, norm)
        for idx in np.nonzero(mask)[0]:
            starts[idx] = align[int(starts[idx])][0]
            ends[idx] = align[int(ends[idx]) - 1][1]
    return list(zip(starts.tolist(), ends.tolist()))


@dataclass
class _Encoded:
    ids: list = field(default_factory=list)
    type_ids: list = field(default_factory=list)
    offsets: list | None = None

    @classmethod
    def from_native(cls, text, raw, offset_type, type_id=0):
        ids, offsets = raw if isinstance(raw, tuple) else (raw, None)
        if offsets is not None and offset_type == 'char':
            offsets = _byte_offsets_to_char_offsets(text, offsets)
        return cls(ids, [type_id] * len(ids), offsets)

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


# [4] Precompiled single and pair templates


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
        id_map = {**_BUILTIN_IDS, **(special_map or {}), **self.special_tokens}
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


# [5] From native rows to a single result or a padded batch


class _Pipeline:
    """One encoding request. Keep the native options and the output policy together."""

    def __init__(self, tokenizer, kwargs, add_bos, add_eos, paired=False):
        self.tokenizer = tokenizer
        self.opts = _Options.pop_from(kwargs)
        limit = self.opts.native_limit(tokenizer, add_bos, add_eos, paired)
        kwargs.update(return_offsets=self.opts.return_offsets, max_length=limit)
        self.native = kwargs

    def _row(self, text, raw, pair=None, raw_pair=None):
        opts = self.opts
        a = _Encoded.from_native(text, raw, opts.offset_type)
        b = None
        if raw_pair is not None:
            b = _Encoded.from_native(pair, raw_pair, opts.offset_type, type_id=1)
        processor = self.tokenizer.post_processor
        if isinstance(processor, TemplateProcessor):
            seq = processor(a, b, self.tokenizer.special_tokens)
        elif processor is not None:
            if opts.return_offsets:
                raise ValueError('offsets require a TemplateProcessor or no post_processor')
            ids = processor(a.ids, b.ids if b is not None else None)
            seq = _Encoded(ids, [0] * len(ids))
        else:
            seq = a if b is None else a + b
        stride = opts.stride if opts.return_overflowing_tokens else None
        return seq.truncate(opts.truncate_to, self.tokenizer.truncation_side, stride)

    def single(self, text, raw, pair=None, raw_pair=None, as_iter=False):
        seq, overflow = self._row(text, raw, pair, raw_pair)
        mask = [1] * len(seq) if self.opts.return_attention_mask else None
        return self._pack(seq.ids, seq.type_ids, seq.offsets, mask, overflow, as_iter)

    def batch(self, texts, raw):
        opts = self.opts
        rows, overflow = [], []
        results = zip(*raw) if opts.return_offsets else raw
        for text, result in zip(texts, results):
            row, windows = self._row(text, result)
            rows.append(row)
            if opts.return_overflowing_tokens:
                overflow.append(windows)

        masks = None
        if opts.padding or opts.return_attention_mask:
            width = opts.padding_width(rows)
            pad_id, side = self.tokenizer.pad_token_id, self.tokenizer.padding_side
            masks = []
            for i, row in enumerate(rows):
                rows[i], mask = row.pad_and_mask(width, pad_id, side)
                masks.append(mask)
        ids = [row.ids for row in rows]
        types = [row.type_ids for row in rows] if opts.return_token_type_ids else None
        offsets = [row.offsets for row in rows] if opts.return_offsets else None
        return self._pack(ids, types, offsets, masks, overflow)

    def _pack(self, ids, types, offsets, mask, overflow, as_iter=False):
        opts = self.opts
        out = {'input_ids': ids}
        if opts.return_token_type_ids:
            out['token_type_ids'] = types
        if mask is not None:
            out['attention_mask'] = mask
        if opts.return_offsets and offsets is not None:
            out['offset_mapping'] = offsets
        if opts.return_tensors is not None:
            out = {k: _to_tensor(v, opts.return_tensors) for k, v in out.items()}
        if opts.return_overflowing_tokens:
            out['overflowing_tokens'] = overflow
        if opts.return_dict or opts.return_tensors is not None:
            return out
        if len(out) == 1:
            return iter(ids) if as_iter else ids
        return tuple(out.values())


def _to_tensor(data, return_tensors):
    if return_tensors is None or data is None:
        return data
    arr = np.asarray(data, dtype=np.int64)
    if return_tensors in ('np', 'numpy'):
        return arr
    if return_tensors in ('pt', 'torch'):
        import torch
        return torch.as_tensor(arr)
    raise ValueError("return_tensors must be None, 'np'/'numpy', or 'pt'/'torch'")


# [6] Text assembly: chat templates and fill-in-the-middle

_ENCODE_KEYS = frozenset(_Options.__dataclass_fields__) | {
    'add_bos', 'add_eos', 'alpha', 'iter', 'split_special_tokens', 'allowed_special',
    'disallowed_special'
}


class _GenText(str):
    pass


@lru_cache(maxsize=1)
def _get_generation_extension():
    from jinja2 import nodes
    from jinja2.ext import Extension

    class GenerationExtension(Extension):
        tags = {'generation'}

        def parse(self, parser):
            self.environment.has_generation_tag = True
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
            block = nodes.CallBlock(self.call_method('_mark', lineno=lineno), [], [], body)
            return block.set_lineno(lineno)

        def _mark(self, caller):
            return _GenText(caller())

    return GenerationExtension


@lru_cache(maxsize=32)
def _compile_chat_template(template):
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from jinja2.exceptions import TemplateError
    except ImportError as e:
        raise ImportError("string chat_template requires jinja2 (`pip install jinja2`)") from e

    def raise_exception(msg):
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True,
                                        lstrip_blocks=True,
                                        extensions=[_get_generation_extension()])
    env.filters['tojson'] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.globals.update(raise_exception=raise_exception, strftime_now=time.strftime)
    return env.from_string(template), getattr(env, 'has_generation_tag', False)


def _render_chat(template, messages, add_generation_prompt, want_mask, kwargs):
    if callable(template):
        if want_mask:
            raise ValueError('return_assistant_tokens_mask requires a Jinja2 string template')
        return template(messages, add_generation_prompt=add_generation_prompt, **kwargs), []

    tmpl, has_generation = _compile_chat_template(template)
    if want_mask and not has_generation:
        raise ValueError('chat_template has no {% generation %} blocks')
    ctx = dict(messages=messages,
               add_generation_prompt=add_generation_prompt,
               bos_token=BUILTIN_TOKENS[BOS_ID],
               eos_token=BUILTIN_TOKENS[EOS_ID],
               **kwargs)
    if not want_mask:
        return tmpl.render(**ctx), []
    chunks, spans, pos = [], [], 0
    for chunk in tmpl.generate(**ctx):
        if type(chunk) is _GenText and chunk:
            spans.append((pos, pos + len(chunk)))
        chunks.append(chunk)
        pos += len(chunk)
    return ''.join(chunks), spans


def _assistant_mask(offsets, spans, return_tensors):
    offsets = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    starts, ends = offsets.T
    mask = np.zeros(len(offsets), dtype=np.int64)
    for start, end in spans:
        mask |= (ends > starts) & (starts < end) & (ends > start)
    return _to_tensor(mask.tolist(), return_tensors)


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


# [7] Incremental UTF-8 decoding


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
