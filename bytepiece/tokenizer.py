"""Tokenizer front end wrapping the C++ Double-Array Trie engine.
Provides deterministic Viterbi and perfect-sampling encoding, zero-copy NumPy batching,
offsets, truncation/padding, chat templates, streaming decode, and binary mmap loading.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/9768
- https://kexue.fm/archives/9811
"""

from __future__ import annotations

import os
import json
import math
import time
import mmap as _mmap
import unicodedata
from builtins import iter as _iter
from base64 import b64decode, b64encode
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _core, converters
from .pipeline import (TemplateProcessor, FIMProcessor, IncrementalDecoder, _Encoded,
                       _added_entries, _assign_ids)

BINARY_MAGIC = b'BPC20002'
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
FIRST_PIECE_ID = 3
NUM_BYTES = 256
_DICT_KEYS = frozenset(('padding', 'truncation', 'return_tensors', 'return_dict',
                        'return_attention_mask', 'return_token_type_ids'))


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

    @property
    def truncate_to(self) -> int | None:
        return None if self.truncation is False else self.max_length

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


_ENCODE_KEYS = frozenset(_Options.__dataclass_fields__) | {
    'add_bos', 'add_eos', 'alpha', 'iter', 'split_special_tokens', 'allowed_special',
    'disallowed_special'
}


def _align_nfc_chars(orig, norm):
    mapping, i, j = [], 0, 0
    while i < len(orig) and j < len(norm):
        if orig[i] == norm[j]:
            mapping.append((i, i + 1))
            i += 1
            j += 1
            continue
        for k in range(1, min(32, len(orig) - i) + 1):
            sub = unicodedata.normalize('NFC', orig[i:i + k])
            if sub and norm.startswith(sub, j):
                mapping.extend([(i, i + k)] * len(sub))
                i += k
                j += len(sub)
                break
        else:
            mapping.append((i, i + 1))
            i += 1
            j += 1
    return mapping + [(len(orig), len(orig))] * (len(norm) - j)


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


def _split_overflow(seq, max_length, stride, side='right'):
    step, n = max_length - stride, len(seq)
    if side == 'left':
        first, rest, end = seq[n - max_length:], [], n - step
        while end > 0:
            rest.append(seq.ids[max(0, end - max_length):end])
            if end <= max_length:
                break
            end -= step
        return first, rest
    last = (n - max_length + step - 1) // step * step
    return seq[:max_length], [seq.ids[s:s + max_length] for s in range(step, last + 1, step)]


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


def _pack_output(seq, overflowing, opts, iter=False, mask=None):
    out = {'input_ids': seq.ids}
    if opts.return_token_type_ids:
        out['token_type_ids'] = seq.type_ids
    if opts.return_attention_mask:
        out['attention_mask'] = mask if mask is not None else [1] * len(seq.ids)
    if opts.return_offsets and seq.offsets is not None:
        out['offset_mapping'] = seq.offsets
    if opts.return_overflowing_tokens:
        out['overflowing_tokens'] = overflowing or []
    if opts.return_dict or opts.return_tensors is not None:
        return {
            k: _to_tensor(v, opts.return_tensors) if k != 'overflowing_tokens' else v
            for k, v in out.items()
        }
    if len(out) == 1:
        return _iter(seq.ids) if iter else seq.ids
    return tuple(out.values())


def _merge_counts(items):
    counts = {}
    for p, c in items:
        if isinstance(c, bool):
            raise ValueError('piece counts must be numeric, not bool')
        p = p.encode() if isinstance(p, str) else p
        counts[p] = counts.get(p, 0) + c
    return counts


_GENERATION_EXT = None


class _GenText(str):
    pass


def _get_generation_extension():
    global _GENERATION_EXT
    if _GENERATION_EXT is None:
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

        _GENERATION_EXT = GenerationExtension
    return _GENERATION_EXT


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


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _load_model_file(path, mmap=None):
    with open(path, 'rb') as f:
        if f.read(8) != BINARY_MAGIC:
            return None
        f.seek(0)
        return f.read() if mmap is False else _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)


_c_encode = _core.CoreTokenizer.encode
_c_encode_batch = _core.CoreTokenizer.encode_batch
_c_encode_flat = _core.CoreTokenizer.encode_batch_flat


class Tokenizer(_core.CoreTokenizer):
    """Byte-based Unigram tokenizer backed by a C++ Double-Array Trie."""

    _DEFAULTS = dict(chat_template=None,
                     post_processor=None,
                     padding_side='right',
                     truncation_side='right',
                     pad_token_id=PAD_ID,
                     bos_token_id=BOS_ID,
                     eos_token_id=EOS_ID)

    def __init__(self,
                 pieces=None,
                 seed: int | None = None,
                 mmap: bool | None = None,
                 drop_dead: bool = False,
                 **config):
        self._init_config(**config)
        if isinstance(pieces, (str, os.PathLike)):
            path = os.fspath(pieces)
            buf = _load_model_file(path, mmap)
            pieces = buf if buf is not None else _read_json(path)
        elif hasattr(pieces, 'read') and not isinstance(pieces, _mmap.mmap):
            pieces = json.load(pieces)
        if isinstance(pieces, (bytes, bytearray, _mmap.mmap)):
            if drop_dead:
                raise ValueError('drop_dead=True requires a piece-count dict')
            self._load_buffer(bytes(pieces) if isinstance(pieces, bytearray) else pieces)
        else:
            if pieces is None and not drop_dead:
                pieces = {bytes([i]): 1 for i in range(NUM_BYTES)}
            super().__init__(self._build_items(pieces, drop_dead=drop_dead))
        self.set_seed(seed)

    def _init_config(self, **kwargs):
        if unknown := kwargs.keys() - self._DEFAULTS.keys():
            raise TypeError(f'unexpected tokenizer config: {unknown}')
        cfg = {**self._DEFAULTS, **kwargs}
        for key in ('padding_side', 'truncation_side'):
            if cfg[key] not in ('right', 'left'):
                raise ValueError(f"{key} must be 'right' or 'left'")
        for key, fixed in (('bos_token_id', BOS_ID), ('eos_token_id', EOS_ID)):
            if cfg[key] != fixed:
                raise ValueError(f'fixed built-in IDs 0=<pad>, 1=<bos>, 2=<eos>; '
                                 f'{key} must be {fixed}')
        self.__dict__.update(cfg)

    @staticmethod
    def _build_items(pieces, drop_dead=False):
        if not isinstance(pieces, dict):
            msg = ('drop_dead=True requires a piece-count dict'
                   if drop_dead else 'pieces must be a {piece: count} dict')
            raise ValueError(msg)
        vals = next(iter(pieces.values()), None)
        if isinstance(vals, (list, tuple)):
            decoded = [(b64decode(k) if isinstance(k, str) else k, int(v[0]), v[-1])
                       for k, v in pieces.items()]
            counts = None
        else:
            counts = _merge_counts(pieces.items())
            pairs = sorted(counts.items(), key=lambda t: (len(t[0]), t[0]))
            decoded = [(p, i + FIRST_PIECE_ID, c) for i, (p, c) in enumerate(pairs)]
        if any(isinstance(c, bool) or not 0 < c < float('inf') for _, _, c in decoded):
            raise ValueError('piece counts must be positive and finite')
        has_counts = all(
            isinstance(c, (int, np.integer)) and not isinstance(c, bool) for _, _, c in decoded)
        if drop_dead:
            if not has_counts:
                raise ValueError('drop_dead=True requires positive integer counts')
            if counts is None:
                counts = _merge_counts((p, c) for p, _, c in decoded)
            pruned = sorted(_core.unigram_prune(counts), key=lambda t: (len(t[0]), t[0]))
            decoded = [(p, i + FIRST_PIECE_ID, c) for i, (p, c) in enumerate(pruned)]
            has_counts = True
        if not decoded:
            return []
        log_total = math.log(sum(c for _, _, c in decoded))
        return [(p, i, math.log(c) - log_total, int(c) if has_counts else 0) for p, i, c in decoded]

    @classmethod
    def from_bytes(cls, data, seed: int | None = None, **config) -> Tokenizer:
        return cls(data, seed=seed, **config)

    @classmethod
    def load_mmap(cls, path: str | os.PathLike, **config) -> Tokenizer:
        buf = _load_model_file(path, mmap=True)
        if buf is None:
            raise ValueError(f'not a binary BytePiece model: {path}')
        return cls.from_bytes(buf, **config)

    def save(self, path: str | os.PathLike, format: str | None = None) -> None:
        """Save as native binary (.bpk) or human-readable JSON (.json)."""
        if format not in (None, 'binary', 'json'):
            raise ValueError("format must be None, 'binary', or 'json'")
        if format == 'json' or (format is None and str(path).endswith('.json')):
            lines = []
            for i in range(FIRST_PIECE_ID, self.vocab_size):
                p = self.id_to_piece(i)
                if isinstance(p, bytes) and p:
                    key = b64encode(p).decode()
                    c = self.piece_count(p) or math.exp(self.piece_score(p))
                    val = [i, p.decode('utf-8', errors='replace'), c]
                    lines.append(f'  {json.dumps(key)}: {json.dumps(val, ensure_ascii=False)}')
            Path(path).write_text('{\n' + ',\n'.join(lines) + '\n}\n', encoding='utf-8')
        else:
            Path(path).write_bytes(self.to_bytes())

    def _config_dict(self, for_json=False):
        cfg = {k: getattr(self, k) for k in self._DEFAULTS}
        if for_json and isinstance(cfg['post_processor'], TemplateProcessor):
            pp = cfg['post_processor']
            cfg['post_processor'] = dict(single=pp.single,
                                         pair=pp.pair,
                                         special_tokens=pp.special_tokens)
        if not isinstance(cfg['chat_template'], str):
            cfg['chat_template'] = None
        return cfg

    def __reduce__(self):
        return self.__class__, (self.to_bytes(), ), self._config_dict()

    def __setstate__(self, config):
        self.__dict__.update(config)

    def save_pretrained(self, directory: str | os.PathLike, save_hf: bool = False) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.save(d / 'bytepiece.bpk')
        cfg = {'model_type': 'bytepiece', **self._config_dict(for_json=True)}
        (d / 'tokenizer_config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                                 encoding='utf-8')
        if save_hf:
            self.convert_to_hf(str(d / 'tokenizer.json'))

    @classmethod
    def from_pretrained(cls, directory: str | os.PathLike) -> Tokenizer:
        d = Path(directory)
        cfg_path = d / 'tokenizer_config.json'
        cfg = _read_json(cfg_path) if cfg_path.exists() else {}
        cfg.pop('model_type', None)
        if isinstance(cfg.get('post_processor'), dict):
            cfg['post_processor'] = TemplateProcessor(**cfg['post_processor'])
        return cls.load_mmap(d / 'bytepiece.bpk', **cfg)

    def get_special_tokens(self):
        return [(c, tid, ls, rs) for c, tid, ls, rs, _, sp in self.get_added_tokens() if sp]

    @property
    def special_tokens(self) -> dict[str, int]:
        added = {content: tid for content, tid, _, _ in self.get_special_tokens()}
        return {'<pad>': PAD_ID, '<bos>': BOS_ID, '<eos>': EOS_ID, **added}

    @property
    def all_special_ids(self) -> list[int]:
        return list(self.special_tokens.values())

    def add_tokens(self,
                   tokens,
                   lstrip: bool = False,
                   rstrip: bool = False,
                   atomic: bool = True,
                   special: bool = False) -> int:
        """Register added tokens from str/AddedToken, a list, or a {content: id} dict."""
        entries = _added_entries(tokens, lstrip, rstrip, atomic, special)
        old = self.get_added_tokens()
        specs, added = _assign_ids(entries, old, self.vocab_size)
        if added and [tuple(e) for e in specs] != old:
            self._set_added_tokens([tuple(e) for e in specs])
        return len(added)

    def add_special_tokens(self,
                           tokens,
                           lstrip: bool = False,
                           rstrip: bool = False,
                           atomic: bool = True) -> int:
        """Register control tokens (atomic=True, special=True)."""
        return self.add_tokens(tokens, lstrip=lstrip, rstrip=rstrip, atomic=atomic, special=True)

    def _early_truncate_length(self, opts, add_bos, add_eos, is_pair):
        if opts.truncate_to is None or self.truncation_side != 'right' or opts.return_overflowing_tokens:
            return None
        added = int(add_bos) + int(add_eos)
        if isinstance(self.post_processor, TemplateProcessor):
            added += self.post_processor.num_added_tokens(is_pair)
        if opts.truncate_to < added:
            return None
        return opts.truncate_to - added

    def _apply_pipeline(self, text, raw, opts, pair=None, raw_pair=None):

        def to_enc(src, val):
            ids, offs = val if isinstance(val, tuple) else (val, None)
            if offs is not None and opts.offset_type == 'char':
                offs = _byte_offsets_to_char_offsets(src, offs)
            return _Encoded(ids, [0] * len(ids), offs)

        enc_a = to_enc(text, raw)
        enc_b = to_enc(pair, raw_pair) if raw_pair is not None else None
        pp = self.post_processor
        if isinstance(pp, TemplateProcessor):
            enc = pp(enc_a, enc_b, self.special_tokens)
        elif pp is not None:
            ids = pp(enc_a.ids, enc_b.ids if enc_b else None)
            enc = _Encoded(ids, [0] * len(ids), enc_a.offsets)
        elif enc_b is not None:
            enc = enc_a + enc_b
            enc.type_ids = [0] * len(enc_a) + [1] * len(enc_b)
        else:
            enc = enc_a
        overflowing, limit = None, opts.truncate_to
        if limit is not None and len(enc) > limit:
            if opts.return_overflowing_tokens:
                enc, overflowing = _split_overflow(enc, limit, opts.stride, self.truncation_side)
            else:
                enc = enc[-limit:] if self.truncation_side == 'left' and limit else enc[:limit]
        return enc, overflowing

    def encode(self, text, add_bos=False, add_eos=False, alpha=-1, iter=False, **kwargs):
        if self.post_processor is None:
            if not kwargs:
                return _c_encode(self, text, add_bos, add_eos, alpha, iter)
            if kwargs.get('return_offsets') and kwargs.keys() <= {'return_offsets', 'offset_type'}:
                ot = kwargs.get('offset_type', 'char')
                if ot in ('char', 'byte'):
                    raw = _c_encode(self,
                                    text,
                                    add_bos,
                                    add_eos,
                                    alpha,
                                    iter,
                                    return_offsets=True,
                                    char_offsets=(ot == 'char'))
                    if raw is not NotImplemented:
                        return raw
        return self._encode_with_options(text,
                                         add_bos=add_bos,
                                         add_eos=add_eos,
                                         alpha=alpha,
                                         iter=iter,
                                         **kwargs)

    def encode_pair(self, text, text_pair, **kwargs):
        return self._encode_with_options(text, text_pair, **kwargs)

    def _encode_with_options(self, text, pair=None, **kwargs):
        opts = _Options.pop_from(kwargs)
        add_bos, add_eos = kwargs.pop('add_bos', False), kwargs.pop('add_eos', False)
        alpha, as_iter = kwargs.pop('alpha', -1), kwargs.pop('iter', False)
        c_max = self._early_truncate_length(opts, add_bos, add_eos, pair is not None)
        c_opts = dict(return_offsets=opts.return_offsets, max_length=c_max, alpha=alpha, **kwargs)
        raw = _c_encode(self, text, add_bos=add_bos, add_eos=add_eos, **c_opts)
        raw_pair = _c_encode(self, pair, **c_opts) if pair is not None else None
        enc, overflowing = self._apply_pipeline(text, raw, opts, pair, raw_pair)
        return _pack_output(enc, overflowing, opts, iter=as_iter)

    def encode_batch(self, texts, add_bos=False, add_eos=False, alpha=-1, num_threads=-1, **kwargs):
        if self.post_processor is None:
            if not kwargs:
                return _c_encode_batch(self, texts, add_bos, add_eos, alpha, num_threads)
            if kwargs.get('return_offsets') and kwargs.keys() <= {'return_offsets', 'offset_type'}:
                ot = kwargs.get('offset_type', 'char')
                if ot in ('char', 'byte'):
                    texts = list(texts)
                    raw = _c_encode_batch(self,
                                          texts,
                                          add_bos,
                                          add_eos,
                                          alpha,
                                          num_threads,
                                          return_offsets=True,
                                          char_offsets=(ot == 'char'))
                    if raw is not NotImplemented:
                        return raw
        opts = _Options.pop_from(kwargs)
        texts = list(texts)
        c_max = self._early_truncate_length(opts, add_bos, add_eos, False)
        c_opts = dict(return_offsets=opts.return_offsets, max_length=c_max, **kwargs)
        res = _c_encode_batch(self, texts, add_bos, add_eos, alpha, num_threads, **c_opts)
        batch_ids, batch_offs = res if opts.return_offsets else (res, [None] * len(res))
        pairs = [
            self._apply_pipeline(t, (i, o) if opts.return_offsets else i, opts)
            for t, i, o in zip(texts, batch_ids, batch_offs)
        ]
        encs = [p[0] for p in pairs]
        batch_over = [p[1] or [] for p in pairs]
        masks = None
        if opts.padding:
            if opts.padding == 'max_length' and opts.max_length is None:
                raise ValueError("padding='max_length' requires max_length")
            longest = max(map(len, encs), default=0)
            target = opts.max_length if opts.padding == 'max_length' else longest
            if (m := opts.pad_to_multiple_of) and target % m:
                target += m - target % m
            masks = []
            for e in encs:
                pad = [0] * max(0, target - len(e))
                masks.append(pad + [1] * len(e) if self.padding_side == 'left' else [1] * len(e) +
                             pad)
            encs = [e.padded(target, self.pad_token_id, self.padding_side) for e in encs]
            opts.return_attention_mask = True
        batch_enc = _Encoded([e.ids for e in encs], [e.type_ids for e in encs],
                             [e.offsets for e in encs] if opts.return_offsets else None)
        return _pack_output(batch_enc, batch_over, opts, mask=masks)

    def __call__(self, text, text_pair=None, **kwargs):
        if isinstance(text, (list, tuple)) and text_pair is None:
            kwargs.setdefault('return_dict', True)
            kwargs.setdefault('return_attention_mask', True)
            return self.encode_batch(text, **kwargs)
        if text_pair is None and self.post_processor is None and not _DICT_KEYS & kwargs.keys():
            return self.encode(text, **kwargs)
        kwargs.setdefault('return_dict', True)
        kwargs.setdefault('return_attention_mask', True)
        return self._encode_with_options(text, text_pair, **kwargs)

    def encode_fim(self, prefix, suffix, middle=None, fim_processor=None, **kwargs):
        proc = (fim_processor or FIMProcessor()).register(self)
        return self.encode(proc.build(prefix, suffix, middle), **kwargs)

    def apply_chat_template(self,
                            messages: list[dict],
                            chat_template=None,
                            add_generation_prompt: bool = False,
                            tokenize: bool = True,
                            return_assistant_tokens_mask: bool = False,
                            **kwargs):
        template = chat_template if chat_template is not None else self.chat_template
        if template is None:
            raise ValueError('no chat_template provided')
        if return_assistant_tokens_mask and not tokenize:
            raise ValueError('return_assistant_tokens_mask requires tokenize=True')
        encode_kwargs = {k: v for k, v in kwargs.items() if k in _ENCODE_KEYS}
        template_kwargs = {k: v for k, v in kwargs.items() if k not in _ENCODE_KEYS}
        spans = []
        if callable(template):
            if return_assistant_tokens_mask:
                raise ValueError('return_assistant_tokens_mask requires a Jinja2 string template')
            rendered = template(messages,
                                add_generation_prompt=add_generation_prompt,
                                **template_kwargs)
        else:
            tmpl, has_generation = _compile_chat_template(template)
            if return_assistant_tokens_mask and not has_generation:
                raise ValueError('chat_template has no {% generation %} blocks')
            ctx = dict(messages=messages,
                       add_generation_prompt=add_generation_prompt,
                       bos_token='<bos>',
                       eos_token='<eos>',
                       **template_kwargs)
            if not return_assistant_tokens_mask:
                rendered = tmpl.render(**ctx)
            else:
                chunks, pos = list(tmpl.generate(**ctx)), 0
                for chunk in chunks:
                    if type(chunk) is _GenText:
                        spans.append((pos, pos + len(chunk)))
                    pos += len(chunk)
                rendered = ''.join(chunks)
        if not tokenize:
            return rendered
        if not return_assistant_tokens_mask:
            return self.encode(rendered, **encode_kwargs)
        out = self(rendered, return_offsets=True, return_dict=True, **encode_kwargs)
        offs = np.asarray(out.pop('offset_mapping'), dtype=np.int64).reshape(-1, 2)
        mask = np.zeros(len(offs), dtype=np.int64)
        for gs, ge in spans:
            mask |= (offs[:, 1] > offs[:, 0]) & (offs[:, 0] < ge) & (offs[:, 1] > gs)
        out['assistant_masks'] = _to_tensor(mask.tolist(), encode_kwargs.get('return_tensors'))
        return out

    def stream_decoder(self, skip_special_tokens: bool = True, errors: str = 'replace'):
        return IncrementalDecoder(self, skip_special_tokens, errors)

    def decode_stream(self,
                      ids,
                      skip_special_tokens: bool = True,
                      errors: str = 'replace',
                      flush: bool = True):
        decoder = self.stream_decoder(skip_special_tokens, errors)
        for token_id in ids:
            if chunk := decoder.decode(token_id):
                yield chunk
        if flush and (tail := decoder.flush()):
            yield tail

    def encode_batch_flat(self,
                          texts,
                          add_bos=False,
                          add_eos=False,
                          alpha=-1,
                          num_threads=-1,
                          **kwargs) -> tuple[np.ndarray, np.ndarray]:
        """Encode a batch into a flat int32 array and int64 offsets (zero-copy)."""
        buf, off_buf = _c_encode_flat(self, texts, add_bos, add_eos, alpha, num_threads, **kwargs)
        return np.frombuffer(buf, dtype=np.int32), np.frombuffer(off_buf, dtype=np.int64)

    def convert_to_sentencepiece(self, path: str | os.PathLike) -> None:
        converters.to_sentencepiece(self, str(path))

    def to_hf_tokenizer(self):
        """Convert to a lossless HuggingFace `tokenizers.Tokenizer` (Unigram)."""
        return converters.to_hf_tokenizer(self)

    def convert_to_hf(self, path: str | os.PathLike) -> None:
        self.to_hf_tokenizer().save(str(path))

    def to_transformers(self, **kwargs):
        """Wrap as a `transformers.PreTrainedTokenizerFast` for LLM pipelines."""
        return converters.to_transformers(self, **kwargs)
