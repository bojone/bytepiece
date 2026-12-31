"""Tokenizer front end wrapping the C++ Double-Array Trie engine.
Provides deterministic Viterbi and perfect-sampling encoding, zero-copy NumPy batching,
offsets, truncation/padding, chat templates, streaming decode, and binary mmap loading.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/9768
- https://kexue.fm/archives/9811
"""

from __future__ import annotations

import json
import math
import mmap as _mmap
import os
from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np

from . import _core, converters
from .pipeline import (PAD_ID, BOS_ID, EOS_ID, FIRST_PIECE_ID, _BUILTIN_IDS, FIMProcessor,
                       IncrementalDecoder, TemplateProcessor, _Pipeline, _added_entries,
                       _assign_ids, _number_pieces, _ENCODE_KEYS, _render_chat, _assistant_mask,
                       _byte_offsets_to_char_offsets)

BINARY_MAGIC = b'BPC20002'
NUM_BYTES = 256
_DICT_KEYS = frozenset(('padding', 'truncation', 'return_tensors', 'return_dict',
                        'return_attention_mask', 'return_token_type_ids'))

_c_encode = _core.CoreTokenizer.encode
_c_encode_batch = _core.CoreTokenizer.encode_batch
_c_encode_flat = _core.CoreTokenizer.encode_batch_flat

# [1] Model inputs: counts, JSON or a binary buffer


def _merge_counts(items):
    counts = {}
    for p, c in items:
        if isinstance(c, bool):
            raise ValueError('piece counts must be numeric, not bool')
        p = p.encode() if isinstance(p, str) else p
        counts[p] = counts.get(p, 0) + c
    return counts


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _load_model_file(path, mmap=None):
    with open(path, 'rb') as f:
        if f.read(8) != BINARY_MAGIC:
            return None
        f.seek(0)
        return f.read() if mmap is False else _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)


class Tokenizer(_core.CoreTokenizer):
    """Byte-based Unigram tokenizer backed by a C++ Double-Array Trie."""

    # [2] Initialization and vocabulary construction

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
            decoded = list(_number_pieces(counts.items()))
        if any(isinstance(c, bool) or not 0 < c < math.inf for _, _, c in decoded):
            raise ValueError('piece counts must be positive and finite')
        has_counts = all(isinstance(c, (int, np.integer)) for _, _, c in decoded)
        if drop_dead:
            if not has_counts:
                raise ValueError('drop_dead=True requires positive integer counts')
            if counts is None:
                counts = _merge_counts((p, c) for p, _, c in decoded)
            decoded = list(_number_pieces(_core.unigram_prune(counts)))
        if not decoded:
            return []
        log_total = math.log(sum(c for _, _, c in decoded))
        return [(p, i, math.log(c) - log_total, int(c) if has_counts else 0) for p, i, c in decoded]

    # [3] Persistence: binary, JSON, pickle and pretrained directories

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

    # [4] Registered tokens

    def get_special_tokens(self):
        return [(c, tid, ls, rs) for c, tid, ls, rs, _, sp in self.get_added_tokens() if sp]

    @property
    def special_tokens(self) -> dict[str, int]:
        added = {content: tid for content, tid, _, _ in self.get_special_tokens()}
        return {**_BUILTIN_IDS, **added}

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
        if added and specs != old:
            self._set_added_tokens(specs)
        return len(added)

    def add_special_tokens(self,
                           tokens,
                           lstrip: bool = False,
                           rstrip: bool = False,
                           atomic: bool = True) -> int:
        """Register control tokens (atomic=True, special=True)."""
        return self.add_tokens(tokens, lstrip=lstrip, rstrip=rstrip, atomic=atomic, special=True)

    # [5] Encoding: native fast paths and structured requests

    @staticmethod
    def _native_offset_type(kwargs):
        if kwargs.get('return_offsets') and kwargs.keys() <= {'return_offsets', 'offset_type'}:
            mode = kwargs.get('offset_type', 'char')
            if mode in ('char', 'byte'):
                return mode
        return None

    def encode(self, text, add_bos=False, add_eos=False, alpha=-1, iter=False, **kwargs):
        """Encode one text, optionally with offsets, sampling or structured output."""
        if self.post_processor is None:
            if not kwargs:
                return _c_encode(self, text, add_bos, add_eos, alpha, iter)
            if mode := self._native_offset_type(kwargs):
                raw = _c_encode(self,
                                text,
                                add_bos,
                                add_eos,
                                alpha,
                                iter,
                                return_offsets=True,
                                char_offsets=(mode == 'char'))
                if raw is not NotImplemented:
                    return raw
        return self._encode_with_options(text,
                                         add_bos=add_bos,
                                         add_eos=add_eos,
                                         alpha=alpha,
                                         iter=iter,
                                         **kwargs)

    def encode_pair(self, text, text_pair, **kwargs):
        """Encode two texts with the configured pair template and truncation policy."""
        return self._encode_with_options(text, text_pair, **kwargs)

    def _encode_with_options(self, text, pair=None, **kwargs):
        add_bos, add_eos = kwargs.pop('add_bos', False), kwargs.pop('add_eos', False)
        as_iter = kwargs.pop('iter', False)
        pipeline = _Pipeline(self, kwargs, add_bos, add_eos, paired=pair is not None)
        raw = _c_encode(self, text, add_bos=add_bos, add_eos=add_eos, **pipeline.native)
        raw_pair = _c_encode(self, pair, **pipeline.native) if pair is not None else None
        return pipeline.single(text, raw, pair, raw_pair, as_iter)

    def encode_batch(self, texts, add_bos=False, add_eos=False, alpha=-1, num_threads=-1, **kwargs):
        """Encode an iterable in input order, padding only after per-row processing."""
        if self.post_processor is None:
            if not kwargs:
                return _c_encode_batch(self, texts, add_bos, add_eos, alpha, num_threads)
            if mode := self._native_offset_type(kwargs):
                # NFC realignment may need to replay a one-shot iterable in Python.
                texts = list(texts)
                raw = _c_encode_batch(self,
                                      texts,
                                      add_bos,
                                      add_eos,
                                      alpha,
                                      num_threads,
                                      return_offsets=True,
                                      char_offsets=(mode == 'char'))
                if raw is not NotImplemented:
                    return raw
        pipeline = _Pipeline(self, kwargs, add_bos, add_eos)
        if not isinstance(texts, (tuple, list)):
            texts = list(texts)
        raw = _c_encode_batch(self, texts, add_bos, add_eos, alpha, num_threads, **pipeline.native)
        return pipeline.batch(texts, raw)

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

    def __call__(self, text, text_pair=None, **kwargs):
        batch = text_pair is None and isinstance(text, (list, tuple))
        if not batch and text_pair is None and self.post_processor is None and _DICT_KEYS.isdisjoint(
                kwargs):
            return self.encode(text, **kwargs)
        kwargs.setdefault('return_dict', True)
        kwargs.setdefault('return_attention_mask', True)
        if batch:
            return self.encode_batch(text, **kwargs)
        return self._encode_with_options(text, text_pair, **kwargs)

    # [6] Text assembly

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
        """Render a chat, optionally encoding it and marking assistant tokens."""
        template = chat_template if chat_template is not None else self.chat_template
        if template is None:
            raise ValueError('no chat_template provided')
        if return_assistant_tokens_mask and not tokenize:
            raise ValueError('return_assistant_tokens_mask requires tokenize=True')
        encode_kwargs = {k: v for k, v in kwargs.items() if k in _ENCODE_KEYS}
        template_kwargs = {k: v for k, v in kwargs.items() if k not in _ENCODE_KEYS}
        rendered, spans = _render_chat(template, messages, add_generation_prompt,
                                       return_assistant_tokens_mask, template_kwargs)
        if not tokenize:
            return rendered
        if not return_assistant_tokens_mask:
            return self.encode(rendered, **encode_kwargs)
        keep_offsets = encode_kwargs.get('return_offsets')
        encode_kwargs.update(return_offsets=True, return_dict=True)
        out = self(rendered, **encode_kwargs)
        offsets = out['offset_mapping'] if keep_offsets else out.pop('offset_mapping')
        if encode_kwargs.get('offset_type') == 'byte':
            offsets = _byte_offsets_to_char_offsets(rendered, offsets)
        out['assistant_masks'] = _assistant_mask(offsets, spans, encode_kwargs.get('return_tensors'))
        return out

    # [7] Streaming decode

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

    # [8] External formats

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
