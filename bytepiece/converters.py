"""Exporters bridging BytePiece vocabularies to external tokenization ecosystems.
Converts models losslessly to HuggingFace tokenizers (ByteLevel Unigram), Transformers
PreTrainedTokenizerFast, and SentencePiece with full 256-byte fallback coverage.

Blogs:
- https://kexue.fm/archives/9752
"""

from .pipeline import BOS_ID, BUILTIN_TOKENS, EOS_ID, FIRST_PIECE_ID, PAD_ID

# [1] Vocabulary traversal in token ID order


def _iter_pieces(tok, start=0):
    added = {tid: at for _, tid, _, _, at, _ in tok.get_added_tokens()}
    for i in range(start, tok.vocab_size):
        p = tok.id_to_piece(i)
        if i < FIRST_PIECE_ID or i in added:
            yield i, p, 0.0, added.get(i, False)
        elif not p:
            yield i, None, 0.0, None
        else:
            yield i, p, tok.piece_score(p), None


# [2] SentencePiece


def to_sentencepiece(tok, path):
    try:
        from sentencepiece.sentencepiece_model_pb2 import TrainerSpec, NormalizerSpec, ModelProto
    except ImportError as e:
        raise ImportError('convert_to_sentencepiece requires `sentencepiece` and `protobuf` '
                          '(`pip install sentencepiece protobuf`)') from e
    SP = ModelProto.SentencePiece
    byte_names = {b: f'<0x{b:02X}>' for b in range(256)}
    seen = {'<unk>', '<s>', '</s>', *byte_names.values()}
    pieces = [
        SP(piece='<unk>', score=0, type=SP.UNKNOWN),
        SP(piece='<s>', score=0, type=SP.CONTROL),
        SP(piece='</s>', score=0, type=SP.CONTROL),
    ]
    bytes_done = set()

    def unused_slot(i):
        name = f'<unused_{i}>'
        while name in seen:
            name += '_'
        seen.add(name)
        return SP(piece=name, score=0, type=SP.UNUSED)

    byte_pieces = []
    for i, p, score, atomic in _iter_pieces(tok, FIRST_PIECE_ID):
        if atomic is not None:
            name = p.replace(' ', '▁')
            if name in seen:
                raise ValueError(f'added token {p!r} conflicts with a SentencePiece piece name')
            seen.add(name)
            sp_type = SP.USER_DEFINED if atomic else SP.CONTROL
            pieces.append(SP(piece=name, score=0, type=sp_type))
            continue
        if p is not None and len(p) == 1:
            bytes_done.add(p[0])
            byte_pieces.append(SP(piece=byte_names[p[0]], score=-100, type=SP.BYTE))
        if p is None:
            pieces.append(unused_slot(i))
            continue
        try:
            name = p.decode('utf-8').replace(' ', '▁')
        except UnicodeDecodeError:
            name = None
        if name is None or '\x00' in name or name in seen:
            pieces.append(unused_slot(i))
        else:
            seen.add(name)
            pieces.append(SP(piece=name, score=score))
    if '▁' not in seen:
        pieces.append(SP(piece='▁', score=-100.0))
    for b in range(256):
        if b not in bytes_done:
            byte_pieces.append(SP(piece=byte_names[b], score=-100, type=SP.BYTE))
    all_pieces = pieces + byte_pieces
    trainer = TrainerSpec(model_type=1,
                          vocab_size=len(all_pieces),
                          split_by_unicode_script=False,
                          split_by_whitespace=False,
                          byte_fallback=True)
    norm = NormalizerSpec(name='identity', add_dummy_prefix=False, remove_extra_whitespaces=False)
    model = ModelProto(pieces=all_pieces, trainer_spec=trainer, normalizer_spec=norm)
    with open(path, 'wb') as f:
        f.write(model.SerializeToString())


# [3] Hugging Face ByteLevel Unigram


def gpt2_bytes_to_unicode() -> dict:
    """Preserve printable bytes and map the others to consecutive code points above 255."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {b: chr(b) for b in printable}
    rest = [b for b in range(256) if b not in table]
    table.update((b, chr(i)) for i, b in enumerate(rest, 256))
    return table


def to_hf_tokenizer(tok):
    try:
        from tokenizers.pre_tokenizers import ByteLevel
    except ImportError as e:
        raise ImportError('Hugging Face export requires ByteLevel: pip install "tokenizers<1"') from e
    from tokenizers import (Tokenizer as HFTokenizer, AddedToken as HFAddedToken, models,
                            normalizers, decoders)
    b2u = gpt2_bytes_to_unicode()
    vocab = []
    for i, p, score, atomic in _iter_pieces(tok):
        if atomic is not None:
            vocab.append((p, score))
        elif p is None:
            vocab.append((f'<unused_{i}>', -100.0))
        else:
            vocab.append((''.join(b2u[b] for b in p), score))
    specials = [HFAddedToken(s, special=True) for s in BUILTIN_TOKENS]
    words = []
    for c, _, ls, rs, _, sp in tok.get_added_tokens():
        item = HFAddedToken(c, lstrip=ls, rstrip=rs, special=sp)
        (specials if sp else words).append(item)
    hf = HFTokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=False))
    hf.normalizer = normalizers.NFC()
    hf.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    hf.decoder = decoders.ByteLevel()
    hf.add_tokens(words)
    hf.add_special_tokens(specials)
    return hf


# [4] Transformers


def to_transformers(tok, **kwargs):
    from transformers import PreTrainedTokenizerFast
    defaults = dict(bos_token=BUILTIN_TOKENS[BOS_ID],
                    eos_token=BUILTIN_TOKENS[EOS_ID],
                    pad_token=BUILTIN_TOKENS[PAD_ID],
                    unk_token=None,
                    padding_side=tok.padding_side,
                    chat_template=tok.chat_template)
    return PreTrainedTokenizerFast(tokenizer_object=to_hf_tokenizer(tok), **{**defaults, **kwargs})
