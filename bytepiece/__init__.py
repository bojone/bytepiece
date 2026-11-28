"""BytePiece: a byte-level Unigram tokenizer with BNLM training and perfect sampling.
Works directly on UTF-8 bytes without language-specific pre-tokenization, backed by a
self-contained C++17 engine with HuggingFace and SentencePiece interoperability.

Blogs:
- https://kexue.fm/archives/9752
"""

from .trainer import Trainer, convert_to_bytepiece
from .tokenizer import Tokenizer, normalize
from .pipeline import AddedToken, TemplateProcessor, FIMProcessor, IncrementalDecoder

__version__ = '0.8.0'
__all__ = [
    'Trainer', 'Tokenizer', 'AddedToken', 'TemplateProcessor', 'FIMProcessor', 'IncrementalDecoder',
    'normalize', 'convert_to_bytepiece', '__version__'
]
