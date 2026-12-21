"""BytePiece: a byte-level Unigram tokenizer with minimum-entropy training and perfect sampling.
Works directly on UTF-8 bytes without language-specific pre-tokenization, backed by a
self-contained C++17 engine with HuggingFace and SentencePiece interoperability.

Blogs:
- https://kexue.fm/archives/9752
- https://kexue.fm/archives/5476
"""

from .pipeline import AddedToken, TemplateProcessor, FIMProcessor, IncrementalDecoder
from .tokenizer import Tokenizer
from .trainer import Trainer

__version__ = '1.0.0'
__all__ = [
    'Trainer', 'Tokenizer', 'AddedToken', 'TemplateProcessor', 'FIMProcessor', 'IncrementalDecoder',
    '__version__'
]
