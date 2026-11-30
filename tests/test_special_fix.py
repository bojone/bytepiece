"""Special-token matching controls: allowlists, blocklists, and split_special_tokens.
Exercises default matching, explicit allow/block sets, 'all' blocking, and plain-text splitting.

Blogs:
- https://kexue.fm/archives/9752
"""

from bytepiece import Tokenizer

bp = Tokenizer()
bp.add_special_tokens(['<a>', '<b>'])
a_id, b_id = bp.special_tokens['<a>'], bp.special_tokens['<b>']

text_a = 'x<a>y'
text_b = 'x<b>y'

assert bp.encode(text_a, disallowed_special={'<b>'}) == bp.encode(text_a)
assert bp.encode(text_a, disallowed_special={'<b>'})[1] == a_id

try:
    bp.encode(text_b, disallowed_special={'<b>'})
    raise AssertionError('disallowed set did not block <b>')
except ValueError:
    pass

kw_all = {'disallowed_special': 'all'}
kw_none = {'allowed_special': set(), 'disallowed_special': 'all'}
for kw in (kw_all, kw_none):
    for s in (text_a, text_b):
        try:
            bp.encode(s, **kw)
            raise AssertionError(f'{kw} did not block {s}')
        except ValueError:
            pass

ids = bp.encode(text_a + text_b, allowed_special={'<a>'})
assert a_id in ids and b_id not in ids

ids = bp.encode(text_a, split_special_tokens=True)
assert a_id not in ids

try:
    bp.encode(text_b, split_special_tokens=True, disallowed_special={'<b>'})
    raise AssertionError('disallowed should still raise under split_special_tokens=True')
except ValueError:
    pass

print('BYTEPIECE_SPECIAL_FIX_OK')
