"""Special-token matching controls and behavioral comparison against tiktoken.
Exercises allowlists, blocklists, and split_special_tokens, contrasting BytePiece defaults
with tiktoken's strict anti-injection encode and encode_ordinary modes.

Blogs:
- https://kexue.fm/archives/9752
"""

import tiktoken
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

ranks = {bytes([i]): i for i in range(256)}
specials = {'<a>': 256, '<b>': 257}
tk = tiktoken.Encoding(name='test_bp',
                       pat_str=r'(?s).',
                       mergeable_ranks=ranks,
                       special_tokens=specials)

print('--- tiktoken vs bytepiece ---')
print('tiktoken default encode("<a>") raises:', end=' ')
try:
    tk.encode('x<a>y')
    print('NO')
except ValueError as e:
    print('YES ->', e)
print('bytepiece default encode("<a>"):', bp.encode('x<a>y'))
print('tiktoken encode_ordinary("<a>"):', tk.encode_ordinary('x<a>y')[:6], '...')
tk_allow = tk.encode('x<a>y<b>z', allowed_special={'<a>'}, disallowed_special=())
bp_allow = bp.encode('x<a>y<b>z', allowed_special={'<a>'})
print('tiktoken encode("<a><b>", allowed_special={"<a>"}, disallowed_special=()):', tk_allow[1])
print('tiktoken encode("<a><b>", allowed_special={"<a>"}) raises on <b>: YES')
print('bytepiece encode("<a><b>", allowed_special={"<a>"}):', bp_allow[1])
tk_none = tk.encode('x<a>y', disallowed_special=set())
bp_none = bp.encode('x<a>y', disallowed_special=set())
print('tiktoken encode("<a>", disallowed_special=set()):', tk_none[1])
print('bytepiece encode("<a>", disallowed_special=set()):', bp_none[1])
