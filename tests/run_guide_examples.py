"""Executable documentation check for the Chinese and English user guides.
Extracts every fenced Python snippet from docs/guide.md and docs/guide_en.md and runs
them sequentially, keeping all published code examples verified against the library.

Blogs:
- https://kexue.fm/archives/9752
"""

import re
import sys
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / 'docs'
total = 0
for name in ('guide.md', 'guide_en.md'):
    path = docs / name
    text = path.read_text(encoding='utf-8')
    blocks = list(re.finditer(r'^```python\n(.*?)^```', text, flags=re.M | re.S))
    for idx, m in enumerate(blocks, 1):
        code = m.group(1)
        line_no = text[:m.start(1)].count('\n') + 1
        try:
            exec(compile(code, f'{path}:{line_no}', 'exec'), {'__name__': '__main__'})
            print(f'  PASS {name} block {idx:2d} (line {line_no})')
        except Exception as e:
            print(f'  FAIL {name} block {idx:2d} (line {line_no}): {type(e).__name__}: {e}')
            sys.exit(1)
    total += len(blocks)

print(f'ALL {total} GUIDE EXAMPLES PASSED!')
