"""Markdown documentation linter for GitHub/KaTeX math and bilingual parity.
Enforces $`...`$ inline math, blank-line-delimited $$...$$ blocks, unindented multiline
blocks, balanced LaTeX groups/environments/scripts, and CN/EN display-math parity.
Ships with positive and negative self-tests so regressions in the linter itself fail CI.

Blogs:
- https://kexue.fm/archives/9752
"""

import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPAN_RE = re.compile(r'\$`[^`\n]+`\$|`[^`\n]+`')
TEXT_RE = re.compile(r'\\text(?:tt|bf|it)?\s*\{[^{}]*\}')
FENCE_RE = re.compile(r'^\s*```')


def check_tex(tex, loc, errors):
    if '*' in tex:
        errors.append(f'{loc}: bare "*" in math (use \\ast or \\cdot)')
    if r'\operatorname' in tex:
        errors.append(f'{loc}: disallowed macro \\operatorname (use \\mathrm)')
    if r'\\[' in tex:
        errors.append(
            f'{loc}: GitHub swallows one backslash in "\\\\["; use bare "\\\\" (or "\\\\ [6pt]")')
    if r'\!' in tex:
        errors.append(f'{loc}: GitHub renders "\\!" as a literal "!" in math; omit "\\!"')
    if re.search(r'&(lt|gt|amp|quot);', tex):
        errors.append(f'{loc}: HTML entity in math')
    plain = TEXT_RE.sub('', tex)
    depth = 0
    for ch in re.sub(r'\\[{}]', '', plain):
        depth += (ch == '{') - (ch == '}')
        if depth < 0:
            break
    if depth != 0:
        errors.append(f'{loc}: unbalanced braces')
    if len(re.findall(r'\\left\b', plain)) != len(re.findall(r'\\right\b', plain)):
        errors.append(f'{loc}: unbalanced \\left / \\right')
    stack = []
    for m in re.finditer(r'\\(begin|end)\s*\{([^{}]+)\}', plain):
        kind, env = m.groups()
        if kind == 'begin':
            stack.append(env)
        elif not stack or stack.pop() != env:
            errors.append(f'{loc}: mismatched \\end{{{env}}}')
            break
    if stack:
        errors.append(f'{loc}: unclosed \\begin{{{stack[-1]}}}')
    if re.search(r'[\^_](?![A-Za-z0-9{\\])', plain):
        errors.append(f'{loc}: missing or invalid sub/superscript argument')
    if re.search(r'_[A-Za-z0-9]_|\^[A-Za-z0-9]\^', plain):
        errors.append(f'{loc}: repeated sub/superscript requires braces')


def lint_markdown(text, name='<memory>'):
    errors, blocks = [], []
    lines = text.splitlines()
    in_code = False
    i = 0
    while i < len(lines):
        line = lines[i]
        loc = f'{name}:{i + 1}'
        if FENCE_RE.match(line):
            in_code = not in_code
            i += 1
            continue
        if in_code:
            i += 1
            continue
        s = line.strip()
        if s.startswith('$$'):
            start_loc = loc
            if i > 0 and lines[i - 1].strip():
                errors.append(f'{loc}: missing blank line before $$ block')
            if s.endswith('$$') and len(s) > 4:
                body = s[2:-2]
                if r'\\' in body or r'\begin{' in body:
                    errors.append(
                        f'{loc}: multiline LaTeX (\\\\ or \\begin{{...}}) must use a multiline $$ block '
                        '(GitHub escapes \\\\ in single-line $$ spans)')
            else:
                if line.startswith((' ', '\t', '>')):
                    errors.append(f'{loc}: multiline $$ block must not be indented or quoted')
                parts = [s[2:]]
                i += 1
                while i < len(lines) and not lines[i].strip().endswith('$$'):
                    parts.append(lines[i])
                    i += 1
                if i >= len(lines):
                    errors.append(f'{start_loc}: unclosed $$ block')
                    break
                if lines[i].startswith((' ', '\t', '>')):
                    errors.append(f'{name}:{i + 1}: multiline $$ closing must be unindented')
                parts.append(lines[i].strip()[:-2])
                body = '\n'.join(parts)
            if '$$' in body:
                errors.append(f'{start_loc}: unexpected $$ inside display math')
            check_tex(body, start_loc, errors)
            blocks.append(re.sub(r'\s+', '', TEXT_RE.sub('', body)))
            if i + 1 < len(lines) and lines[i + 1].strip():
                errors.append(f'{name}:{i + 1}: missing blank line after $$ block')
        else:
            is_table = s.startswith('|') and s.endswith('|')
            pos = 0
            for m in SPAN_RE.finditer(line):
                if '$' in line[pos:m.start()]:
                    errors.append(f'{loc}: bare "$" outside $`...`$ math or `...` code')
                span = m.group(0)
                if span.startswith('$'):
                    tex = span[2:-2]
                    check_tex(tex, loc, errors)
                    if is_table and '|' in tex:
                        errors.append(
                            f'{loc}: "|" inside table math breaks GFM tables (use \\lvert/\\rvert or \\vert)'
                        )
                elif is_table and re.search(r'(?<!\\)\|', span[1:-1]):
                    errors.append(f'{loc}: unescaped "|" inside table code (escape as \\|)')
                pos = m.end()
            if '$' in line[pos:]:
                errors.append(f'{loc}: bare "$" outside $`...`$ math or `...` code')
        i += 1
    if in_code:
        errors.append(f'{name}: unclosed fenced code block')
    return errors, blocks


def self_test():
    good = '\n'.join([
        'Inline $`p_\\#`$ and $`S^{\\ast}(e)`$ and $`p_u^{m_u}`$ plus code `$0/$1`.',
        '',
        '$$T = \\begin{cases}',
        '\\log q, & v = 0 \\\\',
        '-\\infty, & \\text{其他}',
        '\\end{cases}$$',
        '',
        '```python',
        'print("$not_math$", a * b)',
        '```',
    ])
    good_errs, _ = lint_markdown(good)
    assert good_errs == [], good_errs
    bad_cases = [
        'Bare $\\mathrm{BOW}$ inline',
        'Unclosed $`p_w$ inline',
        'Missing close dollar $`p_w`',
        'Before:\n$$x = 1$$\n',
        '$$x = 1$$\nAfter',
        '- item\n\n  $$x = 1 \\\\\ny = 2$$',
        '> $$x = 1 \\\\\ny = 2$$',
        '$$x = 1 \\\\\ny = 2',
        'Inline $`a * b`$',
        'Inline $`\\operatorname{round}(x)`$',
        '$$a \\ast b * c$$',
        '$`x_{i`$',
        '$`\\left( x`$',
        '$`\\begin{cases} x \\end{array}`$',
        '$`\\begin{cases} x`$',
        '$`S^_(e)`$',
        '$`x_`$',
        '$`x_i_j`$',
        '$`a &lt; b`$',
        '$$\\begin{cases} x, & a > 0 \\\\ 0, & a = 0 \\end{cases}$$',
        '$$\nx = \\begin{cases}\n1, & a > 0 \\\\[6pt]\n0, & a = 0\n\\end{cases}\n$$',
        '$$f\\!\\left(x\\right)$$',
        '| col | $`|V| \\le K`$ |',
        '| col | `a | b` |',
        '```python\nprint(1)',
    ]
    for snippet in bad_cases:
        errs, _ = lint_markdown(snippet)
        assert errs, f'linter missed bad snippet: {snippet!r}'
    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp, 'docs')
        docs_dir.mkdir()
        (docs_dir / 'orphan_en.md').write_text('# Orphan\n', encoding='utf-8')
        errs, _ = check_repo(Path(tmp))
        assert any('orphan English doc' in e for e in errs), errs
    return len(bad_cases)


def check_repo(root=REPO):
    errors = []
    parsed = {}
    for md in sorted(root.rglob('*.md')):
        if '.git' in md.parts:
            continue
        rel = md.relative_to(root).as_posix()
        errs, blocks = lint_markdown(md.read_text(encoding='utf-8'), rel)
        errors.extend(errs)
        parsed[rel] = blocks
    for rel, blocks in sorted(parsed.items()):
        parts = Path(rel).parts
        if len(parts) > 1 and parts[0] not in ('docs', 'models', 'tests'):
            continue
        if rel.endswith('_en.md'):
            if rel[:-6] + '.md' not in parsed:
                errors.append(f'{rel}: orphan English doc without {rel[:-6]}.md')
            continue
        en_rel = rel[:-3] + '_en.md'
        if en_rel not in parsed:
            errors.append(f'{rel}: missing English counterpart {en_rel}')
        elif blocks != parsed[en_rel]:
            errors.append(f'{rel} <-> {en_rel}: display math blocks differ '
                          f'({len(blocks)} vs {len(parsed[en_rel])})')
    return errors, len(parsed)


if __name__ == '__main__':
    n_bad = self_test()
    print(f'PASS doc linter self-test (valid doc + {n_bad} bad patterns)')
    issues, n_docs = check_repo()
    for msg in issues:
        print('  FAIL', msg)
    if issues:
        sys.exit(1)
    print(f'ALL {n_docs} MARKDOWN DOCS PASSED (math syntax, layout & CN/EN parity)!')
