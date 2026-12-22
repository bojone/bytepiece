"""Markdown documentation linter for GitHub/MathJax math and bilingual parity.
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
        errors.append(f'{loc}: GitHub swallows one backslash in "\\\\["; end the line with "\\\\"')
    if r'\!' in tex:
        errors.append(f'{loc}: GitHub renders "\\!" as a literal "!" in math; omit "\\!"')
    if re.search(r'(?<!\\)%', tex):
        errors.append(f'{loc}: unescaped "%" in math (use \\%)')
    if '<' in tex or '>' in tex:
        errors.append(f'{loc}: use \\lt or \\gt in math to avoid HTML escaping')
    if r'\thickspace' in tex:
        errors.append(f'{loc}: use \\thinspace or \\quad for MathJax spacing')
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


ALLOWED_HTML = {
    'a', 'sub', 'sup', 'br', 'details', 'summary', 'img', 'kbd', 'code', 'strong', 'em', 'div', 'p'
}


def _gh_slug(title):
    s = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', title)
    s = re.sub(r'\$`([^`]+)`\$', r'\1', s)
    s = s.replace('`', '').replace('**', '').replace('*', '').strip().lower()
    return ''.join('-' if ch == ' ' else ch for ch in s
                   if ch.isalnum() or ch in (' ', '-', '_') or '\u4e00' <= ch <= '\u9fff')


def lint_markdown(text, name='<memory>'):
    errors, blocks, headings, tables, links = [], [], [], [], []
    lines = text.splitlines()
    in_code = False
    cur_table = None
    heading_counts = {}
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
        is_table = s.startswith('|') and s.endswith('|')
        if is_table:
            cells = re.split(r'(?<!\\)\|', s)[1:-1]
            if cur_table is None:
                cur_table = {'start': i + 1, 'cols': len(cells), 'rows': 1, 'has_sep': False}
                if i > 0 and lines[i - 1].strip():
                    errors.append(f'{loc}: missing blank line before table')
            else:
                cur_table['rows'] += 1
                if cur_table['rows'] == 2:
                    if all(re.match(r'^:?-+:?$', c.strip()) for c in cells):
                        cur_table['has_sep'] = True
                    else:
                        errors.append(f'{loc}: invalid table separator row')
                if len(cells) != cur_table['cols']:
                    errors.append(f'{loc}: table row has {len(cells)} cols != {cur_table["cols"]}')
        elif cur_table is not None:
            if not cur_table['has_sep']:
                errors.append(f'{name}:{cur_table["start"]}: table missing separator row')
            tables.append((cur_table['rows'], cur_table['cols']))
            cur_table = None
        hm = re.match(r'^(#{1,6})\s+(.+?)\s*$', line)
        if hm:
            slug = _gh_slug(hm.group(2))
            idx = heading_counts.get(slug, 0)
            heading_counts[slug] = idx + 1
            headings.append(slug if idx == 0 else f'{slug}-{idx}')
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
            if re.search(r'\\[,;{}]|\\\\(?!\n)', body):
                errors.append(f'{start_loc}: Markdown escape in display math; use named commands '
                              'and put line breaks at the end of a line')
            check_tex(body, start_loc, errors)
            blocks.append(re.sub(r'\s+', '', TEXT_RE.sub('', body)))
            if i + 1 < len(lines) and lines[i + 1].strip():
                errors.append(f'{name}:{i + 1}: missing blank line after $$ block')
        else:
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
            stripped = SPAN_RE.sub('', line)
            for bm in re.finditer(r'<(/?)([A-Za-z][A-Za-z0-9_-]*|[^>\s][^>]*)>', stripped):
                tag = bm.group(2).split()[0].lower()
                if tag not in ALLOWED_HTML and not tag.startswith('http'):
                    errors.append(f'{loc}: bare HTML-like tag {bm.group(0)!r} outside code/math')
            for lm in re.finditer(r'\[([^\]]+)\]\(([^)]+)\)', stripped):
                links.append((loc, lm.group(2).strip()))
        i += 1
    if cur_table is not None:
        if not cur_table['has_sep']:
            errors.append(f'{name}:{cur_table["start"]}: table missing separator row')
        tables.append((cur_table['rows'], cur_table['cols']))
    if in_code:
        errors.append(f'{name}: unclosed fenced code block')
    return errors, blocks, {'headings': headings, 'tables': tables, 'links': links}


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
    good_errs, _, _ = lint_markdown(good)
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
        '$`a < b`$',
        '$$a\\thickspace b$$',
        '$$a\\,b$$',
        '$$\\{x\\}$$',
        '$$\na \\\\ b\n$$',
        '$$\\begin{cases} x, & a \\gt 0 \\\\ 0, & a = 0 \\end{cases}$$',
        '$$\nx = \\begin{cases}\n1, & a \\gt 0 \\\\[6pt]\n0, & a = 0\n\\end{cases}\n$$',
        '$$f\\!\\left(x\\right)$$',
        '| col | $`|V| \\le K`$ |',
        '| col | `a | b` |',
        '| a | b |\n| :--- | :--- |\n| 1 |',
        'Inline $`> 1`$',
        'Inline $`50%`$',
        'Bare <unk> token outside backticks',
        '```python\nprint(1)',
    ]
    for snippet in bad_cases:
        errs, _, _ = lint_markdown(snippet)
        assert errs, f'linter missed bad snippet: {snippet!r}'
    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp, 'docs')
        docs_dir.mkdir()
        (docs_dir / 'orphan_en.md').write_text('# Orphan\n', encoding='utf-8')
        errs, _ = check_repo(Path(tmp))
        assert any('orphan English doc' in e for e in errs), errs
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = 'https://raw.githubusercontent.com/bojone/bytepiece/main/'
        (root / 'README.md').write_text(f'[model]({raw}models/example.zip)\n', encoding='utf-8')
        (root / 'README_en.md').touch()
        assert any('dead GitHub repo link' in e for e in check_repo(root)[0])
        (root / 'PKG-INFO').touch()
        assert not check_repo(root)[0]
        (root / 'README.md').write_text(f'[catalog]({raw}models/README.md)\n', encoding='utf-8')
        assert any('dead GitHub repo link' in e for e in check_repo(root)[0])
    return len(bad_cases)


def check_core_navigation(root):
    source = (root / 'bytepiece' / '_core.cpp').read_text(encoding='utf-8')
    contents = re.findall(r'^// +(\d+)\. (.+?) {2,}(.+)$', source.partition('#include')[0], re.M)
    headings = re.findall(r'^ *// \[(\d+(?:\.\d+)?)\] (.+)$', source, re.M)
    chapters = [(number, title) for number, title in headings if '.' not in number]
    errors = []
    if not contents or [(n, title) for n, title, _ in contents] != chapters:
        errors.append('_core.cpp: contents and chapter headings disagree')
    labels = [number for number, _ in headings]
    if len(set(labels)) != len(labels):
        errors.append('_core.cpp: duplicate chapter or section number')
    bodies = re.split(r'^// \[\d+\] .+\n', source, flags=re.M)[1:]
    for (number, _, names), body in zip(contents, bodies):
        for name in names.split(', '):
            if not re.search(rf'\b{re.escape(name)}\b', body):
                errors.append(f'_core.cpp: missing {name} in chapter [{number}]')
    for name in ('implementation.md', 'implementation_en.md'):
        guide = (root / 'docs' / name).read_text(encoding='utf-8')
        references = re.findall(r'`\[(\d+(?:\.\d+)?)\]`', guide)
        for number in set(references) - set(labels):
            errors.append(f'{name}: missing _core.cpp section [{number}]')
        if [n for n in references if '.' not in n] != [n for n, _ in chapters]:
            errors.append(f'{name}: reading guide and chapter order disagree')
    return errors


def check_repo(root=REPO):
    errors = []
    parsed, meta_map = {}, {}
    for md in sorted(root.rglob('*.md')):
        if '.git' in md.parts:
            continue
        rel = md.relative_to(root).as_posix()
        errs, blocks, meta = lint_markdown(md.read_text(encoding='utf-8'), rel)
        errors.extend(errs)
        parsed[rel] = blocks
        meta_map[rel] = meta
    for rel, meta in sorted(meta_map.items()):
        md_dir = (root / rel).parent
        for loc, url in meta['links']:
            if url.startswith(('https://github.com/bojone/bytepiece/',
                               'https://raw.githubusercontent.com/bojone/bytepiece/')):
                m = re.match(
                    r'https://(?:github\.com/bojone/bytepiece/(?:blob|tree)|raw\.githubusercontent\.com/bojone/bytepiece)/main/([^)#\s]+)',
                    url)
                if m and not (root / m.group(1)).exists():
                    # The sdist ships the model catalog, but hosts its downloads on GitHub.
                    if (root / 'PKG-INFO').is_file() and re.fullmatch(r'models/[^/]+\.zip', m[1]):
                        continue
                    errors.append(f'{loc}: dead GitHub repo link {url!r}')
                continue
            if url.startswith(('http://', 'https://', 'mailto:')):
                continue
            fpath, frag = url.split('#', 1) if '#' in url else (url, None)
            if fpath:
                target = (md_dir / fpath).resolve()
                if not target.exists():
                    errors.append(f'{loc}: dead relative link {url!r}')
                    continue
                t_rel = target.relative_to(root.resolve()).as_posix()
            else:
                t_rel = rel
            if frag is not None and t_rel in meta_map and frag not in meta_map[t_rel]['headings']:
                errors.append(f'{loc}: broken anchor #{frag} in {t_rel}')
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
        else:
            if blocks != parsed[en_rel]:
                errors.append(f'{rel} <-> {en_rel}: display math blocks differ '
                              f'({len(blocks)} vs {len(parsed[en_rel])})')
            if meta_map[rel]['tables'] != meta_map[en_rel]['tables']:
                errors.append(f'{rel} <-> {en_rel}: table shapes differ '
                              f'({meta_map[rel]["tables"]} vs {meta_map[en_rel]["tables"]})')
            if len(meta_map[rel]['headings']) != len(meta_map[en_rel]['headings']):
                errors.append(
                    f'{rel} <-> {en_rel}: heading count differs '
                    f'({len(meta_map[rel]["headings"])} vs {len(meta_map[en_rel]["headings"])})')
    return errors, len(parsed)


if __name__ == '__main__':
    n_bad = self_test()
    print(f'PASS doc linter self-test (valid doc + {n_bad} bad patterns)')
    issues, n_docs = check_repo()
    issues.extend(check_core_navigation(REPO))
    for msg in issues:
        print('  FAIL', msg)
    if issues:
        sys.exit(1)
    print(f'ALL {n_docs} MARKDOWN DOCS PASSED (math syntax, layout & CN/EN parity)!')
