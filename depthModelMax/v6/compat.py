"""Source-only Python 3.9 compatibility for third-party research code written for >= 3.10 (PEP 604 annotations).

`add_future_annotations` prepends `from __future__ import annotations` to every module of a *scratch clone* that lacks it,
so that `float | None` annotations are not evaluated. It does not change behaviour of annotated code that evaluates unions at
runtime (isinstance / dataclass default factories); such sites surface as import errors and are reported, not hidden.
The patched file list is returned so it can be recorded next to the source commit.
"""
from __future__ import annotations

import ast
from pathlib import Path


def add_future_annotations(root):
    patched = []
    for path in sorted(Path(root).rglob('*.py')):
        text = path.read_text(encoding='utf-8')
        if 'from __future__ import annotations' in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            # 3.10+ syntax that is not an annotation (match statement, parenthesised context managers): leave and report
            patched.append((str(path), 'SYNTAX_ERROR_NOT_PATCHED'))
            continue
        lines = text.split('\n')
        at = 0
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], 'value', None), ast.Constant) \
                and isinstance(tree.body[0].value.value, str):
            at = tree.body[0].end_lineno
        lines.insert(at, 'from __future__ import annotations')
        path.write_text('\n'.join(lines), encoding='utf-8')
        patched.append((str(path), 'patched'))
    return patched
