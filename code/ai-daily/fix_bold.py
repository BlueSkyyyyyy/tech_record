#!/usr/bin/env python3
"""修 `doc_include`（readFile | markdownify）里会退化成字面星号的加粗。

坑：`**` 包住的内容以标点开头/结尾时，CommonMark 的 flanking 规则会判定它不是强调，
页面上原样显示 `**`。两类：
  1. CJK 标点：`**甲。**`、`**「甲」**`、`**（甲）**`
  2. ASCII 标点，且 `**` 后面紧跟文字：`**74 万+**结构`（收尾前是 `+`、后面是中文字
     → 不是右邻，闭合失败）。若后面是标点或空白（`**45.7%**，`）则正常，不用改。
主文章正文不受影响，只有被 `doc_include` 内联的 `docs/*.md` 会中招。

修法：把边界标点挪到 `**` 外面（语义不变）：
    `**甲。**`        -> `**甲**。`
    `**（甲）**`      -> `（**甲**）`
    `**74 万+**结构`  -> `**74 万**+结构`

不动的情况：内容里含链接 `](` 或行内代码反引号时一律跳过（避免改坏
`**[文字](url)**`）。

用法：
    python3 fix_bold.py code/ai-daily/docs/2026-11-11.md          # 只检查，有退化 exit 1
    python3 fix_bold.py --fix code/ai-daily/docs/2026-11-11.md    # 就地修
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# 这些字符出现在 ** 包住的内容开头/结尾时，会破坏强调解析（无条件处理）
CJK_START = "「『（【《〈“‘"
CJK_END = "」』）】》〉”’、，。：；！？…—·"

# ASCII 侧只在「** 的另一侧紧邻文字」时才退化，见 fix_one 的 before/after 参数。
# 不含 `(` `)` `[` `]`：会碰到链接 `**[文字](url)**`。
ASCII_START = "<"
ASCII_END = "+%×÷/=~&@#$^<>|"

BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.S)


def _has_markup(inner: str) -> bool:
    """含链接或行内代码时一律不动，避免把 `**[文字](url)**` 改坏。"""
    return "](" in inner or "`" in inner


def _is_word(ch: str) -> bool:
    """文字字符（中文、字母、数字）——`**` 紧邻它才会丢失 flanking 资格。"""
    if not ch or ch.isspace():
        return False
    punctuation = CJK_START + CJK_END + ASCII_START + ASCII_END + ".,;:!?)]}\"'*"
    return ch not in punctuation


def fix_one(inner: str, before: str = "", after: str = "") -> str:
    """返回处理后的 `**…**` 片段（可能标点已外移）。"""
    if not inner or _has_markup(inner):
        return f"**{inner}**"

    core, pre, post = inner, "", ""
    while core and core[0] in CJK_START:
        pre += core[0]
        core = core[1:]
    while core and core[-1] in CJK_END:
        post = core[-1] + post
        core = core[:-1]
    if core.strip():
        # ASCII 侧：只有外侧紧邻文字时才需要挪
        if _is_word(before):
            while core and core[0] in ASCII_START:
                pre += core[0]
                core = core[1:]
        if _is_word(after):
            while core and core[-1] in ASCII_END:
                post = core[-1] + post
                core = core[:-1]
    if not core.strip():
        return f"**{inner}**"
    return f"{pre}**{core}**{post}"


def find_bad(text: str) -> list[str]:
    out = []
    for m in BOLD_RE.finditer(text):
        inner = m.group(1)
        if not inner or _has_markup(inner):
            continue
        before = text[m.start() - 1] if m.start() else ""
        after = text[m.end()] if m.end() < len(text) else ""
        if fix_one(inner, before, after) != f"**{inner}**":
            out.append(inner)
    return out


def fix_text(text: str) -> tuple[str, int]:
    count = 0
    out = []
    pos = 0
    for m in BOLD_RE.finditer(text):
        inner = m.group(1)
        before = text[m.start() - 1] if m.start() else ""
        after = text[m.end()] if m.end() < len(text) else ""
        new = fix_one(inner, before, after) if inner else m.group(0)
        if new != m.group(0):
            count += 1
        out.append(text[pos:m.start()])
        out.append(new)
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="修 doc_include 里退化的 ** 加粗")
    ap.add_argument("files", nargs="+", help="要检查/修的文件")
    ap.add_argument("--fix", action="store_true", help="就地修改（默认只检查）")
    args = ap.parse_args(argv)

    rc = 0
    for raw in args.files:
        path = Path(raw)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if args.fix:
            new, n = fix_text(text)
            if n:
                path.write_text(new, encoding="utf-8")
                print(f"fixed {n} 处：{path}")
            left = find_bad(new)
            if left:
                print(f"[warn] 仍有 {len(left)} 处需人工处理：{path}")
                for g in left[:5]:
                    print("   ", g[:70])
            else:
                print("bold ok")
        else:
            bad = find_bad(text)
            if bad:
                print(f"[bad] {len(bad)} 处退化的加粗：{path}")
                for g in bad[:5]:
                    print("   ", g[:70])
                rc = 1
            else:
                print(f"bold ok：{path}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
