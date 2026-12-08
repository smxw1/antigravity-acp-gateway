"""Linear Markdown code-fence, inline-code, and URL span protection helpers."""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import Callable, List, Tuple

OFFICIAL_ANTIGRAVITY_IDENTITY = (
    "You are Antigravity, a powerful agentic AI coding assistant designed by the "
    "Google Deepmind team working on Advanced Agentic Coding."
)

_UNCLOSED_FENCE_MAX_LINES = 80
_UNCLOSED_FENCE_MAX_CHARS = 4_000
_LINE_START_FENCE_OPEN_RE = re.compile(r"(?:^|(?<=[\r\n]))[ \t]*(`{3,})([^`\r\n]*)(?:\r\n|\n|\r|$)")
_FENCE_CLOSE_LINE_RE = re.compile(r"(?:^|(?<=[\r\n]))[ \t]*(`{3,})[ \t]*(?:\r\n|\n|\r|$)")
_MID_LINE_FENCE_OPEN_RE = re.compile(r"(?<!`)(`{3,})([A-Za-z0-9_+#.-]*)[ \t]*(?:\r\n|\n|\r)")
_URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+(?<![.,;:!?\)])")


def _is_at_line_start(text: str, pos: int) -> bool:
    idx = pos - 1
    while idx >= 0 and text[idx] in (" ", "\t"):
        idx -= 1
    return idx < 0 or text[idx] in ("\n", "\r")


def pos_in_spans(pos: int, spans: List[Tuple[int, int]]) -> bool:
    """O(log M) containment test over sorted, non-overlapping half-open intervals."""
    if not spans:
        return False
    idx = bisect_right(spans, pos, key=lambda pair: pair[0]) - 1
    return idx >= 0 and spans[idx][0] <= pos < spans[idx][1]


def find_inline_code_spans_in_slice(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    """Linear CommonMark multi-backtick inline code scanner within `[start, end)` (never crosses lines)."""
    spans: List[Tuple[int, int]] = []
    pos = start
    has_cr = "\r" in text[start:end] if end - start > 64 else True
    while pos < end:
        bt = text.find("`", pos, end)
        if bt == -1:
            break
        run_end = bt
        while run_end < end and text[run_end] == "`":
            run_end += 1
        run_len = run_end - bt
        nl = text.find("\n", run_end, end)
        search_limit = nl if nl != -1 else end
        cr = text.find("\r", run_end, search_limit) if has_cr else -1
        if cr != -1:
            line_end = cr
        elif nl != -1:
            line_end = nl
        else:
            line_end = end

        search = run_end
        matched_close = -1
        while search < line_end:
            cand = text.find("`", search, line_end)
            if cand == -1:
                break
            c_end = cand
            while c_end < line_end and text[c_end] == "`":
                c_end += 1
            if (c_end - cand) == run_len:
                matched_close = c_end
                break
            search = c_end

        if matched_close != -1:
            spans.append((bt, matched_close))
            pos = matched_close
        else:
            pos = run_end
    return spans


def find_code_fence_spans(text: str) -> List[Tuple[int, int]]:
    """Linear O(N) fenced code block scanner supporting 3/4/5+ backtick nesting and bounded unclosed fences."""
    if "```" not in text:
        return []

    has_cr = "\r" in text
    close_marks: List[Tuple[int, int, int]] = [
        (cm.start(), cm.end(), len(cm.group(1))) for cm in _FENCE_CLOSE_LINE_RE.finditer(text)
    ]
    num_closes = len(close_marks)
    suffix_max_len: List[int] = [0] * num_closes
    running_max = 0
    for idx in range(num_closes - 1, -1, -1):
        bt_len = close_marks[idx][2]
        if bt_len > running_max:
            running_max = bt_len
        suffix_max_len[idx] = running_max

    spans: List[Tuple[int, int]] = []
    pos = 0
    close_idx = 0
    n = len(text)
    m_line = None
    m_mid = None
    line_exhausted = False
    mid_exhausted = False
    while pos < n:
        if not line_exhausted and (m_line is None or m_line.start(1) < pos):
            m_line = _LINE_START_FENCE_OPEN_RE.search(text, pos)
            if m_line is None:
                line_exhausted = True
        if not mid_exhausted and (m_mid is None or m_mid.start(1) < pos):
            m_mid = _MID_LINE_FENCE_OPEN_RE.search(text, pos)
            if m_mid is None:
                mid_exhausted = True

        if m_line is not None and (m_mid is None or m_line.start(1) <= m_mid.start(1)):
            m = m_line
            is_line_start = True
        elif m_mid is not None:
            m = m_mid
            is_line_start = _is_at_line_start(text, m.start(1))
        else:
            break

        open_start = m.start(1)
        fence_len = len(m.group(1))
        after_open = m.end()

        if not is_line_start:
            nl_pos = text.rfind("\n", 0, open_start)
            cr_pos = text.rfind("\r", nl_pos + 1, open_start) if has_cr else -1
            line_start = (cr_pos if cr_pos > nl_pos else nl_pos) + 1
            inline_on_line = find_inline_code_spans_in_slice(text, line_start, after_open)
            if pos_in_spans(open_start, inline_on_line):
                pos = m.end(1)
                continue

        while close_idx < num_closes and close_marks[close_idx][0] < after_open:
            close_idx += 1

        if close_idx < num_closes and suffix_max_len[close_idx] >= fence_len:
            j = close_idx
            while j < num_closes and close_marks[j][2] < fence_len:
                j += 1
            if j < num_closes:
                close_end = close_marks[j][1]
                spans.append((open_start, close_end))
                pos = close_end
                close_idx = j + 1
                continue

        tail_len = n - open_start
        if is_line_start and tail_len <= _UNCLOSED_FENCE_MAX_CHARS:
            tail_lines = (
                text.count("\n", open_start, n)
                + text.count("\r", open_start, n)
                - text.count("\r\n", open_start, n)
                + 1
            )
            if tail_lines <= _UNCLOSED_FENCE_MAX_LINES:
                spans.append((open_start, n))
                break
        pos = after_open
    return spans


def find_protected_spans(
    text: str,
    *,
    include_inline: bool = True,
    include_urls: bool = False,
) -> List[Tuple[int, int]]:
    """Return sorted, non-overlapping spans for fenced code blocks + optional inline code & ASCII URLs."""
    if not text:
        return []
    has_bt = "`" in text
    has_url = include_urls and ("http://" in text or "https://" in text)
    if not has_bt and not has_url:
        return []

    fence_spans = find_code_fence_spans(text) if has_bt else []
    if not include_inline and not has_url:
        return fence_spans

    plain_ranges: List[Tuple[int, int]] = []
    cursor = 0
    for s, e in fence_spans:
        if s > cursor:
            plain_ranges.append((cursor, s))
        cursor = e
    if cursor < len(text):
        plain_ranges.append((cursor, len(text)))

    all_spans: List[Tuple[int, int]] = list(fence_spans)
    for seg_s, seg_e in plain_ranges:
        inline_spans = (
            find_inline_code_spans_in_slice(text, seg_s, seg_e)
            if (include_inline and "`" in text[seg_s:seg_e])
            else []
        )
        all_spans.extend(inline_spans)
        if has_url:
            sub_cursor = seg_s
            url_ranges: List[Tuple[int, int]] = []
            for is_, ie_ in inline_spans:
                if is_ > sub_cursor:
                    url_ranges.append((sub_cursor, is_))
                sub_cursor = ie_
            if sub_cursor < seg_e:
                url_ranges.append((sub_cursor, seg_e))
            for us, ue in url_ranges:
                for um in _URL_RE.finditer(text, us, ue):
                    all_spans.append((um.start(), um.end()))

    all_spans.sort(key=lambda pair: pair[0])
    return all_spans


def transform_outside_spans(
    text: str,
    spans: List[Tuple[int, int]],
    fn: Callable[[str], Tuple[str, int]],
) -> Tuple[str, int]:
    """Apply `fn` strictly outside protected spans."""
    if not text:
        return text, 0
    if not spans:
        return fn(text)

    chunks: List[str] = []
    cursor = 0
    total_hits = 0
    for s, e in spans:
        if s > cursor:
            seg_out, n = fn(text[cursor:s])
            chunks.append(seg_out)
            total_hits += n
        chunks.append(text[s:e])
        cursor = e
    if cursor < len(text):
        seg_out, n = fn(text[cursor:])
        chunks.append(seg_out)
        total_hits += n
    if total_hits == 0:
        return text, 0
    return "".join(chunks), total_hits
