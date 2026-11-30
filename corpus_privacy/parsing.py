"""Parse token-level corpus TSV, ordinary text-column TSV, and free-form TXT."""
from __future__ import annotations

import csv
from pathlib import Path
from .corpus_types import Document, Unit


class CorpusFormatError(ValueError):
    """Malformed source: fail closed rather than silently misalign sensitive text."""


def _natural_join(tokens: list[tuple[int, str]]) -> Unit:
    text = ''
    spans: list[tuple[int, int, int, int, int]] = []
    previous = ''
    for index, token in tokens:
        if not token:
            continue
        punctuation = token[0] in '.,;:!?)]}»%'
        apostrophe_suffix = previous.endswith(("'", '’', '-', '«', '(', '['))
        sep = '' if not text or punctuation or apostrophe_suffix else ' '
        text += sep
        start = len(text)
        text += token
        spans.append((index, start, len(text), 0, len(token)))
        previous = token
    return Unit(text=text, spans=spans)


def _get_text_field(h: list[str], requested: str | None) -> int:
    if requested:
        matching = [i for i, key in enumerate(h) if key.casefold() == requested.casefold()]
        if not matching:
            raise CorpusFormatError(f'Configured TSV text column {requested!r} not found: {h}')
        return matching[0]
    names = ('forme', 'text', 'transcript', 'utterance', 'content', 'sentence', 'phrase', 'token', 'word')
    for name in names:
        for i, col in enumerate(h):
            if col.casefold() == name:
                return i
    raise CorpusFormatError(f'No recognized TSV text column in {h}. Set --text-column.')


def read_document(path: Path, encoding: str = 'utf-8-sig', text_column: str | None = None) -> Document:
    try:
        raw = path.read_bytes()
        raw_text = raw.decode(encoding)
    except (UnicodeError, OSError) as exc:
        raise CorpusFormatError(f'Cannot read {path}: {exc}') from exc
    if path.suffix.lower() == '.txt':
        return Document(path=path, kind='txt', original_text=raw_text, had_bom=raw.startswith(b'\xef\xbb\xbf'))
    if path.suffix.lower() != '.tsv':
        raise CorpusFormatError(f'Unsupported file extension: {path.suffix}')
    with path.open('r', newline='', encoding=encoding) as source:
        reader = csv.reader(source, delimiter='\t')
        try:
            header = next(reader)
        except StopIteration as exc:
            raise CorpusFormatError(f'Empty TSV: {path}') from exc
        rows = list(reader)
    if not header or any(not h for h in header):
        raise CorpusFormatError('Missing/empty header name; explicit header required for safe TSV processing')
    nonempty_lengths = {len(r) for r in rows if r}
    if any(n < len(header) for n in nonempty_lengths):
        raise CorpusFormatError(f'Data rows shorter than TSV header in {path.name}: {nonempty_lengths}')
    data_header = header[:]
    # CEM corpus quirk: header omits a blank field between lem and POS, but all data rows include it.
    if nonempty_lengths == {len(header) + 1} and 'lem' in header and 'POS' in header:
        pos = header.index('POS')
        if pos > 0 and header[pos - 1] == 'lem' and all(r[pos] == '' for r in rows if r):
            data_header = header[:pos] + ['_unnamed_after_lem'] + header[pos:]
    if nonempty_lengths and any(n != len(data_header) for n in nonempty_lengths):
        raise CorpusFormatError(
            f'Unexpected column count: header={len(header)}, data={sorted(nonempty_lengths)}. '
            'Please fix TSV schema or supply a normalized TSV.')
    text_col = _get_text_field(data_header, text_column)
    # 'forme' typically signals a word-token TSV with grouping by utterance index.
    token_mode = (data_header[text_col].casefold() == 'forme' and 'index_u' in data_header)
    units: list[Unit] = []
    if token_mode:
        key_fields = ('doc', 'index_u', 'who', 'code', 'start', 'end')
        keys = [data_header.index(f) for f in key_fields if f in data_header]
        pending: list[tuple[int, str]] = []
        previous_key = None
        for row_i, row in enumerate(rows):
            if not row:
                if pending:
                    units.append(_natural_join(pending))
                    pending = []
                previous_key = None
                continue
            signature = tuple(row[j] for j in keys)
            if pending and signature != previous_key:
                units.append(_natural_join(pending))
                pending = []
            pending.append((row_i, row[text_col]))
            previous_key = signature
        if pending:
            units.append(_natural_join(pending))
    else:
        for row_i, row in enumerate(rows):
            if row and row[text_col]:
                content = row[text_col]
                units.append(Unit(text=content, spans=[(row_i, 0, len(content), 0, len(content))]))
    return Document(path=path, kind='tsv', original_text=raw_text, header=header, data_header=data_header,
                    rows=rows, text_col=text_col, token_mode=token_mode, units=units,
                    had_bom=raw.startswith(b'\xef\xbb\xbf'))


def _split_at_whitespace(text: str, start: int, upper_bound: int, full_end: int) -> int:
    """Prefer a word boundary without leaving tiny windows or infinite loops."""
    if upper_bound >= full_end:
        return full_end
    boundary = text.rfind(' ', start + max(1, (upper_bound - start) // 2), upper_bound + 1)
    if boundary <= start:
        boundary = text.rfind('\n', start + 1, upper_bound + 1)
    return boundary if boundary > start else upper_bound


def make_windows(document: Document, max_chars: int = 700, overlap: int = 90) -> list:
    from .corpus_types import Window, TextMap
    windows: list[Window] = []
    if document.kind == 'txt':
        text = document.original_text
        start = 0
        while start < len(text):
            end = _split_at_whitespace(text, start, min(start + max_chars, len(text)), len(text))
            if end <= start:
                end = min(start + max_chars, len(text))
            windows.append(Window(text=text[start:end], global_start=start))
            if end >= len(text):
                break
            start = max(start + 1, end - min(overlap, max_chars // 3))
        return windows

    pending = ''
    pending_spans: list[TextMap] = []
    def flush() -> None:
        nonlocal pending, pending_spans
        if pending:
            windows.append(Window(text=pending, span_maps=pending_spans))
        pending = ''
        pending_spans = []

    for unit in document.units:
        if not unit.text:
            continue
        # Oversized utterances are split on whitespace, with token mapping preserved.
        pieces: list[tuple[int, int]] = []
        current = 0
        while current < len(unit.text):
            end = _split_at_whitespace(unit.text, current,
                                       min(current + max_chars, len(unit.text)), len(unit.text))
            if end <= current:
                end = min(current + max_chars, len(unit.text))
            pieces.append((current, end))
            current = end
            while current < len(unit.text) and unit.text[current].isspace():
                current += 1
        for lo, hi in pieces:
            piece = unit.text[lo:hi]
            if pending and len(pending) + 1 + len(piece) > max_chars:
                flush()
            offset = len(pending) + (1 if pending else 0)
            pending += ('\n' if pending else '') + piece
            for row_i, t_start, t_end, field_start, field_end in unit.spans:
                if t_end <= lo or t_start >= hi:
                    continue
                # Projection from the unit substring into the original TSV text cell.
                local_lo = max(lo, t_start)
                local_hi = min(hi, t_end)
                pending_spans.append(TextMap(
                    row_index=row_i,
                    window_start=offset + local_lo - lo,
                    window_end=offset + local_hi - lo,
                    field_start=field_start + (local_lo - t_start),
                    field_end=field_end - (t_end - local_hi),
                ))
    flush()
    return windows
