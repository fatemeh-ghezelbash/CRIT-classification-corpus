"""Candidate merging, deterministic pseudonyms and non-destructive redaction."""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

from .corpus_types import Document, Detection, Applied

ACTION_ORDER = {'keep': 0, 'generalize': 1, 'review': 3, 'pseudonymize': 4, 'mask': 5}


class IdentityRegistry:
    """Per-document pseudonyms, avoiding cross-document person linkage by default."""
    def __init__(self) -> None:
        self.aliases: dict[tuple[str, str], str] = {}
        self.counters: Counter[str] = Counter()

    def get(self, value: str, group: str) -> str:
        canonical = ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
        key = (group, canonical)
        if key not in self.aliases:
            self.counters[group] += 1
            self.aliases[key] = f'[{group}_{self.counters[group]:02d}]'
        return self.aliases[key]


def _entity_rule(label: str, config: dict) -> dict:
    return config['privacy'].get('entity_rules', {}).get(
        label, {'action': config['privacy'].get('default_entity_action', 'review')})


def _action(label: str, config: dict) -> str:
    return _entity_rule(label, config)['action']


def _replacement(det: Detection, config: dict, registry: IdentityRegistry) -> tuple[str, str]:
    rule = _entity_rule(det.label, config)
    action = rule['action']
    if action == 'keep':
        return det.value, action
    if action == 'pseudonymize':
        group = rule.get('group', det.label.upper().replace(' ', '_'))
        return registry.get(det.value, group), action
    if action == 'mask':
        return rule.get('replacement', f'[{det.label.upper().replace(" ", "_")}]'), action
    if action == 'generalize':
        # Conservative generic fallback; prevents accidental disclosure when exact
        # generalization scheme has not been specified in the config.
        return rule.get('replacement', f'[{det.label.upper().replace(" ", "_")}]'), action
    if action == 'review':
        return config['privacy'].get('review_replacement', '[REVIEW_{LABEL}]').replace(
            '{LABEL}', det.label.upper().replace(' ', '_')), action
    raise ValueError(f'Invalid policy action: {action}')


def _candidate_key(d: Detection) -> tuple:
    if d.start is not None:
        return ('txt', d.start, d.end, d.label)
    return ('tsv', d.label, tuple((i, tuple(v)) for i, v in sorted(d.targets.items())))


def _sort_priority(d: Detection, config: dict) -> tuple:
    size = (d.end - d.start) if d.start is not None and d.end is not None else sum(
        end - start for intervals in d.targets.values() for start, end in intervals)
    return (-ACTION_ORDER[_action(d.label, config)], -size, -d.confidence, d.label, d.value)


def _conflict(a: Detection, b: Detection, doc: Document) -> bool:
    if doc.kind == 'txt':
        return a.start < b.end and b.start < a.end
    overlap = set(a.targets).intersection(b.targets)
    if doc.token_mode:
        # Even a partially matched token must be redacted as one indivisible word.
        return bool(overlap)
    for row in overlap:
        if any(a0 < b1 and b0 < a1 for a0, a1 in a.targets[row] for b0, b1 in b.targets[row]):
            return True
    return False


def resolve_candidates(document: Document, detected: list[Detection], config: dict) -> list[Detection]:
    deduplicated: dict[tuple, Detection] = {}
    for item in detected:
        key = _candidate_key(item)
        old = deduplicated.get(key)
        if old is None or _sort_priority(item, config) < _sort_priority(old, config):
            deduplicated[key] = item
    selected: list[Detection] = []
    for candidate in sorted(deduplicated.values(), key=lambda d: _sort_priority(d, config)):
        if _action(candidate.label, config) == 'keep':
            continue
        if not any(_conflict(candidate, old, document) for old in selected):
            selected.append(candidate)
    # Apply from document beginning to end so pseudonym numbering is stable.
    if document.kind == 'txt':
        return sorted(selected, key=lambda d: (d.start, d.end))
    return sorted(selected, key=lambda d: min(d.targets))


def _year_only(value: str) -> str:
    if not value:
        return value
    # Typical French transcript Date is dd/mm/yy, but also support ISO and full year.
    for fmt in ('%d/%m/%y', '%d/%m/%Y', '%Y-%m-%d', '%d.%m.%Y', '%d-%m-%Y'):
        try:
            return str(datetime.strptime(value, fmt).year)
        except ValueError:
            continue
    # Fails closed: unrecognized date should not be kept verbatim.
    return '[DATE]'


def _apply_metadata(document: Document, rows: list[list[str]], config: dict,
                    registry: IdentityRegistry, document_id: str) -> list[str]:
    rules = {k.casefold(): v for k, v in config['privacy'].get('metadata_field_rules', {}).items()}
    unknown = sorted({key for col, key in enumerate(document.data_header)
                      if col != document.text_col and key.casefold() not in rules
                      and key != '_unnamed_after_lem'})
    for i, row in enumerate(rows):
        if not row:
            continue
        for column, name in enumerate(document.data_header):
            if column == document.text_col:
                continue
            action = rules.get(name.casefold(), 'keep')
            value = row[column]
            if not value:
                continue
            if action == 'keep':
                continue
            if action == 'mask':
                row[column] = f'[{name.upper()}]'
            elif action == 'year_only':
                row[column] = _year_only(value)
            elif action == 'generated_document_id':
                row[column] = document_id + ('.xml' if value.lower().endswith('.xml') else '')
            elif action == 'generated_token_id':
                row[column] = f'w_{document_id}_{i + 1}'
            elif action == 'pseudonymize_person':
                row[column] = registry.get(value, 'PERSON')
            else:
                raise ValueError(f'Unsupported metadata action for {name}: {action}')
    return unknown


def sanitize(document: Document, detections: list[Detection], config: dict,
             document_id: str) -> tuple[str | list[list[str]], list[Applied], list[str]]:
    """Returns output content, public-safe applied annotations and unreviewed TSV column list."""
    chosen = resolve_candidates(document, detections, config)
    registry = IdentityRegistry()
    applied: list[Applied] = []
    if document.kind == 'txt':
        text = document.original_text
        replacements: list[tuple[int, int, str]] = []
        for d in chosen:
            replace, action = _replacement(d, config, registry)
            replacements.append((d.start, d.end, replace))
            applied.append(Applied(d.label, action, d.origin, d.confidence, replace, d.value,
                                   source_start=d.start, source_end=d.end))
        for begin, end, replacement in reversed(replacements):
            text = text[:begin] + replacement + text[end:]
        return text, applied, []

    rows = [row[:] for row in document.rows]
    # Allocate registry entries for speaker/person mentions in source order, then metadata.
    row_replacements: dict[int, list[tuple[int, int, str, Detection]]] = {}
    for d in chosen:
        replacement, action = _replacement(d, config, registry)
        applied.append(Applied(d.label, action, d.origin, d.confidence, replacement, d.value,
                               source_rows=sorted(d.targets)))
        for row_i, ranges in d.targets.items():
            if document.token_mode:
                # First matched token gets replacement, all continuation tokens get redaction marker.
                ordered_rows = sorted(d.targets)
                replacement_token = replacement if row_i == ordered_rows[0] else config['privacy'].get(
                    'token_mask_continuation', '[REDACTED_CONT]')
                row_replacements.setdefault(row_i, []).append((0, len(rows[row_i][document.text_col]),
                                                               replacement_token, d))
            else:
                for lo, hi in ranges:
                    row_replacements.setdefault(row_i, []).append((lo, hi, replacement, d))
    for row_i, patches in row_replacements.items():
        original = rows[row_i][document.text_col]
        # Dedup intra-row spans (can be produced by overlapping GLiNER TXT windows).
        unique = sorted({(a, b, c) for a, b, c, _ in patches}, key=lambda v: (v[0], v[1]), reverse=True)
        for begin, end, replacement in unique:
            original = original[:begin] + replacement + original[end:]
        rows[row_i][document.text_col] = original
        if document.token_mode and config['privacy'].get('mask_lemma_for_redacted_tokens', True) and 'lem' in document.data_header:
            lemma_col = document.data_header.index('lem')
            rows[row_i][lemma_col] = '[REDACTED_LEMMA]'
        if document.token_mode and config['privacy'].get('mask_part_of_speech_for_redacted_tokens', False) and 'POS' in document.data_header:
            rows[row_i][document.data_header.index('POS')] = '[REDACTED_POS]'
    unknown = _apply_metadata(document, rows, config, registry, document_id)
    return rows, applied, unknown


def write_output(document: Document, content: str | list[list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if document.kind == 'txt':
        assert isinstance(content, str)
        path.write_text(content, encoding='utf-8')
        return
    assert isinstance(content, list)
    # Deliberately retain original schema: for CEM data, source header has 11 fields
    # and token rows have 12 (an unnamed field between 'lem' and 'POS').
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.writer(target, delimiter='\t', lineterminator='\n')
        writer.writerow(document.header)
        writer.writerows(content)
