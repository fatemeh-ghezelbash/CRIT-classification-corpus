"""GLiNER and deterministic recognizers; never transmit data to an external inference API."""
from __future__ import annotations

import gc
import os
import re
import unicodedata
from collections.abc import Iterator
from typing import Any

from .corpus_types import Document, Detection, Window

MODEL_ALIASES = {
    'xxl': 'gliner-community/gliner_xxl-v2.5',
    'large': 'gliner-community/gliner_large-v2.5',
    'multi': 'urchade/gliner_multi-v2.1',
}


def _valid_iban(value: str) -> bool:
    normalized = ''.join(c for c in value.upper() if c.isalnum())
    if not (15 <= len(normalized) <= 34 and len(normalized) >= 4):
        return False
    if not (normalized[:2].isalpha() and normalized[2:4].isdigit()):
        return False
    shifted = normalized[4:] + normalized[:4]
    converted = ''.join(str(ord(char) - 55) if char.isalpha() else char for char in shifted)
    return int(converted) % 97 == 1


SPEAKER_LINE = re.compile(
    r'(?m)^(?P<speaker>[^\n\d:]{1,55}?)\s+\d+(?:\.\d+)?\s+\d+(?:\.\d+)?\s*:'
)


def _metadata_literals(document: Document, config: dict[str, Any]) -> list[dict[str, str]]:
    if not config['detection'].get('propagate_metadata_code_to_text', False):
        return []
    found: set[str] = set()
    if document.kind == 'tsv':
        candidates = ('code', 'speaker', 'speaker_name', 'participant', 'participant_name',
                      'name', 'interviewer', 'interviewee')
        columns = [i for i, name in enumerate(document.data_header) if name.casefold() in candidates]
        found = {r[i].strip() for r in document.rows if r for i in columns if r[i].strip()}
    elif config['detection'].get('detect_txt_speaker_prefixes', True):
        found = {m.group('speaker').strip() for m in SPEAKER_LINE.finditer(document.original_text)}
    return [{'text': value, 'label': 'person'} for value in sorted(found)
            if len(value) >= 3 and len(value) < 100]


def _literal_patterns(document: Document, config: dict[str, Any]) -> Iterator[tuple[str, re.Pattern[str], str]]:
    entries = list(config['detection'].get('literal_terms', [])) + _metadata_literals(document, config)
    for item in entries:
        term = item.get('text', '')
        if not term:
            continue
        # Explicit exact terms use word boundaries, unlike user-selected substring file categorization.
        pat = re.compile(r'(?<!\w)' + re.escape(term) + r'(?!\w)', flags=re.IGNORECASE)
        yield item.get('label', 'person'), pat, 'dictionary'


def _regex_patterns(config: dict[str, Any]) -> Iterator[tuple[str, re.Pattern[str], str, str | None]]:
    for item in config['detection'].get('regex_patterns', []):
        flags = re.IGNORECASE if 'IGNORECASE' in item.get('flags', '') else 0
        yield item['label'], re.compile(item['regex'], flags=flags), 'regex', item.get('validator')


def _from_window(window: Window, start: int, end: int, label: str, score: float, origin: str,
                 document: Document) -> Detection | None:
    if start < 0 or end > len(window.text) or start >= end:
        return None
    if document.kind == 'txt':
        assert window.global_start is not None
        return Detection(label=label, value=window.text[start:end], confidence=score, origin=origin,
                         start=window.global_start + start, end=window.global_start + end)
    affected: dict[int, list[tuple[int, int]]] = {}
    for ref in window.span_maps:
        if ref.window_start >= end or ref.window_end <= start:
            continue
        lo = max(start, ref.window_start)
        hi = min(end, ref.window_end)
        field_lo = ref.field_start + lo - ref.window_start
        field_hi = ref.field_end - (ref.window_end - hi)
        affected.setdefault(ref.row_index, []).append((field_lo, field_hi))
    if not affected:
        return None
    return Detection(label=label, value=window.text[start:end], confidence=score, origin=origin,
                     targets=affected)


def local_detections(document: Document, windows: list[Window], config: dict[str, Any]) -> list[Detection]:
    findings: list[Detection] = []
    regexes = list(_regex_patterns(config))
    literals = list(_literal_patterns(document, config))
    for window in windows:
        for label, regex, origin, validator in regexes:
            for match in regex.finditer(window.text):
                if validator == 'iban' and not _valid_iban(match.group()):
                    continue
                detection = _from_window(window, match.start(), match.end(), label, 1.0, origin, document)
                if detection is not None:
                    findings.append(detection)
        for label, regex, origin in literals:
            for match in regex.finditer(window.text):
                detection = _from_window(window, match.start(), match.end(), label, 1.0, origin, document)
                if detection is not None:
                    findings.append(detection)
    if document.kind == 'txt' and config['detection'].get('detect_txt_speaker_prefixes', True):
        # Speaker prefix: "Nadia 0 2.92 : ...". Timecodes are never treated as names.
        for match in SPEAKER_LINE.finditer(document.original_text):
            speaker = match.group('speaker').strip()
            if speaker:
                begin = match.start('speaker')
                findings.append(Detection(label='speaker', value=speaker, confidence=1.0,
                                          origin='txt_speaker', start=begin,
                                          end=begin + len(speaker)))
    return findings


def choose_device(requested: str) -> str:
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    if requested == 'cpu':
        return 'cpu'
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Install dependencies: python -m pip install -r requirements.txt') from exc
    if requested == 'auto':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'mps':
        if not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_available():
            raise RuntimeError('MPS was requested but is unavailable; check PyTorch and macOS')
        return 'mps'
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable')
        return 'cuda'
    raise ValueError('device must be auto, cpu, mps, or cuda')


def gliner_detections(documents: list[Document], windows_by_doc: list[list[Window]], config: dict[str, Any],
                      model_ids: list[str], device: str) -> list[list[Detection]]:
    try:
        from gliner import GLiNER
        import torch
    except ImportError as exc:
        raise RuntimeError('GLiNER is missing. Install: python -m pip install -r requirements.txt') from exc
    output: list[list[Detection]] = [[] for _ in documents]
    threshold = float(config['detection'].get('threshold', 0.35))
    dtype = config['detection'].get('dtype', 'fp32')
    labels = config['detection']['labels']
    label_map = config['detection'].get('label_map', {})
    for requested_model in model_ids:
        model_id = MODEL_ALIASES.get(requested_model, requested_model)
        print(f'Loading {model_id} on {device} (weights downloaded/cached on first use)...', flush=True)
        # Loaded separately so multi-model evaluation never holds multiple huge models at once.
        load_kwargs = {'map_location': device}
        if dtype != 'fp32':
            load_kwargs['dtype'] = dtype  # Supported by current GLiNER loading API.
        model = GLiNER.from_pretrained(model_id, **load_kwargs)
        model.eval()
        for doc_index, (document, windows) in enumerate(zip(documents, windows_by_doc)):
            print(f'  [{doc_index + 1}/{len(documents)}] {document.path.name}: '
                  f'{len(windows)} windows', flush=True)
            for wi, window in enumerate(windows):
                try:
                    with torch.inference_mode():
                        results = model.predict_entities(window.text, labels, threshold=threshold)
                except Exception as exc:
                    # Do not silently create 'anonymized' outputs with undetected segments.
                    raise RuntimeError(
                        f'GLiNER failed for {document.path.name}, window {wi + 1}. '
                        f'No complete anonymized output should be trusted. Error: {exc}') from exc
                for res in results:
                    label = label_map.get(res['label'], res['label'])
                    candidate = _from_window(window, int(res['start']), int(res['end']), label,
                                             float(res['score']), f'gliner:{model_id}', document)
                    if candidate is not None:
                        output[doc_index].append(candidate)
                if (wi + 1) % 50 == 0:
                    print(f'    processed {wi + 1}/{len(windows)} windows', flush=True)
        del model
        gc.collect()
        if device == 'mps' and hasattr(torch, 'mps'):
            torch.mps.empty_cache()
        if device == 'cuda':
            torch.cuda.empty_cache()
    return output
