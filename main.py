#!/usr/bin/env python3
"""Local GLiNER + rules corpus privacy pipeline. Run `python main.py --help`."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# Must be set before PyTorch is imported. Unsupported MPS operations may use CPU.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from corpus_privacy.configuration import read_config, classify_text, ConfigurationError
from corpus_privacy.parsing import read_document, make_windows, CorpusFormatError
from corpus_privacy.detectors import local_detections, gliner_detections, choose_device, MODEL_ALIASES
from corpus_privacy.policy import sanitize, write_output

ROOT = Path(__file__).resolve().parent


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _resolve_path(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _list_files(source: Path, extensions: list[str], recursive: bool) -> list[Path]:
    glob = source.rglob('*') if recursive else source.glob('*')
    return sorted((p for p in glob if p.is_file() and p.suffix.lower() in extensions),
                  key=lambda p: str(p).casefold())


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Locally detect and mask sensitive entities in TXT/TSV, then categorize sanitized copies.')
    parser.add_argument('--config', type=Path, default=ROOT / 'config' / 'settings.json')
    parser.add_argument('--input', type=str, help='Override processing.input_directory')
    parser.add_argument('--output', type=str, help='Override processing.output_directory')
    parser.add_argument('--engine', choices=['hybrid', 'gliner', 'rules'], help='Override detection.engine')
    parser.add_argument('--models', nargs='+', help='One or more: xxl large multi or HF model IDs')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'])
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--dtype', choices=['fp32', 'fp16', 'bf16'], help='Model weight precision; fp32 default')
    parser.add_argument('--text-column', help='TSV text header if not forme/text/transcript/content/etc.')
    parser.add_argument('--limit-files', type=int, help='Process only first N files for testing')
    parser.add_argument('--recursive', action='store_true', help='Include input subfolders')
    parser.add_argument('--private-ledger', action='store_true', help='Opt into sensitive raw entity and source mapping export')
    parser.add_argument('--inspect-only', action='store_true', help='Parse and inspect input files without loading a model or writing outputs')
    args = parser.parse_args()

    try:
        config = read_config(args.config)
        proc = config['processing']
        detection = config['detection']
        if args.engine:
            detection['engine'] = args.engine
        if args.models:
            detection['models'] = args.models
        if args.device:
            detection['device'] = args.device
        if args.dtype:
            detection['dtype'] = args.dtype
        if args.threshold is not None:
            if not 0 <= args.threshold <= 1:
                parser.error('--threshold must be between 0 and 1')
            detection['threshold'] = args.threshold
        engine = detection['engine']
        if engine in ('hybrid', 'gliner') and not detection.get('models'):
            parser.error('GLiNER engine requested but model list is empty')
        source = _resolve_path(args.input or proc.get('input_directory', 'input'), ROOT)
        output_parent = _resolve_path(args.output or proc.get('output_directory', 'output'), ROOT)
        if not source.is_dir():
            parser.error(f'Input directory does not exist: {source}')
        if _within(output_parent, source) or _within(source, output_parent):
            parser.error('Input and output directories must be separate, non-overlapping locations')
        extensions = [e.lower() for e in proc.get('extensions', ['.txt', '.tsv'])]
        paths = _list_files(source, extensions, args.recursive or proc.get('recursive', False))
        if args.limit_files is not None:
            if args.limit_files <= 0:
                parser.error('--limit-files must be a positive integer')
            paths = paths[:args.limit_files]
        if not paths:
            parser.error(f'No supported files {extensions} found in {source}')
        print(f'Scanning {len(paths)} input files; engine={engine}')
        documents = []
        windows_by_doc = []
        categories = []
        for index, path in enumerate(paths, start=1):
            doc = read_document(path, encoding=proc.get('encoding', 'utf-8-sig'), text_column=args.text_column)
            windows = make_windows(doc, max_chars=int(proc.get('max_window_chars', 700)),
                                   overlap=int(proc.get('txt_window_overlap_chars', 90)))
            category = classify_text(doc.original_text, config)
            documents.append(doc)
            windows_by_doc.append(windows)
            categories.append(category)
            print(f'  {index}. {path.name} => {category} ({len(windows)} windows; '
                  f'{len(doc.units)} TSV utterances)' if doc.kind == 'tsv'
                  else f'  {index}. {path.name} => {category} ({len(windows)} windows)')
        if args.inspect_only:
            print('Inspection finished. No models loaded and no outputs written.')
            return 0

        candidates = [[] for _ in documents]
        if engine in ('rules', 'hybrid'):
            for i, (doc, windows) in enumerate(zip(documents, windows_by_doc)):
                candidates[i].extend(local_detections(doc, windows, config))
        if engine in ('gliner', 'hybrid'):
            device = choose_device(detection.get('device', 'auto'))
            print(f'GLiNER device: {device}; models: {detection["models"]}', flush=True)
            model_detections = gliner_detections(documents, windows_by_doc, config,
                                                  detection['models'], device)
            for bucket, findings in zip(candidates, model_detections):
                bucket.extend(findings)
        # Create outputs only after successful completion of detection across all documents.
        run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        output = output_parent / run_id
        sanitized_dir = output / 'sanitized'
        sanitized_dir.mkdir(parents=True, exist_ok=False)
        private = []
        public = []
        entity_annotations = []
        counts = Counter()
        for i, (document, detected, category) in enumerate(zip(documents, candidates, categories), start=1):
            doc_id = f'document_{i:04d}'
            filename = doc_id + document.path.suffix.lower()
            content, applied, unknown_columns = sanitize(document, detected, config, doc_id)
            destination = sanitized_dir / category / filename
            write_output(document, content, destination)
            for a in applied:
                counts[(a.label, a.action)] += 1
                entity_annotations.append({
                    'document_id': doc_id, 'label': a.label, 'action': a.action,
                    'replacement': a.replacement, 'confidence': round(a.confidence, 5),
                    'origin': a.origin, 'source_start': a.source_start,
                    'source_end': a.source_end, 'source_row_indices': a.source_rows
                })
            public.append({
                'document_id': doc_id,
                'category': category,
                'file_type': document.kind,
                'windows_scanned': len(windows_by_doc[i - 1]),
                'entity_counts': dict(Counter(a.label for a in applied)),
                'review_count': sum(a.action == 'review' for a in applied),
                'unreviewed_metadata_fields': unknown_columns,
                'needs_human_review': True
            })
            if args.private_ledger:
                private.append({
                    'document_id': doc_id,
                    'source_relative_path': str(document.path.relative_to(source)),
                    'entities': [
                        {'value': a.value, 'label': a.label, 'action': a.action,
                         'replacement': a.replacement, 'confidence': round(a.confidence, 5),
                         'origin': a.origin, 'source_start': a.source_start,
                         'source_end': a.source_end, 'source_row_indices': a.source_rows}
                        for a in applied
                    ]
                })
        summary = {
            'disclaimer': 'Candidate de-identification, NOT verified anonymous. Mandatory human review before sharing.',
            'engine': engine,
            'models': [MODEL_ALIASES.get(m, m) for m in detection.get('models', [])] if engine != 'rules' else [],
            'documents_scanned': len(documents),
            'counts_by_label_action': [
                {'label': name, 'action': action, 'count': value}
                for (name, action), value in sorted(counts.items())
            ],
            'documents': public,
            'raw_entity_values_exported': bool(args.private_ledger)
        }
        (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        with (output / 'entities.jsonl').open('w', encoding='utf-8') as annotations:
            for record in entity_annotations:
                annotations.write(json.dumps(record, ensure_ascii=False) + '\n')
        with (output / 'document_report.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['document_id', 'category', 'file_type', 'windows_scanned',
                             'entities_masked_or_replaced', 'review_count', 'needs_human_review',
                             'unreviewed_metadata_fields'])
            for item in public:
                writer.writerow([item['document_id'], item['category'], item['file_type'],
                                 item['windows_scanned'], sum(item['entity_counts'].values()),
                                 item['review_count'], 'YES', ','.join(item['unreviewed_metadata_fields'])])
        (output / 'REVIEW_REQUIRED.txt').write_text(
            'IMPORTANT: These outputs are NOT certified anonymous.\n'
            'Review all transcripts and metadata for missed personal information before sharing.\n'
            'A rule-only run does not use ML entity detection and will miss many sensitive mentions.\n'
            'GLiNER confidence is not proof that undetected text is safe.\n', encoding='utf-8')
        if args.private_ledger:
            path = output / 'PRIVATE_SOURCE_AND_ENTITIES.jsonl'
            with path.open('w', encoding='utf-8') as ledger:
                os.chmod(path, 0o600)
                for record in private:
                    ledger.write(json.dumps(record, ensure_ascii=False) + '\n')
            print('WARNING: PRIVATE_SOURCE_AND_ENTITIES.jsonl contains original sensitive values. Keep it private.')
        print(f'\nWrote sanitized candidate corpus to: {sanitized_dir}')
        print(f'Wrote summary: {output / "summary.json"}')
        print('HUMAN REVIEW REQUIRED: This is not certified anonymization.')
        return 0
    except (CorpusFormatError, ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
