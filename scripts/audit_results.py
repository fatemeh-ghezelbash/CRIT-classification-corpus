#!/usr/bin/env python3
"""Recheck generated outputs for leftover configured regex patterns (not proof of anonymity)."""
from __future__ import annotations
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from corpus_privacy.configuration import read_config
from corpus_privacy.detectors import _regex_patterns, _valid_iban


def main() -> int:
    parser = argparse.ArgumentParser(description='Report configured regex hits in candidate-sanitized files.')
    parser.add_argument('run_directory', type=Path, help='Path to output/run_...')
    parser.add_argument('--config', type=Path, default=ROOT / 'config' / 'settings.json')
    args = parser.parse_args()
    settings = read_config(args.config)
    directory = args.run_directory / 'sanitized'
    if not directory.exists():
        parser.error(f'Cannot find {directory}')
    findings = []
    patterns = list(_regex_patterns(settings))
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.txt', '.tsv'):
            continue
        content = path.read_text(encoding='utf-8-sig')
        counts = Counter()
        for label, regex, _origin, validator in patterns:
            for match in regex.finditer(content):
                if validator == 'iban' and not _valid_iban(match.group()):
                    continue
                counts[label] += 1
        if counts:
            findings.append({'file': str(path.relative_to(directory)), 'counts': dict(counts)})
    report = {'warning': 'Regex-based smoke test only; zero hits does not prove anonymity.',
              'files_with_suspicious_patterns': findings, 'suspicious_files': len(findings)}
    target = args.run_directory / 'audit_regex.json'
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Regex audit: {len(findings)} files with potential remaining patterns. Report: {target}')
    return 2 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
