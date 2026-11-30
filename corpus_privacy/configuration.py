"""Read and validate JSON configuration. Reject unsafe path/category values."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Configuration is missing required or safe values."""


def read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        raise ConfigurationError(f'Cannot load JSON config at {path}: {exc}') from exc
    for name in ('processing', 'detection', 'privacy', 'categorization'):
        if not isinstance(config.get(name), dict):
            raise ConfigurationError(f'Configuration must include object: {name}')
    det = config['detection']
    if det.get('engine', 'hybrid') not in ('hybrid', 'gliner', 'rules'):
        raise ConfigurationError('detection.engine must be hybrid, gliner, or rules')
    if not (0 <= float(det.get('threshold', 0.35)) <= 1):
        raise ConfigurationError('detection.threshold must be between 0 and 1')
    if not isinstance(det.get('models', []), list):
        raise ConfigurationError('detection.models must be a list')
    if det.get('dtype', 'fp32') not in ('fp32', 'fp16', 'bf16'):
        raise ConfigurationError('detection.dtype must be fp32, fp16, or bf16')
    for p in det.get('regex_patterns', []):
        if not p.get('label') or not isinstance(p.get('regex'), str):
            raise ConfigurationError('Each regex pattern needs label and regex')
        try:
            re.compile(p['regex'])
        except re.error as exc:
            raise ConfigurationError(f'Invalid regex: {exc}') from exc
    privacy = config['privacy']
    valid_actions = {'mask', 'pseudonymize', 'generalize', 'keep', 'review'}
    for label, rule in privacy.get('entity_rules', {}).items():
        if rule.get('action') not in valid_actions:
            raise ConfigurationError(f'Invalid entity action for {label}')
        if 'group' in rule and not re.fullmatch(r'[A-Za-z0-9_]{1,40}', rule['group']):
            raise ConfigurationError(f'Invalid pseudonym group for {label}')
    names = []
    cat = config['categorization']
    for entry in cat.get('categories', []):
        name = entry.get('name', '')
        validate_category(name)
        names.append(name)
        for op in ('any', 'all', 'exclude'):
            if not isinstance(entry.get(op, []), list) or any(not isinstance(k, str) for k in entry.get(op, [])):
                raise ConfigurationError(f'Category {name}, {op} must be an array of strings')
    validate_category(cat.get('unmatched', 'Unmatched'))
    if len(names) != len(set(names)):
        raise ConfigurationError('Duplicate category names')
    if int(config['processing'].get('max_window_chars', 700)) < 120:
        raise ConfigurationError('max_window_chars must be >= 120')
    if not re.fullmatch(r'document_\{index:04d\}', privacy.get('output_filename_pattern', 'document_{index:04d}')):
        raise ConfigurationError('Use safe output_filename_pattern document_{index:04d}')
    return config


def validate_category(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise ConfigurationError(f'Unsafe category name: {name!r}. Use only letters, digits, _ and -')


def classify_text(text: str, config: dict[str, Any]) -> str:
    category_config = config['categorization']
    content = text if category_config.get('case_sensitive', False) else text.casefold()
    for rule in category_config.get('categories', []):
        def contains(term: str) -> bool:
            return (term if category_config.get('case_sensitive', False) else term.casefold()) in content
        any_terms = rule.get('any', [])
        all_terms = rule.get('all', [])
        excludes = rule.get('exclude', [])
        if (not any_terms or any(contains(t) for t in any_terms)) and all(contains(t) for t in all_terms) and not any(contains(t) for t in excludes):
            return rule['name']
    return category_config.get('unmatched', 'Unmatched')
