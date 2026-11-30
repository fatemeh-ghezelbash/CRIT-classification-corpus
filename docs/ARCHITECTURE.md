# Architecture & data flow

1. **Discover input**: list only `.txt` and `.tsv` files in the configured folder. Recursion opt-in. Source files never modified.
2. **Parse**: Unicode UTF-8, newline-independent. TSV parses with Python CSV dialect. Standard 11-column CEM header/12-field row mismatch is supported when the extra row field is blank after `lem`. Unexpected layouts fail closed.
3. **Make windows**: word-token TSV groups adjacent records by utterance; concatenate nearby utterances (up to `max_window_chars`) for NER context and keep a window-offset → original cell-offset map. TXT uses overlapping window slices and global character offsets. Other TSVs use text-cell spans.
4. **Detect**: the hybrid engine merges GLiNER zero-shot predictions with local regex and literal dictionaries. Speaker labels and known participant metadata can seed dictionary matches. GLiNER models are loaded separately, one at a time, if more than one is specified.
5. **Normalize policy labels**: e.g. `street address` and `postal address` map to internal `address`; `city` to `location`.
6. **Resolve**: deduplicate and arbitrate overlapping predictions with action priority `mask > pseudonymize > review > generalize > keep`, then size and confidence. For token TSV, one word is indivisible; for row-level TSV and TXT, replacements occur over exact character ranges.
7. **Apply policy**: per-file registry generates stable pseudonyms. TSV `forme` and matching `lem` redacted; configured metadata rules separately applied. Speaker roles/timecodes kept by default. Unknown metadata names flagged for review.
8. **Categorize**: classify using the full original file text and first-matching JSON category rule (ANY/ALL/EXCLUDE). Only candidate-sanitized copies are placed under category folders.
9. **Export**: generated safe document names, per-entity source offsets/row indexes, per-file report and summary, mandatory review warning. Raw original entity strings/file name mapping only with `--private-ledger`.

## Why detection and action are separate

A location recognized as `location` is not automatically sensitive; whether it should be kept, generalized, or masked depends on data release context. The JSON privacy policy is independent of the model and can be changed without retraining.

## Data invariants

- Original input bytes stay untouched.
- TSV source header and records remain in the same number and order; original timestamps/utterance indexes are kept unless a user-defined metadata rule changes them.
- Blank TSV rows are retained.
- Sanitized files use generated non-source filenames (`document_0001.tsv`).
- No inference exception is suppressed: failed model windows stop the run before output creation.
- Normal reports do not contain detected raw entity values. The optional private report does.
- All candidate output is **subject to human verification**, even after a successful run.

## Extensions

- Custom GLiNER model / fine-tune for French transcribed speech and named entities.
- Context-sensitive policies for location granularity, indirect identification, organization sensitivity.
- Annotation UI consuming `entities.jsonl` source offsets / row indexes.
- Gold-standard manual labels and per-type precision/recall evaluation.
- Optional manual review decisions before final export; this project does not claim to offer human review itself.
