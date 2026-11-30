# Run checklist: from first trial to responsible release

1. Keep the original corpus on a private, access-controlled disk. The ZIP includes `input/CEM_E30_RED.tsv` **unaltered**.
2. `python main.py --inspect-only` and confirm recognized formats/counts.
3. `python -m unittest discover -s tests -v` to verify parsing and transformation tests.
4. `python main.py --engine rules` to test without model download. **Do not publish rules-only outputs.**
5. `python main.py --engine hybrid --models xxl --device mps` (or `--models multi` on a smaller Mac) for full zero-shot NER.
6. Inspect `output/run_.../summary.json` and `entities.jsonl` for counts, decision labels, and source positions.
7. `python scripts/audit_results.py output/run_...` checks common regex patterns in generated files.
8. Manually review each document, especially all unknown TSV metadata columns, indirect identifiers, participant names, addresses, and low-confidence segments.
9. Measure recall on a manually annotated sample across representative files. The output is not anonymous merely because a model or audit ran without errors.
10. Restrict access to any optional `PRIVATE_SOURCE_AND_ENTITIES.jsonl` ledger. Delete any sensitive intermediate exports when no longer required by your project.

The output file name format `document_NNNN` avoids leaking original file names through category paths. Original source file mapping is available only with `--private-ledger`, not in public reports.
