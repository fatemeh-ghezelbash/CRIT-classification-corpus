# JSON configuration guide

Everything that changes between corpora should be set in `config/settings.json`.

| Section | Purpose | Notable fields |
|---|---|---|
| processing | input and parsing | `input_directory`, `recursive`, `extensions`, `max_window_chars`, `txt_window_overlap_chars` |
| detection | engines and labels | `engine`, `models`, `device`, `dtype`, `labels`, `threshold`, `label_map`, `regex_patterns`, `literal_terms` |
| privacy | what to do with a match | `entity_rules`, `metadata_field_rules`, `default_entity_action` |
| categorization | destination folder | `categories`, `unmatched`, `case_sensitive` |

## Detection configuration

- `engine`: `rules` (no ML), `gliner` (only model detection), `hybrid` (both, recommended).
- `dtype`: default `fp32`. `fp16` may lower memory consumption but can change predictions or fail on some MPS setups. `bf16` requires device support.
- `models`: an array of aliases or Hugging Face model IDs. Each loads separately. `xxl`, `large`, `multi` are available aliases.
- `labels`: text prompts sent to GLiNER; choose labels appropriate to your source language and domain.
- `label_map`: maps model labels to your privacy decision labels. Make sure privacy rules target normalized labels.
- `regex_patterns`: objects with `label`, `regex`, optional `flags: "IGNORECASE"` or `validator: "iban"`.
- `literal_terms`: objects with `text` and `label`, matched case-insensitively at word boundaries.
- `propagate_metadata_code_to_text`: when true, use speaker names/participant codes from TSV metadata or TXT timestamp prefixes as literal protected terms throughout their transcript.

## Actions

Entity policy examples:

```json
"entity_rules": {
  "person": {"action": "pseudonymize", "group": "PERSON"},
  "address": {"action": "mask", "replacement": "[ADDRESS]"},
  "location": {"action": "review"},
  "organization": {"action": "keep"}
}
```

The `review` action masks the span with a review placeholder but doesn't itself provide human approval. A human must inspect those hits. An unlabeled entity uses `default_entity_action: review`.

Metadata actions:

| Action | Effect |
|---|---|
| keep | leave field unchanged |
| mask | replace with `[FIELDNAME]` |
| year_only | parse date formats such as `dd/mm/yy` and keep year; unrecognized dates become `[DATE]` |
| generated_document_id | replace a source file/doc ID with `document_NNNN`, preserving `.xml` if already present |
| generated_token_id | replace an original token identifier with a generated token identifier |
| pseudonymize_person | replace stable value with `[PERSON_NN]`, within a single input document |

Other metadata actions are rejected; add and test new ones explicitly in source code.

## Categories

Each entry has `name` (alphanumeric, `_` and `-` only), optional `any`, `all`, `exclude` arrays:

```json
{
  "name": "EDUCATION",
  "any": ["école", "université", "études"],
  "all": ["entretien"],
  "exclude": ["test", "annulé"]
}
```

`any` empty = no OR requirement; `all` empty = no AND requirement; `exclude` empty = no exclusion. Because a category with all empty arrays matches everything, put such a catch-all rule **last**, or use `unmatched` instead. Category order determines first-match classification.

**Input contents are scanned only in memory for categorization**. Normal category reports do not contain the matching keywords or raw excerpts.
