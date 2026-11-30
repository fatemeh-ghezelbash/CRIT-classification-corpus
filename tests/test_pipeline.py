from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path

from corpus_privacy.configuration import read_config, classify_text, ConfigurationError
from corpus_privacy.parsing import read_document, make_windows, CorpusFormatError
from corpus_privacy.detectors import local_detections, _from_window
from corpus_privacy.policy import sanitize, write_output

ROOT = Path(__file__).resolve().parents[1]


class CorpusPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_config(ROOT / 'config' / 'settings.json')

    def test_real_cem_schema_and_utterance_mapping(self):
        doc = read_document(ROOT / 'input' / 'CEM_E30_RED.tsv')
        self.assertEqual(len(doc.header), 11)
        self.assertEqual(len(doc.data_header), 12)
        self.assertEqual(doc.rows[0][doc.data_header.index('POS')], 'INT')
        self.assertEqual(doc.rows[0][doc.text_col], 'euh')
        self.assertEqual(doc.rows[0][doc.data_header.index('lem')], 'euh')
        self.assertEqual(len([r for r in doc.rows if r]), 14976)
        self.assertEqual(len(doc.units), 1612)
        self.assertTrue(doc.token_mode)
        windows = make_windows(doc, 700, 90)
        self.assertTrue(all(w.text for w in windows))
        self.assertTrue(all(ref.window_end <= len(w.text) for w in windows for ref in w.span_maps))
        self.assertTrue(all(ref.field_end <= len(doc.rows[ref.row_index][doc.text_col])
                            for w in windows for ref in w.span_maps))

    def test_txt_speakers_phone_email_and_first_matching_category(self):
        path = ROOT / 'input' / 'example_conversation.txt'
        doc = read_document(path)
        self.assertEqual(classify_text(doc.original_text, self.config), 'INTERVIEW')
        wins = make_windows(doc, 220, 60)
        detected = local_detections(doc, wins, self.config)
        labels = {d.label for d in detected}
        self.assertIn('speaker', labels)
        self.assertIn('email', labels)
        self.assertIn('phone', labels)
        transformed, applied, unknown = sanitize(doc, detected, self.config, 'document_0002')
        self.assertIn('[EMAIL]', transformed)
        self.assertIn('[PHONE]', transformed)
        self.assertIn('[PERSON_01]', transformed)
        self.assertNotIn('marc.dupont@example.org', transformed)
        self.assertNotIn('06 12 34 56 78', transformed)
        self.assertIn('2.100', transformed)
        self.assertFalse(unknown)

    def test_token_entity_spanning_two_rows_masks_both_lemmas_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'tokens.tsv'
            with src.open('w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f, delimiter='\t')
                writer.writerow(['doc','Date','index_u','who','code','start','end','w_id','lem','POS','forme'])
                writer.writerow(['s.xml','04/04/15','1','P','Dupont','0','4','w_1','Marie','NOM','Marie'])
                writer.writerow(['s.xml','04/04/15','1','P','Dupont','0','4','w_2','Dupont','NOM','Dupont'])
                writer.writerow(['s.xml','04/04/15','1','P','Dupont','0','4','w_3','bonjour','INT','bonjour'])
            doc = read_document(src)
            window = make_windows(doc, 700)[0]
            self.assertEqual(window.text, 'Marie Dupont bonjour')
            fake = _from_window(window, 0, len('Marie Dupont'), 'person', .91, 'fake', doc)
            result, actions, unknown = sanitize(doc, [fake], self.config, 'document_0001')
            self.assertEqual(result[0][doc.text_col], '[PERSON_01]')
            self.assertEqual(result[1][doc.text_col], '[REDACTED_CONT]')
            self.assertEqual(result[0][doc.data_header.index('lem')], '[REDACTED_LEMMA]')
            self.assertEqual(result[1][doc.data_header.index('lem')], '[REDACTED_LEMMA]')
            self.assertEqual(result[0][doc.data_header.index('code')], '[PERSON_02]')
            self.assertEqual(result[0][doc.data_header.index('Date')], '2015')
            self.assertEqual(result[0][doc.data_header.index('doc')], 'document_0001.xml')
            self.assertEqual(result[2][doc.text_col], 'bonjour')
            output = Path(td) / 'out.tsv'
            write_output(doc, result, output)
            read_back = read_document(output)
            self.assertEqual(read_back.rows[0][read_back.text_col], '[PERSON_01]')
            self.assertEqual(len(actions), 1)
            self.assertFalse(unknown)

    def test_row_level_general_tsv(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'general.tsv'
            path.write_text('speaker\ttext\tcode\nClaire\tEmail me at jane@example.com\tU01\n',encoding='utf-8')
            doc = read_document(path)
            self.assertFalse(doc.token_mode)
            found = local_detections(doc, make_windows(doc), self.config)
            result, applied, unknown = sanitize(doc, found, self.config, 'document_0003')
            self.assertEqual(result[0][doc.data_header.index('speaker')], '[PERSON_01]')
            self.assertIn('[EMAIL]', result[0][doc.text_col])
            self.assertNotIn('jane@example.com', result[0][doc.text_col])
            self.assertNotIn('U01', result[0][doc.data_header.index('code')])
            self.assertFalse(unknown)


    def test_gliner_adapter_with_mock_model_no_network(self):
        """Exercise the actual GLiNER adapter API shape without downloading models."""
        from unittest.mock import patch
        import sys
        import types
        from corpus_privacy.detectors import gliner_detections
        loaded = []

        class FakeModel:
            def __init__(self, name):
                self.name = name
            def eval(self):
                return self
            def predict_entities(self, text, labels, threshold=0.5):
                start = text.find('Claire')
                return ([{'start': start, 'end': start + 6, 'text': 'Claire',
                          'score': 0.94, 'label': 'person'}] if start >= 0 else [])

        class FakeGLiNER:
            @classmethod
            def from_pretrained(cls, name, map_location=None):
                loaded.append((name, map_location))
                return FakeModel(name)

        path = ROOT / 'input' / 'example_conversation.txt'
        document = read_document(path)
        windows = make_windows(document, 700)
        with patch.dict(sys.modules, {'gliner': types.SimpleNamespace(GLiNER=FakeGLiNER)}):
            results = gliner_detections([document], [windows], self.config,
                                        ['large', 'multi'], 'cpu')
        self.assertEqual(len(results[0]), 2)
        self.assertTrue(all(d.label == 'person' and d.value == 'Claire' for d in results[0]))
        self.assertEqual(loaded[0][0], 'gliner-community/gliner_large-v2.5')
        self.assertEqual(loaded[1][0], 'urchade/gliner_multi-v2.1')
        self.assertTrue(all(dev == 'cpu' for _, dev in loaded))

    def test_rule_priority_and_exclusion(self):
        self.assertEqual(classify_text('Bonjour. Entretien annulé.', self.config), 'GREETING')
        self.assertEqual(classify_text('Rien ici.', self.config), 'Unmatched')
        with tempfile.TemporaryDirectory() as tmp:
            conf = json.loads((ROOT / 'config' / 'settings.json').read_text())
            conf['categorization']['categories'][0]['name'] = '../unsafe'
            path = Path(tmp) / 'bad.json'
            path.write_text(json.dumps(conf))
            with self.assertRaises(ConfigurationError):
                read_config(path)

    def test_rejects_malformed_tsv(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'bad.tsv'
            path.write_text('who\tforme\nA\tx\textra\n', encoding='utf-8')
            with self.assertRaises(CorpusFormatError):
                read_document(path)

    def test_masking_overlapping_txt_candidates(self):
        from corpus_privacy.types import Detection
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'a.txt'
            path.write_text('Contact jane@example.org now', encoding='utf-8')
            doc = read_document(path)
            found = [Detection('person','jane',.9,'fake',start=8,end=12),
                     Detection('email','jane@example.org',1.,'regex',start=8,end=24)]
            text, applied, _ = sanitize(doc, found, self.config, 'document_0001')
            self.assertEqual(text, 'Contact [EMAIL] now')
            self.assertEqual(len(applied), 1)


if __name__ == '__main__':
    unittest.main()
