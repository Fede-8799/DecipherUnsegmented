"""Independent API compatibility probes. Never alter upstream tests or source."""
import unittest
import logging
from unittest.mock import MagicMock
from dev_misc import TestCase, test_with_arguments
from xib.aligned_corpus.ipa_sequence import IpaSequence
from xib.aligned_corpus.corpus import AlignedSentence, UnsegmentedSentence, WordFactory
from xib.cfg import FinalPgm
from xib.model.extract_model import ExtractModelV2
from xib.model.modules import Predictor

class Audit(TestCase):
    def setUp(self):
        super().setUp()
        test_with_arguments(max_word_length=10,min_word_length=1,postprocess_mode='none',use_stem=False,_force=True)
        WordFactory.clear_cache()

    def test_current_ipa_signature(self):
        seq=IpaSequence('pgm','abc')
        self.assertEqual(len(seq),3)
        self.assertEqual(str(seq),'abc')
        self.assertEqual(seq.feature_matrix.shape[0],3)

    def test_current_unsegmented_signature(self):
        uss=UnsegmentedSentence('abcdefghi',False,False,'abcd efghi')
        uss.annotate([0],[3],'ABCD')
        uss.annotate([4],[5],'EF')
        self.assertEqual(uss.annotated,set(range(6)))

    def test_current_aligned_signature(self):
        tr=MagicMock()
        tr.transcribe.return_value={'abc'}
        sentence=AlignedSentence.from_raw_string('got','pgm','good|good|gut|gut bad|bad||',tr)
        uss=sentence.to_unsegmented(is_lost_ipa=False,is_known_ipa=False,annotated=True)
        self.assertEqual(len(uss),7)
        self.assertEqual(uss.annotated,{0,1,2,3})

    def test_final_configuration(self):
        c=FinalPgm()
        self.assertTrue(c.use_new_model)
        self.assertEqual(c.known_lang,'pgm')
        self.assertEqual(c.lost_lang,'got')
        self.assertEqual(c.input_format,'text')
        self.assertTrue(c.use_stem)
        self.assertEqual(c.span_candidates,'all')
        self.assertTrue(issubclass(ExtractModelV2,__import__('xib.model.extract_model',fromlist=['ExtractModel']).ExtractModel))

    def test_ipa_slice_preserves_language(self):
        # Static audit found upstream __getitem__ returns IpaSequence(lang,...)
        # rather than self.lang. Let this test fail visibly if NameError occurs.
        seq=IpaSequence('pgm','abc')
        part=seq[:2]
        self.assertEqual(part.lang,'pgm')
        self.assertEqual(str(part),'ab')

if __name__=='__main__':
    unittest.main(verbosity=2)
