"""Regression checks for the source patches with the TACL branch's signatures."""
from dev_misc import TestCase
from dev_misc.arglib import test_with_arguments as with_arguments
from xib.aligned_corpus.corpus import AlignedSentence, AlignedWord, Stem, Word
from xib.aligned_corpus.ipa_sequence import IpaSequence
from xib.training import manager  # Register the real training arguments.


class TestTaclPatches(TestCase):
    def test_ipa_indices_and_slices_retain_language_and_units(self):
        seq = IpaSequence("pgm", "pata")
        self.assertEqual((seq[-1].lang, str(seq[-1])), ("pgm", "a"))
        self.assertEqual((seq[1:3].lang, str(seq[1:3])), ("pgm", "at"))
        self.assertEqual((seq[:0].lang, len(seq[:0])), ("pgm", 0))
        self.assertEqual(seq[1:3].units, seq.units[1:3])

    def test_orthographic_annotations_use_surface_forms_and_deduplicate(self):
        with_arguments(use_stem=False, min_word_length=4, max_word_length=10, _force=True)
        lost = Word.from_saved_string("got;pata;{pata}")
        a = Word.from_saved_string("pgm;bada;{bada}")
        b = Word.from_saved_string("pgm;bala;{bala}")
        sentence = AlignedSentence([AlignedWord(lost, lost, {a}, {a, b})])
        for is_known_ipa, expected in ((False, {"bada", "bala"}),
                                       (True, {IpaSequence("pgm", "bada"), IpaSequence("pgm", "bala")})):
            result = sentence.to_unsegmented(is_lost_ipa=False, is_known_ipa=is_known_ipa, annotated=True)
            self.assertEqual(result.segments[0].aligned_contents, expected)
            self.assertEqual(result.annotated, {0, 1, 2, 3})

    def test_stem_mode_uses_each_constituent_stem_form(self):
        with_arguments(use_stem=True, min_word_length=4, max_word_length=10, _force=True)
        lost = Word.from_saved_string("got;patana;{patana}")
        lost_stem = Stem.from_saved_string("got;0~3@pata:{pata};patana")
        known = Stem.from_saved_string("pgm;0~3@bada:{bada},5~8@bala:{bala};badazbala")
        sentence = AlignedSentence([AlignedWord(lost, lost, set(), set(), {lost_stem}, {known})])
        for is_known_ipa, expected in ((False, {"bada", "bala"}),
                                       (True, {IpaSequence("pgm", "bada"), IpaSequence("pgm", "bala")})):
            result = sentence.to_unsegmented(is_lost_ipa=False, is_known_ipa=is_known_ipa, annotated=True)
            self.assertEqual(result.segments[0].aligned_contents, expected)
            self.assertEqual(result.annotated, {0, 1, 2, 3})
            self.assertEqual(result.segments[0].full_form_end, 5)
