# -*- coding: utf-8 -*-
import unittest

from arabemb.normalize import PRESETS, Normalizer, NormalizerConfig


class TestNormalizer(unittest.TestCase):
    def test_diacritics_removed_only_in_noshakl(self):
        text = "قَالَ الشَّيْخُ"
        self.assertIn("َ", Normalizer(PRESETS["shakl"])(text))
        self.assertNotIn("َ", Normalizer(PRESETS["noshakl"])(text))

    def test_ablation_arms_differ_only_by_diacritics(self):
        """The two arms must be identical once diacritics are stripped.

        This is the regression test for the confound in the original pipeline,
        where tatweel removal was bundled into the diacritic regex.
        """
        text = "الــعِلْمُ نُورٌ، والجهل ظلام ـ 2024 hello"
        shakl = Normalizer(PRESETS["shakl"])(text)
        noshakl = Normalizer(PRESETS["noshakl"])(text)
        stripped = Normalizer(NormalizerConfig(remove_diacritics=True))(shakl)
        self.assertEqual(stripped, noshakl)

    def test_tatweel_removed_in_both_arms(self):
        text = "الــعلم"
        for preset in ("shakl", "noshakl"):
            self.assertNotIn("ـ", Normalizer(PRESETS[preset])(text))

    def test_brackets_and_guillemets_removed(self):
        """The old regex alternative '\\{\\}\\[\\]' matched a literal 4-char run."""
        out = Normalizer(PRESETS["noshakl"])("قال {هذا} [مهم] «جدا» »نعم«")
        for ch in "{}[]«»":
            self.assertNotIn(ch, out)

    def test_nfkc_folds_presentation_forms(self):
        # U+FEFB is the ARABIC LIGATURE LAM WITH ALEF ISOLATED FORM
        out = Normalizer(PRESETS["noshakl"])("ﻻ يعلم")
        self.assertIn("لا", out)

    def test_digits_and_latin_dropped(self):
        out = Normalizer(PRESETS["noshakl"])("العلم 2024 ٣٤ science نور")
        self.assertEqual(out.split(), ["العلم", "نور"])

    def test_non_arabic_lines_filtered(self):
        norm = Normalizer(PRESETS["noshakl"])
        self.assertFalse(norm.keep(norm("hello world 12345")))
        self.assertTrue(norm.keep(norm("العلم نور والجهل ظلام")))

    def test_folding_preset_is_stronger(self):
        text = "إبراهيم مدينة القرى"
        folded = Normalizer(PRESETS["noshakl_folded"])(text)
        self.assertTrue(folded.startswith("ابراهيم"))
        self.assertIn("مدينه", folded)


if __name__ == "__main__":
    unittest.main()
