# -*- coding: utf-8 -*-
"""Clitic-variant detection: separate morphology from semantics."""
import unittest

from arabemb.evaluate import is_variant, reduce_clitics


class TestReduce(unittest.TestCase):
    def test_strips_one_proclitic_run(self):
        for word in ("والعلم", "للعلم", "بالعلم", "فالعلم", "العلم", "كالعلم"):
            self.assertEqual(reduce_clitics(word), "علم", word)

    def test_strips_one_enclitic(self):
        self.assertEqual(reduce_clitics("علمه"), "علم")
        self.assertEqual(reduce_clitics("شعرهم"), "شعر")

    def test_short_stems_are_left_alone(self):
        # stripping would leave less than MIN_STEM characters
        self.assertEqual(reduce_clitics("بيت"), "بيت")
        self.assertEqual(reduce_clitics("وله"), "وله")


class TestIsVariant(unittest.TestCase):
    VARIANTS = [("والعلم", "العلم"), ("للعلم", "العلم"), ("بالعلم", "العلم"),
                ("فالعلم", "العلم"), ("علمه", "العلم"), ("علم", "العلم"),
                ("شعرهم", "الشعر"), ("شعرا", "الشعر"), ("للشعر", "الشعر"),
                ("والمعجم", "المعجم"), ("معجمه", "المعجم")]

    NOT_VARIANTS = [
        ("المعرفة", "العلم"), ("الفقه", "العلم"),
        ("العلماء", "العلم"),        # derivational relative, a real neighbour
        ("العلوم", "العلم"),         # ditto
        ("النثر", "الشعر"),
        ("الكمبيوتر", "الحاسوب"), ("البرمجيات", "الحاسوب"),
        ("الفطنة", "الذكاء"), ("النبوغ", "الذكاء"),
        ("المفهرس", "المعجم"),
    ]

    def test_clitic_forms_are_variants(self):
        for candidate, probe in self.VARIANTS:
            self.assertTrue(is_variant(candidate, probe), f"{candidate}~{probe}")

    def test_semantic_neighbours_are_kept(self):
        for candidate, probe in self.NOT_VARIANTS:
            self.assertFalse(is_variant(candidate, probe), f"{candidate}~{probe}")

    def test_identity(self):
        self.assertTrue(is_variant("العلم", "العلم"))


if __name__ == "__main__":
    unittest.main()
