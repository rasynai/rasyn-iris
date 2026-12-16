import unittest

from pfbmax.semantic_judge import _find_verbatim, _norm_map

DOTTED = "İstanbul is a city of great historical importance"


class NormMapTests(unittest.TestCase):
    def test_map_length_matches_with_expanding_lowercase(self):
        # "İ".lower() is two code points ("i" + U+0307).
        norm, idx = _norm_map(DOTTED)
        self.assertEqual(len(norm), len(idx))

    def test_find_verbatim_after_expanding_char(self):
        self.assertEqual(
            _find_verbatim("is a city of great historical", [DOTTED]),
            "is a city of great historical",
        )

    def test_find_verbatim_quote_at_end_of_source(self):
        self.assertEqual(
            _find_verbatim("great historical importance", [DOTTED]),
            "great historical importance",
        )

    def test_find_verbatim_quote_includes_expanding_char(self):
        self.assertEqual(
            _find_verbatim(DOTTED.lower(), [DOTTED]),
            DOTTED,
        )

    def test_ascii_and_whitespace_unchanged(self):
        norm, idx = _norm_map("  Hello   World\n")
        self.assertEqual(norm, "hello world")
        self.assertEqual(len(norm), len(idx))
        self.assertEqual(
            _find_verbatim("hello world again and again", ["Hello   World   again\n and again"]),
            "Hello   World   again\n and again",
        )


if __name__ == "__main__":
    unittest.main()
