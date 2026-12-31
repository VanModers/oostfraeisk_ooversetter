import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tokenizer_compat import load_tokenizer


class TokenizerCompatibilityTests(unittest.TestCase):
    def test_native_loader_is_preferred(self):
        loader = Mock()
        result = load_tokenizer(loader, "base")
        loader.from_pretrained.assert_called_once_with("base")
        self.assertIs(result, loader.from_pretrained.return_value)

    def test_retry_preserves_revision_and_all_language_codes(self):
        loader = Mock()
        error = AttributeError("'list' object has no attribute 'keys'")
        loader.from_pretrained.side_effect = [error, "loaded"]
        config = Mock(return_value={
            "tokenizer_class": "NllbTokenizer",
            "additional_special_tokens": ["frs_Latn", "deu_Latn"],
            "extra_special_tokens": ["deu_Latn", "eng_Latn"],
        })
        module = SimpleNamespace(get_tokenizer_config=config)
        with patch.dict(sys.modules, {"transformers.models.auto.tokenization_auto": module}):
            result = load_tokenizer(loader, "repo", revision="abc")
        self.assertEqual(result, "loaded")
        config.assert_called_once_with("repo", revision="abc")
        loader.from_pretrained.assert_called_with(
            "repo", revision="abc", extra_special_tokens={},
            additional_special_tokens=["frs_Latn", "deu_Latn", "eng_Latn"],
        )

    def test_unrelated_errors_propagate(self):
        loader = Mock()
        loader.from_pretrained.side_effect = AttributeError("other failure")
        with self.assertRaisesRegex(AttributeError, "other failure"):
            load_tokenizer(loader, "base")
        loader.from_pretrained.assert_called_once()


if __name__ == "__main__":
    unittest.main()
