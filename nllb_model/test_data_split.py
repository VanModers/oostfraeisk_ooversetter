import unittest
import tempfile
import json
from pathlib import Path

from data_split import normalize, overlapping_rows, prepare_split, split_records


def row(source, target, language="deu_Latn", corpus="de", line=1):
    return (source, target, language, "frs_Latn", corpus, line)


class SplitTests(unittest.TestCase):
    def test_cross_language_reuse_and_punctuation(self):
        held = [row("Guten Morgen!", "Moin, Welt!")]
        candidates = [row("Good morning", "moin welt", "eng_Latn"),
                      row("GUTEN MORGEN", "Other translation"),
                      row("Fresh sentence", "Fresh target")]
        self.assertEqual(overlapping_rows(candidates, held), {0, 1})

    def test_augmentation_both_containment_directions_and_fragments(self):
        held = [row("A long protected sentence. A different held out sentence.", "Reserved target")]
        candidates = [row("A long protected sentence. Some unrelated ending.", "First"),
                      row("A different held out sentence.", "Second"),
                      row("Prefix. A long protected sentence. A different held out sentence. Suffix.", "Third"),
                      row("No shared content at all.", "Fourth")]
        self.assertEqual(overlapping_rows(candidates, held, min_overlap_tokens=1), {0, 1, 2})

    def test_token_boundaries_and_language_separation(self):
        held = [row("an", "unique")]
        self.assertEqual(overlapping_rows([row("another", "different"),
                                          row("an", "other", "eng_Latn")], held), set())

    def test_short_common_phrases_do_not_exclude_unrelated_paragraphs(self):
        held = [row("Hi. Protected ending.", "Reserved target")]
        candidates = [row("Hi. Different ending.", "Other target")]
        self.assertEqual(overlapping_rows(candidates, held), set())

    def test_substantial_passages_are_protected_in_both_containment_directions(self):
        protected = "These eight distinctive words form a protected sentence here."
        held = [row(protected + " Another ending.", "Reserved target")]
        candidates = [row(protected + " Some different ending.", "First"),
                      row(protected, "Second"),
                      row("Prefix. " + held[0][0] + " Suffix.", "Third"),
                      row("No shared content at all.", "Fourth")]
        self.assertEqual(overlapping_rows(candidates, held), {0, 1, 2})

    def test_dictionary_words_numbers_and_short_fragments_are_not_leakage(self):
        held = [row("aus", "an"), row("Number 1. Extra text.", "bii. man ook.")]
        candidates = [row("Ein Haus aus Holz.", "He is an de deur."),
                      row("Number 1. Different context.", "Ik staa bii de boom."),
                      row("AUS!", "Exact short duplicate")]
        self.assertEqual(overlapping_rows(candidates, held), {2})

    def test_split_preserves_empty_examples_and_removes_duplicates_and_overlap(self):
        rows = [row(f"source{i}", f"target{i}", line=i + 1) for i in range(20)]
        rows += [row("source0!", "TARGET0", line=21), row("", "", line=22)]
        external = [row("source19", "target19")]
        tr, va, manifest = split_records(rows, {"de": 3}, external)
        self.assertEqual(len(va), 3)
        self.assertEqual(manifest["counts"]["excluded"], {"duplicate": 1, "external_overlap": 1})
        self.assertIn(rows[-1], tr)
        self.assertNotIn(rows[-1], va)
        self.assertFalse(overlapping_rows(tr, va + external))
        tr2, va2, _ = split_records(list(reversed(rows[:20])), {"de": 3}, external)
        self.assertEqual({r[:4] for r in va}, {r[:4] for r in va2})

    def test_overlarge_quota_fails_instead_of_empty_training(self):
        with self.assertRaises(ValueError):
            split_records([row("one", "two")], {"de": 2})

    def test_unicode_normalization(self):
        self.assertEqual(normalize("CAFÉ!"), normalize("cafe\u0301"))

    def test_additional_english_feedback_is_included_with_english_language(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "german.txt").write_text("\n".join(f"source{i}" for i in range(20)), encoding="utf-8")
            (root / "eastfrisian.txt").write_text("\n".join(f"target{i}" for i in range(20)), encoding="utf-8")
            additional = root / "additional"
            additional.mkdir()
            (additional / "english.txt").write_text("Hello\n", encoding="utf-8")
            (additional / "eastfrisian_for_english.txt").write_text("Moin\n", encoding="utf-8")
            train, validation, _ = prepare_split(root, val_size=3)
            self.assertIn(("Hello", "Moin", "eng_Latn", "frs_Latn", "additional_en", 1), train)
            self.assertEqual(len(validation), 3)

    def test_synthetic_is_train_only_deduplicated_and_preserves_real_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "german.txt").write_text("\n".join(f"source{i}" for i in range(20)), encoding="utf-8")
            (root / "eastfrisian.txt").write_text("\n".join(f"target{i}" for i in range(20)), encoding="utf-8")
            baseline, heldout, _ = prepare_split(root, val_size=3)
            folder = root / "synthetic"
            folder.mkdir()
            german = ["brand new input", "brand new input", baseline[0][0], heldout[0][0], "fresh sourceword", "new human source", ""]
            frisian = ["a wholly fresh target", "a wholly fresh target", baseline[0][1], "arbitrary target", heldout[1][1], baseline[0][1], ""]
            for name, texts in (("german.txt", german), ("eastfrisian.txt", frisian)):
                (folder / name).write_text("\n".join(texts) + "\n", encoding="utf-8")
            train, validation, manifest = prepare_split(root, val_size=3, synthetic_path=folder)
            self.assertEqual(validation, heldout)
            self.assertEqual(train[:len(baseline)], baseline)
            self.assertEqual(len(train), len(baseline) + 2)
            self.assertEqual(train[-1][4], "synthetic")
            self.assertEqual(manifest["synthetic"]["train"], 2)
            self.assertFalse(overlapping_rows(train, validation))
            self.assertEqual(manifest["counts"]["excluded"], {
                "synthetic_duplicate": 2, "synthetic_heldout_overlap": 2, "synthetic_blank": 1})
            (folder / "eastfrisian.txt").write_text("one line\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Parallel length mismatch"):
                prepare_split(root, val_size=3, synthetic_path=folder)

    def test_dataset_uses_purged_split_and_writes_manifest_before_reversing(self):
        from dataset_creator import get_dataset

        class Tokenizer:
            def __call__(self, text, text_target, **kwargs):
                return {"input_ids": [1], "labels": [2]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "german.txt").write_text("\n".join(f"source{i}" for i in range(20)), encoding="utf-8")
            (root / "eastfrisian.txt").write_text("\n".join(f"target{i}" for i in range(20)), encoding="utf-8")
            manifest_path = root / "output" / "split.json"
            dataset = get_dataset(root, Tokenizer(), val_size=3, manifest_path=manifest_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(dataset["validation"]), 6)
            self.assertEqual(len(dataset["train"]), 34)
            self.assertEqual(manifest["counts"]["validation"], 3)
            self.assertEqual(len(manifest["input_sha256"]), 2)

    def test_new_tatoeba_loads_without_regeneration_with_current_english_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "german.txt").write_text("\n".join(f"source{i}" for i in range(20)), encoding="utf-8")
            (root / "eastfrisian.txt").write_text("\n".join(f"target{i}" for i in range(20)), encoding="utf-8")
            baseline_train, baseline_val, _ = prepare_split(root, val_size=3)
            tatoeba = root / "tatoeba" / "training"
            tatoeba.mkdir(parents=True)
            (tatoeba / "english_tatoeba.txt").write_text("Old English\n", encoding="utf-8")
            (tatoeba / "eastfrisian_tatoeba.txt").write_text("Old Frisian\n", encoding="utf-8")
            (tatoeba / "german.txt").write_text("New German\n", encoding="utf-8")
            (tatoeba / "eastfrisian.txt").write_text("New Frisian\n", encoding="utf-8")
            (tatoeba.parent / "reference.tsv").write_text("New English\tNew German\tattribution\n", encoding="utf-8")
            train, validation, _ = prepare_split(root, val_size=3, tatoeba_path=tatoeba)
            self.assertEqual(baseline_val, validation)
            self.assertIn(row("New German", "New Frisian", corpus="tatoeba_de"), train)
            self.assertIn(row("New English", "New Frisian", language="eng_Latn", corpus="tatoeba_en_current"), train)

    def test_synthetic_is_expanded_in_both_directions(self):
        from dataset_creator import get_dataset

        class Tokenizer:
            def __call__(self, text, text_target, **kwargs):
                return {"input_ids": [text, self.src_lang], "labels": [text_target, self.tgt_lang]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "german.txt").write_text("\n".join(f"source{i}" for i in range(20)), encoding="utf-8")
            (root / "eastfrisian.txt").write_text("\n".join(f"target{i}" for i in range(20)), encoding="utf-8")
            synthetic = root / "synthetic"
            synthetic.mkdir()
            (synthetic / "german.txt").write_text("Generated German\n", encoding="utf-8")
            (synthetic / "eastfrisian.txt").write_text("Original Frisian\n", encoding="utf-8")
            dataset = get_dataset(root, Tokenizer(), val_size=3, synthetic_path=synthetic)
            train = dataset["train"]
            self.assertEqual(len(train), 36)
            self.assertEqual(train[-2]["input_ids"], ["Generated German", "deu_Latn"])
            self.assertEqual(train[-1]["input_ids"], ["Original Frisian", "frs_Latn"])


if __name__ == "__main__":
    unittest.main()
