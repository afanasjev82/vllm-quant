"""GPU-free regression tests for the calibration set.

Run with ``.venv/bin/python -m unittest discover -s tests``. No network, no model
weights: the dataset loader is patched and the tokenizer is a stand-in.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from datasets import Dataset

from vllm_quant import calibration, quantize
from vllm_quant.calibration import CalibrationSpec, PairSpec
from vllm_quant.errors import VllmQuantError
from vllm_quant.recipes import _parse_calibration, find_recipe

PROMPT = "Translate into {target_lang}:\n\n{source_text}"


class FakeTokenizer:
    """One token per character; the chat template mimics the hunyuan_v1_dense layout."""

    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = ""
        for message in messages:
            if message["role"] == "user":
                text += "<bos>" + message["content"] + "<sep>"
            else:
                text += message["content"] + "<eos>"
        return text

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[ord(char) for char in text] for text in texts]}


class NoEosTemplateTokenizer(FakeTokenizer):
    """Like hy_v3: the template leaves the final assistant turn open."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text.removesuffix("<eos>")


def fake_split(config: str, rows: int = 400) -> Dataset:
    source, target = config.split("-")
    return Dataset.from_list(
        [
            {"translation": {source: f"{source} sentence {index}", target: f"{target} sentence {index}"}}
            for index in range(rows)
        ]
    )


def patched_loader(rows: int = 400, overrides: dict[str, Dataset] | None = None):
    def load_dataset(dataset, config=None, split=None, **kwargs):
        return (overrides or {}).get(config) or fake_split(config, rows)

    return mock.patch("datasets.load_dataset", side_effect=load_dataset)


def spec(**changes) -> CalibrationSpec:
    values = dict(
        dataset="fake/parallel",
        split="train",
        num_samples=40,
        max_seq_length=200,
        concatenate_data=True,
        prompt=PROMPT,
        pairs=(PairSpec("en-fr"), PairSpec("de-en")),
    )
    values.update(changes)
    return CalibrationSpec(**values)


class PairRowsTest(unittest.TestCase):
    def test_rows_are_spread_evenly_and_used_in_one_direction_only(self):
        with patched_loader():
            rows = calibration.load_pair_rows(spec())
        self.assertEqual(len(rows), 40)
        per_direction = {}
        for row in rows:
            per_direction[row.direction] = per_direction.get(row.direction, 0) + 1
        self.assertEqual(per_direction, {"en->fr": 10, "fr->en": 10, "de->en": 10, "en->de": 10})
        # A sentence pair never appears in both directions.
        used = [(row.source_text, row.reference) for row in rows]
        self.assertFalse({(reference, source) for source, reference in used} & set(used))

    def test_rows_are_reproducible_and_not_the_head_of_the_split(self):
        with patched_loader():
            first = calibration.load_pair_rows(spec())
            second = calibration.load_pair_rows(spec())
        self.assertEqual(first, second)
        indices = [int(row.source_text.rsplit(" ", 1)[1]) for row in first]
        self.assertGreater(max(indices), 40)

    def test_blank_and_duplicate_rows_are_replaced(self):
        noisy = Dataset.from_list(
            [{"translation": {"en": "", "fr": "vide"}}] * 50
            + [{"translation": {"en": "same", "fr": "pareil"}}] * 50
            + [{"translation": {"en": f"en {index}", "fr": f"fr {index}"}} for index in range(300)]
        )
        with patched_loader(overrides={"en-fr": noisy}):
            rows = calibration.load_pair_rows(spec(pairs=(PairSpec("en-fr"),), num_samples=60))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(row.source_text.strip() and row.reference.strip() for row in rows))
        self.assertEqual(len({(row.direction, row.source_text) for row in rows}), 60)

    def test_too_few_usable_rows_is_an_error(self):
        with patched_loader(rows=5), self.assertRaisesRegex(VllmQuantError, "only 5 usable rows among 5 sampled"):
            calibration.load_pair_rows(spec())

    def test_an_uneven_budget_differs_by_at_most_one_row_per_direction(self):
        with patched_loader():
            rows = calibration.load_pair_rows(spec(num_samples=42))
        counts = sorted(calibration.Counter(row.direction for row in rows).values())
        self.assertEqual(counts, [10, 10, 11, 11])

    def test_fewer_rows_than_directions(self):
        with patched_loader():
            rows = calibration.load_pair_rows(spec(num_samples=3))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row.direction for row in rows}), 3)

    def test_non_translations_are_skipped(self):
        junk = Dataset.from_list(
            [{"translation": {"en": "42 %", "fr": "42 %"}}] * 40
            + [{"translation": {"en": "x" * 1500, "fr": "y" * 1500}}] * 40
            + [{"translation": {"en": f"en {index}", "fr": f"fr {index}"}} for index in range(300)]
        )
        with patched_loader(overrides={"en-fr": junk}):
            rows = calibration.load_pair_rows(spec(pairs=(PairSpec("en-fr"),), num_samples=60))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(row.source_text != row.reference and len(row.source_text) < 100 for row in rows))

    def test_a_repeated_pair_is_never_used_in_both_directions(self):
        repeated = Dataset.from_list(
            [{"translation": {"en": f"en {index % 80}", "fr": f"fr {index % 80}"}} for index in range(800)]
        )
        with patched_loader(overrides={"en-fr": repeated}):
            rows = calibration.load_pair_rows(spec(pairs=(PairSpec("en-fr"),), num_samples=60))
        sentences = [text for row in rows for text in (row.source_text, row.reference)]
        self.assertEqual(len(sentences), len(set(sentences)))


class RenderTest(unittest.TestCase):
    def test_reference_becomes_the_assistant_turn(self):
        text = calibration.render_row(FakeTokenizer(), PROMPT, "French", "Hello", "Bonjour")
        self.assertEqual(text, "<bos>Translate into French:\n\nHello<sep>Bonjour<eos>")

    def test_eos_is_added_when_the_template_leaves_the_turn_open(self):
        text = calibration.render_row(NoEosTemplateTokenizer(), PROMPT, "French", "Hello", "Bonjour")
        self.assertTrue(text.endswith("Bonjour<eos>"))
        self.assertEqual(text.count("<eos>"), 1)

    def test_prompt_only_row_ends_at_the_generation_prompt(self):
        text = calibration.render_row(NoEosTemplateTokenizer(), PROMPT, "French", "Hello")
        self.assertTrue(text.endswith("Hello<sep><assistant>"))

    def test_braces_in_the_source_text_are_literal(self):
        text = calibration.render_row(FakeTokenizer(), PROMPT, "French", 'printf("{0} {target_lang}")', "x")
        self.assertIn('printf("{0} {target_lang}")<sep>', text)


class PackTest(unittest.TestCase):
    def test_blocks_start_at_a_row_and_keep_every_token(self):
        rows = [[1] * 30, [2] * 50, [3] * 40, [4] * 10]
        blocks = calibration.pack_rows(rows, max_seq_length=80)
        self.assertEqual(blocks, [[1] * 30 + [2] * 50, [3] * 40 + [4] * 10])

    def test_an_oversized_row_is_truncated_not_split(self):
        self.assertEqual(calibration.pack_rows([[7] * 25, [8] * 3], max_seq_length=10), [[7] * 10, [8] * 3])


class BuildTest(unittest.TestCase):
    def test_packed_set_is_tokenized_and_complete(self):
        with patched_loader():
            data = calibration.build(spec(), FakeTokenizer())
        self.assertEqual(data.rows, 40)
        self.assertTrue(data.packed)
        self.assertEqual(sorted(data.dataset.column_names), ["attention_mask", "input_ids"])
        self.assertEqual(data.tokens, sum(len(text) for text in data.texts))
        self.assertTrue(all(len(ids) <= 200 for ids in data.dataset["input_ids"]))
        self.assertTrue(all(text.endswith("<eos>") for text in data.texts))
        # Every block opens with a request, never mid-row.
        opening = [ord(char) for char in "<bos>"]
        self.assertTrue(all(ids[: len(opening)] == opening for ids in data.dataset["input_ids"]))

    def test_unpacked_set_keeps_one_sequence_per_row(self):
        with patched_loader():
            data = calibration.build(spec(concatenate_data=False, include_reference=False), FakeTokenizer())
        self.assertFalse(data.packed)
        self.assertEqual(data.sequences, data.rows)
        self.assertTrue(all(text.endswith("<sep>") for text in data.texts))


class RecipeParsingTest(unittest.TestCase):
    def test_inline_pairs_parse(self):
        parsed = _parse_calibration(
            {
                "calibration": {
                    "dataset": "fake/parallel",
                    "split": "train",
                    "prompt": PROMPT,
                    "include_reference": False,
                    "pairs": [{"config": "en-fr"}, {"config": "en-km", "bidirectional": False}],
                }
            },
            "x/recipe.toml",
        )
        self.assertEqual(parsed.pairs, (PairSpec("en-fr"), PairSpec("en-km", bidirectional=False)))
        self.assertEqual(parsed.direction_count, 3)
        self.assertFalse(parsed.include_reference)

    def test_profile_defaults_and_overrides(self):
        parsed = _parse_calibration(
            {"calibration": {"profile": "opus-100-translation", "num_samples": 48}}, "x/recipe.toml"
        )
        self.assertEqual(parsed.num_samples, 48)
        self.assertIsNotNone(parsed.revision)
        self.assertTrue(parsed.include_reference)
        self.assertTrue(parsed.concatenate_data)

    def test_a_profile_owns_its_data_keys(self):
        with self.assertRaisesRegex(VllmQuantError, "cannot be combined with profile"):
            _parse_calibration(
                {"calibration": {"profile": "opus-100-translation", "include_reference": False}}, "x/recipe.toml"
            )


class HandOffTest(unittest.TestCase):
    """What llm-compressor is handed, and what it makes of it."""

    def setUp(self):
        recipe = find_recipe("hy-mt3-7b")
        self.recipe = replace(recipe, calibration=spec())
        with patched_loader():
            self.data = calibration.build(self.recipe.calibration, FakeTokenizer())

    def test_oneshot_gets_the_whole_packed_set(self):
        kwargs = quantize._oneshot_kwargs(self.recipe, self.recipe.schemes[0], None, self.data, Path("unused"))
        # llm-compressor's own default (512) would silently truncate a larger set.
        self.assertIn("num_calibration_samples", kwargs)
        self.assertIsNone(kwargs["num_calibration_samples"])
        self.assertNotIn("concatenate_data", kwargs)
        self.assertIs(kwargs["dataset"], self.data.dataset)

    def test_llmcompressor_consumes_every_sequence_untouched(self):
        from llmcompressor.args import DatasetArguments
        from llmcompressor.datasets.utils import get_calibration_dataloader

        kwargs = quantize._oneshot_kwargs(self.recipe, self.recipe.schemes[0], None, self.data, Path("unused"))
        arguments = DatasetArguments(
            dataset=kwargs["dataset"],
            max_seq_length=kwargs["max_seq_length"],
            num_calibration_samples=kwargs["num_calibration_samples"],
        )
        batches = [batch["input_ids"][0].tolist() for batch in get_calibration_dataloader(arguments, None)]
        self.assertEqual(sorted(batches), sorted(self.data.dataset["input_ids"]))

    def test_the_record_tells_current_weights_from_stale_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.assertFalse(quantize.calibration_is_current(self.recipe, output))
            quantize._write_calibration_record(self.recipe, self.data, output)
            record = json.loads((output / quantize.CALIBRATION_RECORD).read_text())
            self.assertEqual(record["rows"], 40)
            self.assertEqual(record["sha256"], self.data.sha256)
            self.assertTrue(quantize.calibration_is_current(self.recipe, output))
            changed = replace(self.recipe, calibration=spec(include_reference=False))
            self.assertFalse(quantize.calibration_is_current(changed, output))


if __name__ == "__main__":
    unittest.main()
