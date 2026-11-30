"""The fused-MoE guard, run against llm-compressor's real detection.

The models are built from tiny configs (a few thousand random parameters), so
there are no downloads and nothing runs on a GPU. Covered: the guard itself for every kind of
model it can meet, the real ``load_context`` load path, and that ``convert`` runs
the guard before the calibration step.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import llmcompressor
import llmcompressor.modeling.moe.linearize as upstream
import torch
from loguru import logger
from transformers import AutoModelForCausalLM
from transformers.models.hunyuan_v1_dense.configuration_hunyuan_v1_dense import HunYuanDenseV1Config
from transformers.models.hy_v3.configuration_hy_v3 import HYV3Config

from vllm_quant import quantize
from vllm_quant.errors import VllmQuantError
from vllm_quant.quantize import MOE_CHECK_PARTIAL, _assert_experts_linearized, _fused_expert_parameters
from vllm_quant.recipes import find_recipe
from vllm_quant.report import Reporter

CATALOG = Path(__file__).resolve().parent.parent / "catalog"
EXPERTS = "model.layers.1.mlp.experts"  # layer 0 of a hy_v3 model is dense
TINY = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    max_position_embeddings=64,
)


def tiny_moe():
    """hy_v3 as transformers loads it: routed experts are fused 3-D parameters."""
    config = HYV3Config(**TINY, num_experts=4, num_experts_per_tok=2, num_shared_experts=1, moe_intermediate_size=8)
    return AutoModelForCausalLM.from_config(config)


def tiny_dense():
    return AutoModelForCausalLM.from_config(HunYuanDenseV1Config(**TINY))


@contextlib.contextmanager
def quiet():
    """llm-compressor warns and draws progress bars while it loads or linearizes."""
    logger.disable("llmcompressor")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        logger.enable("llmcompressor")


def linearized(model):
    with quiet():
        return upstream.linearize_moe(model)


class UnknownExperts(torch.nn.Module):
    """Fused experts in a class llm-compressor has no converter for (e.g. remote code)."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.zeros(4, 16, 16))
        self.down_proj = torch.nn.Parameter(torch.zeros(4, 16, 8))


def unrecognised_moe():
    model = tiny_moe()
    model.set_submodule(EXPERTS, UnknownExperts())
    return model


@contextlib.contextmanager
def without_upstream_detection():
    """A later llm-compressor that moved its private helpers.

    Enter this only after everything else is imported: leaving the block restores
    ``sys.modules`` to its state on entry, which drops any module first imported inside.
    """
    with mock.patch.dict(sys.modules, {"llmcompressor.modeling.moe.linearize": None}):
        yield


def moe_recipe(*, load_context: bool, calibrate_all: bool = True, model_id: str | None = None):
    recipe = find_recipe("hy-mt3-30b-a3b", CATALOG)
    model = replace(recipe.model, load_context=load_context, id=model_id or recipe.model.id)
    return replace(recipe, model=model, quant=replace(recipe.quant, moe_calibrate_all_experts=calibrate_all))


def dense_recipe():
    return find_recipe("hy-mt3-7b", CATALOG)


class GuardTests(unittest.TestCase):
    def test_fused_experts_stop_every_recipe(self):
        model = tiny_moe()
        for calibrate_all in (False, True):
            with self.subTest(moe_calibrate_all_experts=calibrate_all):
                recipe = moe_recipe(load_context=False, calibrate_all=calibrate_all)
                with self.assertRaisesRegex(VllmQuantError, r"1 MoE module\(s\) still hold fused") as caught:
                    _assert_experts_linearized(recipe, model)
                message = str(caught.exception)
                self.assertIn(EXPERTS, message)
                self.assertIn("set load_context = true in [model]", message)

    def test_error_does_not_suggest_a_setting_that_is_already_on(self):
        with self.assertRaises(VllmQuantError) as caught:
            _assert_experts_linearized(moe_recipe(load_context=True), tiny_moe())
        message = str(caught.exception)
        self.assertIn("load_context = true left HYV3Experts fused", message)
        self.assertNotIn("set load_context", message)

    def test_linearized_experts_pass_and_are_counted(self):
        model = linearized(tiny_moe())
        self.assertEqual(_fused_expert_parameters(model), [])
        for calibrate_all in (False, True):
            with self.subTest(moe_calibrate_all_experts=calibrate_all):
                recipe = moe_recipe(load_context=True, calibrate_all=calibrate_all)
                self.assertEqual(_assert_experts_linearized(recipe, model), "1 MoE module(s) linearized")

    def test_dense_model_passes_without_a_note(self):
        model = tiny_dense()
        self.assertEqual(_fused_expert_parameters(model), [])
        self.assertEqual(_assert_experts_linearized(dense_recipe(), model), "")

    def test_experts_llm_compressor_does_not_recognise_are_caught_by_shape(self):
        model = unrecognised_moe()
        self.assertEqual(upstream.get_non_linearized_moes(model), [])  # the case oneshot would let through
        for load_context in (False, True):
            with self.subTest(load_context=load_context):
                with self.assertRaisesRegex(VllmQuantError, r"2 parameter\(s\) hold fused expert weights") as caught:
                    _assert_experts_linearized(moe_recipe(load_context=load_context), model)
                message = str(caught.exception)
                self.assertIn(f"{EXPERTS}.gate_up_proj", message)
                # load_context linearizes only what the detection finds, so it is no fix here.
                self.assertNotIn("set load_context", message)

    def test_shape_scan_ignores_parameters_that_are_not_fused_experts(self):
        model = tiny_dense()
        model.conv = torch.nn.Conv1d(4, 4, 3)  # 3-D, but a `weight`
        model.table_proj = torch.nn.Parameter(torch.zeros(4, 4))  # `_proj`, but 2-D
        model.index_proj = torch.nn.Parameter(torch.zeros(2, 2, 2, dtype=torch.long), requires_grad=False)
        self.assertEqual(_fused_expert_parameters(model), [])


class MissingUpstreamHelperTests(unittest.TestCase):
    """The check must not fail open when llm-compressor's private helpers move."""

    def test_fused_experts_are_still_stopped(self):
        model = tiny_moe()
        for load_context in (False, True):
            with self.subTest(load_context=load_context), without_upstream_detection():
                with self.assertRaisesRegex(VllmQuantError, "hold fused expert weights") as caught:
                    _assert_experts_linearized(moe_recipe(load_context=load_context), model)
                # Suggested only while it is still off.
                self.assertEqual("set load_context = true in [model]" in str(caught.exception), not load_context)

    def test_a_clean_model_passes_with_a_note_that_the_check_was_partial(self):
        for model in (tiny_dense(), linearized(tiny_moe())):
            with self.subTest(model=type(model).__name__), without_upstream_detection():
                self.assertEqual(_assert_experts_linearized(dense_recipe(), model), MOE_CHECK_PARTIAL)


class LoadPathTests(unittest.TestCase):
    """A hy_v3 checkpoint on disk, loaded the way ``convert`` loads it."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.checkpoint = tmp.name
        source = tiny_moe()
        cls.saved = source.get_parameter(f"{EXPERTS}.down_proj").detach().clone()  # (experts, out, in)
        with quiet():
            source.save_pretrained(cls.checkpoint)

    def load(self, *, load_context: bool):
        recipe = moe_recipe(load_context=load_context, model_id=self.checkpoint)
        # load_context asks the GPU for its memory size, which would open a CUDA context here.
        with quiet(), mock.patch("compressed_tensors.offload.load._get_device_memory", return_value={}):
            return recipe, quantize._load_model(recipe, None)

    def test_plain_load_is_stopped_and_load_context_leaves_nothing_fused(self):
        # One test, in this order: load_context leaves its weight-name mapping registered for
        # the model type, so a plain load after it in the same process gets random experts.
        recipe, model = self.load(load_context=False)
        with self.assertRaisesRegex(VllmQuantError, "set load_context = true"):
            _assert_experts_linearized(recipe, model)

        recipe, model = self.load(load_context=True)
        self.assertEqual(_fused_expert_parameters(model), [])
        self.assertEqual(_assert_experts_linearized(recipe, model), "1 MoE module(s) linearized")
        # The linearized experts carry the checkpoint's weights, not a fresh initialisation.
        loaded = model.get_parameter(f"{EXPERTS}.0.down_proj.weight")
        self.assertTrue(torch.equal(loaded.float(), self.saved[0].to(loaded.dtype).float()))


class ConvertTests(unittest.TestCase):
    """``convert`` runs the guard after the load and before the calibration step."""

    def convert(self, recipe, model, oneshot):
        scheme = next(scheme for scheme in recipe.schemes if scheme.name == "w4a16")
        data = SimpleNamespace(rows=1, tokens=1, sequences=1, sha256="0" * 64, dataset=None, packed=True)
        self.stdout = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as models_root,
            mock.patch.object(quantize, "check_hardware"),
            mock.patch.object(quantize, "_load_tokenizer"),
            mock.patch.object(quantize, "build_calibration", return_value=data),
            mock.patch.object(quantize, "_load_model", return_value=model),
            mock.patch.object(llmcompressor, "oneshot", oneshot),
            mock.patch("llmcompressor.logger.configure_logger"),
            contextlib.redirect_stdout(self.stdout),
        ):
            return quantize.convert(
                recipe, scheme, models_root=Path(models_root), write_card=False, reporter=Reporter()
            )

    def test_fused_model_never_reaches_oneshot(self):
        oneshot = mock.Mock()
        for model in (tiny_moe(), unrecognised_moe()):
            with self.subTest(model=type(model.get_submodule(EXPERTS)).__name__):
                with self.assertRaisesRegex(VllmQuantError, "fused expert weights"):
                    self.convert(moe_recipe(load_context=False, calibrate_all=False), model, oneshot)
        oneshot.assert_not_called()

    def test_linearized_model_reaches_oneshot(self):
        oneshot = mock.Mock()
        self.convert(moe_recipe(load_context=True), linearized(tiny_moe()), oneshot)
        oneshot.assert_called_once()
        self.assertIn("1 MoE module(s) linearized", self.stdout.getvalue())

    def test_partial_check_is_announced_before_the_slow_part(self):
        seen: list[str] = []

        def oneshot(**kwargs):
            seen.append(self.stdout.getvalue())
            raise RuntimeError("stop here")

        model = tiny_dense()
        with without_upstream_detection(), self.assertRaisesRegex(RuntimeError, "stop here"):
            self.convert(dense_recipe(), model, oneshot)
        self.assertEqual(len(seen), 1)
        self.assertIn(MOE_CHECK_PARTIAL, seen[0])


if __name__ == "__main__":
    unittest.main()
