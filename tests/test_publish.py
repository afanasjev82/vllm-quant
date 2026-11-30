"""Network-free tests for the Hub comparison used by ``vllm-quant upload``."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

from vllm_quant import publish
from vllm_quant.errors import VllmQuantError
from vllm_quant.recipes import find_recipe
from vllm_quant.report import Reporter

CATALOG = Path(__file__).resolve().parent.parent / "catalog"


class LazyApi:
    """Mimics HfApi.list_repo_tree: a generator, so errors surface on iteration, not on the call."""

    def __init__(self, items=None, error=None):
        self.items, self.error = items or [], error

    def whoami(self):
        return {"name": "someone"}

    def list_repo_tree(self, repo_id, **kwargs):
        if self.error is not None:
            raise self.error
        yield from self.items


class RemoteEntriesTests(unittest.TestCase):
    def test_missing_repository_is_reported_as_none(self):
        error = RepositoryNotFoundError("404", response=mock.MagicMock())
        self.assertIsNone(publish._remote_entries(LazyApi(error=error), "someone/new-model", None))

    def test_entries_carry_size_and_lfs_hash(self):
        items = [
            SimpleNamespace(path="model.safetensors", size=10, lfs=SimpleNamespace(sha256="abc")),
            SimpleNamespace(path="config.json", size=3, lfs=None),
            SimpleNamespace(path="subfolder"),  # folders have no size
        ]
        entries = publish._remote_entries(LazyApi(items=items), "someone/model", None)
        self.assertEqual(entries, {"model.safetensors": (10, "abc"), "config.json": (3, None)})


class PublishErrorTests(unittest.TestCase):
    """Problems on the Hub side end as a VllmQuantError (one line), never as a traceback."""

    def setUp(self):
        self.recipe = find_recipe("hy-mt3-7b", CATALOG)
        self.scheme = self.recipe.schemes[0]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.models_root = Path(self.tmp.name)
        output = self.recipe.output_dir(self.scheme, self.models_root)
        output.mkdir(parents=True)
        (output / "model.safetensors").write_bytes(b"weights")
        (output / "README.md").write_text("card")

    def publish(self, api=None, **kwargs):
        with mock.patch("huggingface_hub.HfApi", return_value=api), contextlib.redirect_stdout(io.StringIO()):
            return publish.publish(
                self.recipe,
                self.scheme,
                models_root=self.models_root,
                token="hf_test",
                reporter=Reporter(),
                **kwargs,
            )

    def test_missing_branch_is_a_clean_error(self):
        api = LazyApi(error=RevisionNotFoundError("404", response=mock.MagicMock()))
        with self.assertRaisesRegex(VllmQuantError, "has no branch 'exp1'"):
            self.publish(api, revision="exp1")

    def test_pull_request_against_a_branch_is_refused_before_any_hub_call(self):
        api = mock.Mock()
        with self.assertRaisesRegex(VllmQuantError, "--create-pr"):
            self.publish(api, revision="exp1", create_pr=True)
        api.whoami.assert_not_called()


if __name__ == "__main__":
    unittest.main()
