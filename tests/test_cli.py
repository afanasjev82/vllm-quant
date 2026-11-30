"""Argument parsing only: no catalog, no network."""

from __future__ import annotations

import unittest

from vllm_quant.cli import build_parser


class NoColorTests(unittest.TestCase):
    def test_accepted_before_and_after_every_command(self):
        parser = build_parser()
        for command in (["list"], ["schemes"], ["calibration", "hy-mt3-7b"], ["convert", "hy-mt3-7b"]):
            with self.subTest(command=command[0]):
                self.assertTrue(parser.parse_args(["--no-color", *command]).no_color)
                self.assertTrue(parser.parse_args([*command, "--no-color"]).no_color)
                self.assertFalse(parser.parse_args(command).no_color)


if __name__ == "__main__":
    unittest.main()
