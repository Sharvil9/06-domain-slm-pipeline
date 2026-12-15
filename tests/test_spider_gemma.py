"""Tests for the loss bounds and untruncated lengths emitted for Spider."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain_slm.spider_gemma import encode_record, token_length_summary


class StubTokenizer:
    bos_token = "<bos>"
    all_special_tokens = ("<turn|>",)

    def __init__(self, *, split_prefix=False, decoded_completion="SELECT 1<turn|>\n"):
        self.prompt = [7] * 298
        self.completion = [11, 22, 33, 44]
        self.split_prefix = split_prefix
        self.decoded_completion = decoded_completion

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return self.prompt
        prefix = self.prompt[:-1] + [8] if self.split_prefix else self.prompt
        return prefix + self.completion

    def decode(self, tokens, **kwargs):
        if tokens == self.prompt:
            return "<bos><|turn>user\nWhat is the answer?<turn|>\n<|turn>model\n"
        if tokens != self.completion:
            raise AssertionError("Decoded more than the assistant span")
        return self.decoded_completion


class GemmaSpiderTests(unittest.TestCase):
    def setUp(self):
        self.row = {"messages": [
            {"role": "user", "content": "What is the answer?"},
            {"role": "assistant", "content": "SELECT 1"},
        ]}

    def test_reports_full_length_and_masks_only_assistant_targets(self):
        tokens, audit = encode_record(StubTokenizer(), self.row)
        # Target positions for next-token prediction omit the initial token.
        target_positions = range(1, len(tokens))
        supervised = [position for position in target_positions
                      if audit["loss_start"] <= position <= audit["loss_end"]]
        self.assertEqual(supervised, [298, 299, 300, 301])
        self.assertEqual(audit["total_tokens"], 302)
        self.assertEqual(audit["completion_tokens"], len(supervised))

    def test_rejects_tokenization_that_changes_the_assistant_boundary(self):
        with self.assertRaisesRegex(ValueError, "not an exact token prefix"):
            encode_record(StubTokenizer(split_prefix=True), self.row)

    def test_rejects_a_prompt_that_no_longer_matches_the_source(self):
        self.row["messages"][0]["content"] += "\nSchema: CREATE TABLE t (id INTEGER)"
        with self.assertRaisesRegex(ValueError, "does not preserve the full schema"):
            encode_record(StubTokenizer(), self.row)

    def test_rejects_changed_sql_and_embedded_control_tokens(self):
        with self.assertRaisesRegex(ValueError, "differs from the SQL"):
            encode_record(StubTokenizer(decoded_completion="SELECT 2<turn|>\n"), self.row)
        self.row["messages"][0]["content"] += " <turn|>"
        with self.assertRaisesRegex(ValueError, "reserved Gemma control token"):
            encode_record(StubTokenizer(), self.row)

    def test_summary_reports_unsmoothed_empirical_percentiles(self):
        lengths = [
            {"prompt_tokens": n, "completion_tokens": 10, "total_tokens": n + 10}
            for n in range(100, 200)
        ]
        totals = token_length_summary(lengths)["total_tokens"]
        self.assertEqual(
            totals,
            {"count": 100, "min": 110, "p50": 159, "p90": 199, "p95": 204, "p99": 208, "max": 209},
        )
