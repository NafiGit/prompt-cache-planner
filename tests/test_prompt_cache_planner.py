import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt_cache_planner import Plan, Prices, PromptShape, check_usage

ROOT = Path(__file__).resolve().parents[1]


def sample_plan(**overrides):
    kwargs = dict(
        shape=PromptShape(system_tokens=4000, tools_tokens=2000, history_tokens=0, user_tokens=500),
        prices=Prices(input_per_mtok=3.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75),
        calls_per_day=1000,
        hit_rate=0.9,
        writes_per_day=1,
    )
    kwargs.update(overrides)
    return Plan(**kwargs)


class PlanMath(unittest.TestCase):
    def test_uncached_cost(self):
        # 1000 calls * 6500 tokens * $3 / 1M
        self.assertAlmostEqual(sample_plan().uncached_cost_per_day(), 19.5)

    def test_cached_cost(self):
        # prefix 6000: 1 write at 3.75, 900 hits at 0.3, 99 misses at 3.0
        # volatile 500 * 1000 calls at 3.0; all per 1M tokens
        expected = (6000 * 3.75 + 900 * 6000 * 0.3 + 99 * 6000 * 3.0 + 1000 * 500 * 3.0) / 1e6
        self.assertAlmostEqual(sample_plan().cached_cost_per_day(), expected)

    def test_savings_positive(self):
        report = sample_plan().report()
        self.assertGreater(report["savings_per_day"], 0)
        self.assertEqual(report["verdict"], "caching pays at this volume")

    def test_break_even_hits_offsets_write_premium(self):
        # write premium: 6000 * (3.75 - 3.0) / 1M; saving per hit: 6000 * (3.0 - 0.3) / 1M
        self.assertAlmostEqual(sample_plan().break_even_hits(), 0.75 / 2.7)

    def test_no_write_premium_breaks_even_immediately(self):
        plan = sample_plan(prices=Prices(3.0, 0.3, None))
        self.assertEqual(plan.break_even_hits(), 0.0)

    def test_read_price_above_input_never_pays(self):
        plan = sample_plan(prices=Prices(3.0, 3.5, 3.75))
        self.assertIsNone(plan.break_even_hits())
        self.assertLess(plan.savings_per_day(), 0)

    def test_low_volume_long_ttl_can_lose_money(self):
        # One call a day, always a write, never a read.
        plan = sample_plan(calls_per_day=1, hit_rate=0.0, writes_per_day=1)
        self.assertLess(plan.savings_per_day(), 0)

    def test_validation_rejects_impossible_hit_and_write_counts(self):
        with self.assertRaises(ValueError):
            sample_plan(calls_per_day=10, hit_rate=1.0, writes_per_day=1).report()

    def test_checklist_flags_short_prefix(self):
        plan = sample_plan(shape=PromptShape(system_tokens=300, user_tokens=100))
        self.assertTrue(any("1024" in item for item in plan.checklist()))


class CheckUsage(unittest.TestCase):
    def test_anthropic_hit(self):
        result = check_usage({
            "input_tokens": 120,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 6000,
            "output_tokens": 200,
        })
        self.assertTrue(result["hit"])
        self.assertEqual(result["total_input_tokens"], 6120)
        self.assertAlmostEqual(result["hit_ratio"], 6000 / 6120, places=4)

    def test_anthropic_write_only(self):
        result = check_usage({"input_tokens": 120, "cache_creation_input_tokens": 6000,
                              "cache_read_input_tokens": 0})
        self.assertFalse(result["hit"])
        self.assertEqual(result["cache_write_tokens"], 6000)

    def test_openai_hit_inside_full_response(self):
        result = check_usage({"usage": {"prompt_tokens": 6500,
                                        "prompt_tokens_details": {"cached_tokens": 6000}}})
        self.assertEqual(result["provider_shape"], "openai")
        self.assertTrue(result["hit"])
        self.assertEqual(result["uncached_input_tokens"], 500)

    def test_openai_miss(self):
        result = check_usage({"usage": {"prompt_tokens": 6500,
                                        "prompt_tokens_details": {"cached_tokens": 0}}})
        self.assertFalse(result["hit"])

    def test_unknown_shape_raises(self):
        with self.assertRaises(ValueError):
            check_usage({"something": 1})


class Cli(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        return subprocess.run(
            [sys.executable, str(ROOT / "prompt_cache_planner.py"), *args],
            capture_output=True, text=True, input=stdin,
        )

    def test_plan_json(self):
        proc = self.run_cli(
            "plan", "--system-tokens", "4000", "--tools-tokens", "2000",
            "--user-tokens", "500", "--calls-per-day", "1000",
            "--input-price", "3", "--cache-read-price", "0.3",
            "--cache-write-price", "3.75", "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["cacheable_tokens"], 6000)
        self.assertGreater(report["savings_percent"], 0)

    def test_check_usage_stdin(self):
        proc = self.run_cli("check-usage", "-", stdin=json.dumps(
            {"usage": {"prompt_tokens": 2006, "prompt_tokens_details": {"cached_tokens": 1920}}}))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("hit: True", proc.stdout)

    def test_bad_input_exits_nonzero(self):
        proc = self.run_cli("plan", "--calls-per-day", "10",
                            "--input-price", "3", "--cache-read-price", "0.3")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
