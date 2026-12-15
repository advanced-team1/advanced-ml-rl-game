"""Phase 3 harness checks (Member 5): seed freeze, run records, statistics, tables, plots.

The end-to-end tests use tiny training budgets so they stay fast. They check the
harness, not the quality of the trained policies.
"""

import contextlib
import copy
import csv
import io
import json
from pathlib import Path
from random import Random
import statistics
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from haunted import comparison as cmp
from haunted.agents.reinforce import ReinforceAgent
from haunted.config import load_config
from haunted.environment import Action, State


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"

REQUIRED_RECORD_FIELDS = (
    "schema_version", "run_id", "algorithm", "phase", "git_commit", "python_version", "machine",
    "map", "config", "hyperparameters", "repeat_index", "repeat_count", "training_seed",
    "evaluation_seeds", "evaluation_episodes", "mean_return", "success_rate", "training_seconds",
    "model_build_seconds", "convergence", "episode_records",
)


def silently(function, *args, **kwargs):
    """Call a harness stage without its progress lines."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def tiny_plan():
    plan = copy.deepcopy(cmp.DEFAULT_PLAN)
    plan["methods"]["q_learning"]["hyperparameters"]["episodes_per_seed"] = 30
    plan["methods"]["reinforce"]["episodes"] = 20
    return plan


def fake_record(method, index, *, returns, steps, success, ending_flags, seconds, build=None):
    """A minimal evaluated record with hand-picked numbers."""
    rows = [
        {"seed": 900 + i, "return": r, "success": s, "steps": n,
         "terminated": t, "truncated": not t}
        for i, (r, n, s, t) in enumerate(zip(returns, steps, success, ending_flags))
    ]
    return {
        "run_id": f"pilot-{method}-r{index}", "algorithm": method, "phase": "pilot",
        "status": "evaluated", "repeat_index": index, "training_seed": 100 + index,
        "deterministic": method == "value_iteration", "identical_episodes": False,
        "evaluation_episodes": len(rows), "episode_records": rows,
        "mean_return": statistics.fmean(returns), "success_rate": statistics.fmean(success),
        "training_seconds": seconds, "model_build_seconds": build,
        "policy": {"sha256": f"digest-{method}-{index}"},
        "hyperparameters": {"evaluation_action_rule": "test rule"},
        "training_budget": {"episodes": 10}, "timer_boundary": "test",
        "convergence": {"metric": "episode_return",
                        "points": [{"index": 1, "value": 1.0}, {"index": 2, "value": 2.0}]},
        "git_commit": "abc123", "machine": {"platform": "test", "processor": "test"},
        "map": {"id": "manor-v1", "sha256": "0" * 64}, "evaluation_seeds": [900, 901, 902, 903],
        "freeze": {"final_seed_list": None},
    }


class FinalSeedTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(BASE_CONFIG)

    def test_generated_seeds_follow_the_protocol(self):
        seeds = cmp.generate_final_seeds(self.config)
        self.assertEqual(len(seeds), self.config.evaluation.final_episode_count)
        self.assertEqual(seeds[0], 301)
        self.assertEqual(cmp.validate_final_seeds(seeds, self.config), tuple(seeds))
        taken = set(self.config.evaluation.training_seeds) | set(self.config.evaluation.pilot_seeds)
        self.assertTrue(taken.isdisjoint(seeds))

    def test_generator_skips_seeds_already_in_use(self):
        seeds = cmp.generate_final_seeds(self.config, start=self.config.evaluation.pilot_seeds[0] - 1)
        self.assertTrue(set(self.config.evaluation.pilot_seeds).isdisjoint(seeds))
        self.assertEqual(len(seeds), self.config.evaluation.final_episode_count)

    def test_rejects_lists_that_break_the_protocol(self):
        good = cmp.generate_final_seeds(self.config)
        pilot = self.config.evaluation.pilot_seeds[0]
        training = self.config.evaluation.training_seeds[0]
        bad = {
            "expected 30": good[:-1],
            "distinct": good[:-1] + [good[0]],
            "overlap": good[:-1] + [pilot],
            "overlap training": good[:-1] + [training],
            "integers": good[:-1] + [float(good[-1])],
            "integers booleans": good[:-1] + [True],
        }
        for name, seeds in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                cmp.validate_final_seeds(seeds, self.config)

    def test_release_round_trip_and_tampering(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "final_seeds.json"
            seeds = cmp.generate_final_seeds(self.config)
            cmp.write_final_seeds(path, seeds, self.config)
            loaded, digest = cmp.load_final_seeds(path, self.config)
            self.assertEqual(list(loaded), seeds)
            self.assertEqual(len(digest), 64)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["seeds"][0] = 9999
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "edited"):
                cmp.load_final_seeds(path, self.config)


class StatisticsTests(unittest.TestCase):
    def test_metric_stats_match_hand_calculation(self):
        stats = cmp.metric_stats([100.0, 110.0, 120.0])
        self.assertEqual((stats["n"], stats["mean"], stats["sd"]), (3, 110.0, 10.0))
        self.assertEqual((stats["min"], stats["max"]), (100.0, 120.0))
        self.assertIsNone(cmp.metric_stats([5.0])["sd"])

    def test_moving_average(self):
        self.assertEqual(cmp.moving_average([1, 2, 3, 4], 2), [1.0, 1.5, 2.5, 3.5])
        self.assertEqual(cmp.moving_average([4, 8], 1), [4.0, 8.0])

    def test_summary_matches_hand_calculation(self):
        records = [
            fake_record("q_learning", 1, returns=[100, 100, 100, 100], steps=[14] * 4,
                        success=[1, 1, 1, 1], ending_flags=[True] * 4, seconds=1.0),
            fake_record("q_learning", 2, returns=[110, 110, 110, 110], steps=[14] * 4,
                        success=[1, 1, 1, 1], ending_flags=[True] * 4, seconds=2.0),
            fake_record("q_learning", 3, returns=[-100, 120, 120, 120], steps=[10, 14, 14, 14],
                        success=[0, 1, 1, 1], ending_flags=[True] * 4, seconds=3.0),
            fake_record("value_iteration", 1, returns=[116] * 4, steps=[14] * 4,
                        success=[1] * 4, ending_flags=[True] * 4, seconds=0.002, build=0.001),
        ]
        records[3]["policy"]["sha256"] = "same"
        summary = cmp.summarize(records)
        q = summary["methods"]["q_learning"]
        run_means = [100.0, 110.0, 65.0]
        self.assertAlmostEqual(q["mean_return"]["mean"], statistics.fmean(run_means))
        self.assertAlmostEqual(q["mean_return"]["sd"], statistics.stdev(run_means))
        self.assertEqual((q["mean_return"]["min"], q["mean_return"]["max"]), (65.0, 110.0))
        self.assertAlmostEqual(q["success_rate"]["mean"], (1 + 1 + 0.75) / 3)
        self.assertEqual(q["run_count"], 3)
        self.assertEqual(q["total_episodes"], 12)
        self.assertEqual(q["episode_endings"], {"success": 11, "ghost": 1, "timeout": 0})
        vi = summary["methods"]["value_iteration"]
        self.assertAlmostEqual(vi["end_to_end_seconds"]["mean"], 0.003)
        self.assertIsNone(vi["mean_return"]["sd"])

    def test_metric_leaders_report_ties_and_count_model_build_time(self):
        vi = fake_record("value_iteration", 1, returns=[116], steps=[14],
                         success=[1], ending_flags=[True], seconds=0.1, build=2.0)
        q = fake_record("q_learning", 1, returns=[116], steps=[14],
                        success=[1], ending_flags=[True], seconds=1.0)
        lines = cmp.metric_leaders(cmp.summarize([vi, q]))
        self.assertIn("Value Iteration, Q-learning (116.00)", lines[0])
        self.assertIn("Value Iteration, Q-learning (100.0%)", lines[1])
        self.assertIn("Q-learning (1.0000 s)", lines[2])

    def test_summary_requires_evaluated_runs(self):
        record = fake_record("q_learning", 1, returns=[1], steps=[1], success=[1],
                             ending_flags=[True], seconds=1.0)
        record["status"] = "trained"
        with self.assertRaises(ValueError):
            cmp.summarize([record])


class PolicyWrapperTests(unittest.TestCase):
    def test_greedy_reinforce_picks_the_most_likely_action_without_sampling(self):
        agent = ReinforceAgent()
        state = State((1, 1))
        agent.logits[state] = {a: 0.0 for a in agent.actions}
        agent.logits[state][Action.LEFT] = 2.0
        greedy = cmp.GreedyReinforce(agent)
        self.assertEqual({greedy(state, Random(s)) for s in range(20)}, {Action.LEFT})

    def test_table_policy_plays_its_table(self):
        state = State((1, 1))
        self.assertEqual(cmp.TablePolicy({state: Action.DOWN})(state, Random(0)), Action.DOWN)


class PipelineTests(unittest.TestCase):
    """Train, freeze, evaluate and report with tiny budgets."""

    @classmethod
    def setUpClass(cls):
        cls.config = load_config(BASE_CONFIG)
        cls.tmp = TemporaryDirectory()
        cls.runs = Path(cls.tmp.name) / "runs"
        cls.out = Path(cls.tmp.name) / "results"
        cls.plan = tiny_plan()
        silently(cmp.train_stage, cls.config, BASE_CONFIG, cls.plan, "pilot", cls.runs)
        cls.records = silently(cmp.evaluate_stage, cls.config, BASE_CONFIG, cls.plan, "pilot", cls.runs)
        cls.summary = silently(cmp.report_stage, "pilot", cls.runs, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def record(self, method, index):
        return next(r for r in self.records if r["run_id"] == f"pilot-{method}-r{index}")

    def test_records_follow_the_documented_format(self):
        for record in self.records:
            with self.subTest(run=record["run_id"]):
                for field in REQUIRED_RECORD_FIELDS:
                    self.assertIn(field, record)
                saved = json.loads((self.runs / record["run_id"] / "record.json").read_text("utf-8"))
                self.assertEqual(saved["run_id"], record["run_id"])
                points = record["convergence"]["points"]
                self.assertEqual([p["index"] for p in points], list(range(1, len(points) + 1)))
                self.assertEqual(record["map"]["sha256"], self.config.grid.digest)

    def test_run_and_episode_counts(self):
        counts = {m: sum(r["algorithm"] == m for r in self.records) for m in cmp.METHODS}
        self.assertEqual(counts, {"value_iteration": 3, "q_learning": 3, "reinforce": 3})
        for method in ("q_learning", "reinforce"):
            seeds = [self.record(method, i)["training_seed"] for i in (1, 2, 3)]
            self.assertEqual(seeds, list(self.config.evaluation.training_seeds))
        for record in self.records:
            self.assertEqual(record["evaluation_episodes"], len(self.config.evaluation.pilot_seeds))
            self.assertEqual(record["evaluation_seeds"], list(self.config.evaluation.pilot_seeds))
        self.assertTrue(set(self.records[0]["evaluation_seeds"]).isdisjoint(self.config.evaluation.training_seeds))

    def test_convergence_series_use_the_documented_metrics(self):
        self.assertEqual(self.record("value_iteration", 1)["convergence"]["metric"], "bellman_residual_by_sweep")
        self.assertEqual(self.record("q_learning", 1)["convergence"]["metric"], "episode_return")
        self.assertEqual(self.record("reinforce", 1)["convergence"]["metric"], "episode_return")

    def test_record_metrics_equal_the_episode_rows(self):
        for record in self.records:
            rows = record["episode_records"]
            self.assertAlmostEqual(record["mean_return"], statistics.fmean(r["return"] for r in rows))
            self.assertAlmostEqual(record["success_rate"], statistics.fmean(r["success"] for r in rows))

    def test_value_iteration_is_deterministic_and_optimal(self):
        for index in (1, 2, 3):
            record = self.record("value_iteration", index)
            self.assertEqual((record["mean_return"], record["success_rate"]), (116.0, 1.0))
            self.assertIsNone(record["training_seed"])
            self.assertGreater(record["model_build_seconds"], 0)
        self.assertEqual(self.summary["methods"]["value_iteration"]["distinct_policies"], 1)

    def test_independent_runs_produce_different_policies(self):
        for method in ("q_learning", "reinforce"):
            self.assertEqual(self.summary["methods"][method]["distinct_policies"], 3)

    def test_table_numbers_match_the_raw_records(self):
        with (self.out / "comparison_table.csv").open(encoding="utf-8", newline="") as handle:
            rows = {r["method"]: r for r in csv.DictReader(handle)}
        for method, label in cmp.LABELS.items():
            runs = [r for r in self.records if r["algorithm"] == method]
            means = [statistics.fmean(row["return"] for row in r["episode_records"]) for r in runs]
            expected = f"{statistics.fmean(means):.2f} ± {statistics.stdev(means):.2f}"
            self.assertEqual(rows[label]["mean_return"], expected)
            rates = [statistics.fmean(row["success"] for row in r["episode_records"]) for r in runs]
            self.assertEqual(
                rows[label]["success_rate"],
                f"{statistics.fmean(rates) * 100:.1f} ± {statistics.stdev(rates) * 100:.1f}".replace(" ±", "% ±") + "%",
            )
            for run in runs:
                self.assertIn(run["run_id"], rows[label]["run_ids"])
        text = (self.out / "results.md").read_text(encoding="utf-8")
        for record in self.records:
            self.assertIn(record["run_id"], text)

    def test_every_figure_is_valid_svg_with_the_right_values(self):
        names = ["returns", "success_rate", "training_time", "convergence_value_iteration",
                 "convergence_q_learning", "convergence_reinforce"]
        for name in names:
            with self.subTest(figure=name):
                root = ET.parse(self.out / f"{name}.svg").getroot()
                self.assertTrue(root.tag.endswith("svg"))
                self.assertTrue(any(el.tag.endswith("title") and el.text for el in root.iter()))
        desc = ET.parse(self.out / "returns.svg").getroot().find("{http://www.w3.org/2000/svg}desc").text
        self.assertIn("Value Iteration: 116.00", desc)
        for label in cmp.LABELS.values():
            self.assertIn(label, desc)

    def test_series_summary_keeps_the_plot_inputs(self):
        saved = json.loads((self.out / "series_summary.json").read_text("utf-8"))
        q = saved["methods"]["q_learning"]
        self.assertEqual(q["run_ids"], [f"pilot-q_learning-r{i}" for i in (1, 2, 3)])
        episodes = 30 * len(self.config.evaluation.training_seeds)
        for data in q["plot_inputs"].values():
            self.assertEqual(len(data["values"]), episodes)
        self.assertIn("sample standard deviation", saved["variability_statistic"])


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(BASE_CONFIG)
        self.tmp = TemporaryDirectory()
        self.runs = Path(self.tmp.name) / "runs"
        self.plan = tiny_plan()
        silently(cmp.train_stage, self.config, BASE_CONFIG, self.plan, "pilot", self.runs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_editing_a_policy_after_the_freeze_blocks_evaluation(self):
        policy = self.runs / "pilot-q_learning-r2" / "policy.json"
        policy.write_text(policy.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(cmp.FreezeError, "pilot-q_learning-r2"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, self.plan, "pilot", self.runs)

    def test_changing_the_plan_after_the_freeze_blocks_evaluation(self):
        changed = copy.deepcopy(self.plan)
        changed["methods"]["reinforce"]["hyperparameters"]["learning_rate"] = 0.5
        with self.assertRaisesRegex(cmp.FreezeError, "plan"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, changed, "pilot", self.runs)

    def test_changing_the_action_rule_after_the_freeze_blocks_evaluation(self):
        changed = copy.deepcopy(self.plan)
        changed["methods"]["reinforce"]["evaluation_action_rule"] = "greedy"
        with self.assertRaisesRegex(cmp.FreezeError, "plan"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, changed, "pilot", self.runs)

    def test_training_will_not_overwrite_a_freeze_without_force(self):
        with self.assertRaisesRegex(cmp.FreezeError, "already exists"):
            cmp.train_stage(self.config, BASE_CONFIG, self.plan, "pilot", self.runs)

    def test_evaluation_needs_a_freeze_record(self):
        with self.assertRaisesRegex(cmp.FreezeError, "not found"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, self.plan, "final", self.runs, None)

    def test_final_phase_needs_a_valid_released_seed_list(self):
        silently(cmp.train_stage, self.config, BASE_CONFIG, self.plan, "final", self.runs)
        with self.assertRaisesRegex(ValueError, "--seeds"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, self.plan, "final", self.runs, None)

        overlapping = cmp.generate_final_seeds(self.config)[:-1] + [self.config.evaluation.pilot_seeds[0]]
        bad = Path(self.tmp.name) / "bad_seeds.json"
        bad.write_text(json.dumps({"seeds": overlapping, "seeds_sha256": cmp.canonical_digest(overlapping)}))
        with self.assertRaisesRegex(ValueError, "overlap"):
            cmp.evaluate_stage(self.config, BASE_CONFIG, self.plan, "final", self.runs, bad)

        good = Path(self.tmp.name) / "final_seeds.json"
        released = cmp.write_final_seeds(good, cmp.generate_final_seeds(self.config), self.config)
        records = silently(cmp.evaluate_stage, self.config, BASE_CONFIG, self.plan, "final", self.runs, good)
        self.assertEqual(len(records), 9)
        for record in records:
            self.assertEqual(record["evaluation_episodes"], 30)
            self.assertEqual(record["evaluation_seeds"], released["seeds"])
            self.assertEqual(record["freeze"]["final_seed_list"]["seeds_sha256"], released["seeds_sha256"])


class PlanTests(unittest.TestCase):
    def test_default_plan_is_valid(self):
        self.assertEqual(set(cmp.load_plan(None)["methods"]), set(cmp.METHODS))

    def test_unknown_hyperparameter_is_rejected(self):
        plan = copy.deepcopy(cmp.DEFAULT_PLAN)
        plan["methods"]["reinforce"]["hyperparameters"]["momentum"] = 0.9
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "momentum"):
                cmp.load_plan(path)

    def test_success_warmup_plan_uses_two_stages_and_records_game_returns(self):
        plan = tiny_plan()
        plan["methods"]["reinforce"]["success_warmup_episodes"] = 8
        config = load_config(BASE_CONFIG)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            outcome = cmp._train_one("reinforce", config, cmp.load_plan(path), root, 101)
            self.assertTrue(outcome["policy_file"].exists())
            self.assertEqual(
                [(stage["training_signal"], stage["episodes"]) for stage in outcome["training_stages"]],
                [("success", 8), ("return", 12)],
            )
            points = outcome["convergence"]["points"]
            self.assertEqual(len(points), 20)
            self.assertTrue(any(point["value"] < 0 for point in points[:8]))

            plan["methods"]["reinforce"]["success_warmup_episodes"] = 20
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "success_warmup_episodes"):
                cmp.load_plan(path)

    def test_bad_action_rule_is_rejected(self):
        plan = copy.deepcopy(cmp.DEFAULT_PLAN)
        plan["methods"]["reinforce"]["evaluation_action_rule"] = "random"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaises(ValueError):
                cmp.load_plan(path)


if __name__ == "__main__":
    unittest.main()
