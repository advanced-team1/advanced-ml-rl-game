"""Phase 1 validation (Member 5): reward review, map routes, episode smoke tests.

These tests only read the shared game. They search the real transition rules
(``HauntedHouseEnv.resolve_action``) instead of hard-coding the map, so they
keep working if the map or rewards are revised, and they fail with a clear
message if a revision breaks the design.
"""

from collections import deque
from dataclasses import replace
from math import inf
from pathlib import Path
from random import Random
import unittest

from haunted.config import load_config
from haunted.environment import Action, HauntedHouseEnv, State


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "base.json"
GAME_DESIGN = ROOT / "docs" / "game_design.md"

# The route documented in the README and docs/game_design.md.
DOCUMENTED_ROUTE = (
    [Action.DOWN] * 4 + [Action.UP] * 2 + [Action.RIGHT] * 6 + [Action.UP] * 2
)


def start_state(env):
    return State(env.config.grid.positions("S")[0])


def search(env, *, allow_keys=True):
    """Breadth-first search over (position, key mask) using the shared rules.

    Returns (shortest success path, {ghost cell: shortest path into it},
    set of reachable non-terminal states). Paths are tuples of actions.
    """
    start = start_state(env)
    queue = deque([(start, ())])
    seen = {start}
    success_path = None
    ghost_paths = {}
    while queue:
        state, path = queue.popleft()
        for action in Action:
            outcome = env.resolve_action(state, action)
            new_path = path + (action,)
            if outcome.terminated:
                if outcome.success:
                    success_path = success_path or new_path
                else:
                    ghost_paths.setdefault(outcome.state.position, new_path)
            elif outcome.state not in seen and (
                allow_keys or outcome.state.collected_mask == 0
            ):
                seen.add(outcome.state)
                queue.append((outcome.state, new_path))
    return success_path, ghost_paths, seen


def best_returns(env, max_steps):
    """Best total reward for each way an episode can end within the step cap."""
    best = {"success": -inf, "failure": -inf, "truncated": -inf}
    frontier = {start_state(env): 0.0}
    for step in range(1, max_steps + 1):
        following = {}
        for state, total in frontier.items():
            for action in Action:
                outcome = env.resolve_action(state, action)
                new_total = total + outcome.reward
                if outcome.terminated:
                    kind = "success" if outcome.success else "failure"
                    best[kind] = max(best[kind], new_total)
                elif step == max_steps:
                    best["truncated"] = max(best["truncated"], new_total)
                elif new_total > following.get(outcome.state, -inf):
                    following[outcome.state] = new_total
        frontier = following
    return best


def blocked_action(env):
    """An action that bounces off a wall or boundary at the start cell."""
    start = start_state(env)
    for action in Action:
        outcome = env.resolve_action(start, action)
        if outcome.state == start and not outcome.terminated:
            return action
    raise AssertionError("the start cell has no blocked direction")


def replay(env, actions, *, seed=101):
    env.reset(seed=seed)
    return [env.step(action) for action in actions]


class Phase1Case(unittest.TestCase):
    def setUp(self):
        self.config = load_config(BASE_CONFIG)
        self.env = HauntedHouseEnv(self.config)
        self.rewards = self.config.rewards
        self.success_path, self.ghost_paths, self.reachable = search(self.env)


class RewardConfigurationReview(Phase1Case):
    def totals(self):
        r = self.rewards
        return {
            "ghost": r.step + r.hazard,
            "blocked": r.step + r.blocked_move,
            "move": r.step,
            "key": r.step + r.collectible,
            "exit": r.step + r.exit,
        }

    def test_reward_signs(self):
        r = self.rewards
        for name in ("step", "blocked_move", "hazard"):
            self.assertLess(getattr(r, name), 0, f"{name} should be a penalty")
        for name in ("collectible", "exit"):
            self.assertGreater(getattr(r, name), 0, f"{name} should be a bonus")

    def test_action_totals_match_the_design_table(self):
        # docs/game_design.md: ordinary -1, blocked -11, key +29, ghost -31, exit +99.
        self.assertEqual(
            self.totals(),
            {"ghost": -31, "blocked": -11, "move": -1, "key": 29, "exit": 99},
        )

    def test_reward_ordering_makes_sense(self):
        t = self.totals()
        self.assertLess(t["ghost"], t["blocked"])
        self.assertLess(t["blocked"], t["move"])
        self.assertLess(t["move"], t["key"])
        self.assertLess(t["key"], t["exit"])

    def test_best_return_matches_the_documented_route(self):
        r = self.rewards
        documented = len(DOCUMENTED_ROUTE) * r.step + r.collectible + r.exit
        self.assertEqual(documented, 116)
        best = best_returns(self.env, self.config.max_steps)
        self.assertEqual(best["success"], documented)

    def test_success_beats_failure_and_timeout(self):
        best = best_returns(self.env, self.config.max_steps)
        self.assertGreater(best["success"], 0)
        self.assertGreater(best["success"], best["failure"])
        self.assertGreater(best["success"], best["truncated"])

    def test_key_cannot_be_farmed(self):
        # Revisiting a collected key must cost a plain step, not pay again.
        env = HauntedHouseEnv(self.config)
        key_cell = self.config.grid.positions("C")[0]
        env.reset(seed=101)
        state = start_state(env)
        for action in self.success_path:
            if state.collected_mask:
                break
            state = env.step(action).state
        self.assertTrue(state.collected_mask)
        self.assertEqual(state.position, key_cell)
        away = env.step(Action.UP)
        back = env.step(Action.DOWN)
        self.assertEqual(away.reward, self.rewards.step)
        self.assertEqual(back.reward, self.rewards.step)

    def test_step_limit_leaves_room_for_the_best_route(self):
        self.assertIsNotNone(self.success_path)
        self.assertLess(len(self.success_path), self.config.max_steps)


class MapRouteValidation(Phase1Case):
    def test_shortest_safe_route_matches_the_documented_route(self):
        self.assertEqual(len(self.success_path), len(DOCUMENTED_ROUTE))
        outcomes = replay(self.env, DOCUMENTED_ROUTE)
        self.assertTrue(outcomes[-1].success)
        self.assertEqual(sum(o.reward for o in outcomes), 116)

    def test_exit_is_unreachable_without_the_key(self):
        success_path, _, seen = search(self.env, allow_keys=False)
        self.assertIsNone(success_path)
        self.assertTrue(all(state.collected_mask == 0 for state in seen))

    def test_key_is_reachable_before_any_ghost_or_the_exit(self):
        self.assertTrue(any(state.collected_mask for state in self.reachable))

    def test_every_ghost_can_be_entered(self):
        self.assertEqual(
            set(self.ghost_paths), set(self.config.grid.positions("G"))
        )

    def test_no_sealed_floor_cells(self):
        floor = {
            position
            for tile in ".SC"
            for position in self.config.grid.positions(tile)
        }
        visited = {state.position for state in self.reachable}
        self.assertEqual(floor - visited, set(), "unreachable floor cells")

    @unittest.skipUnless(GAME_DESIGN.exists(), "docs/game_design.md not found")
    def test_design_doc_grid_matches_the_map_file(self):
        lines = GAME_DESIGN.read_text(encoding="utf-8").splitlines()
        start = lines.index("```text") + 1
        end = lines.index("```", start)
        self.assertEqual(tuple(lines[start:end]), self.config.grid.rows)


class EpisodeSmokeTests(Phase1Case):
    def padded(self, path):
        """Blocked moves first so the final action of `path` lands on the cap."""
        padding = [blocked_action(self.env)] * (self.config.max_steps - len(path))
        return padding + list(path)

    def test_successful_episode(self):
        outcomes = replay(self.env, self.success_path)
        last = outcomes[-1]
        self.assertTrue(last.terminated and last.success)
        self.assertFalse(last.truncated)
        self.assertFalse(any(o.terminated or o.truncated for o in outcomes[:-1]))
        self.assertEqual(sum(o.reward for o in outcomes), 116)
        self.assertEqual(len(outcomes), 14)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(Action.UP)

    def test_failed_episode_for_every_ghost(self):
        for ghost, path in self.ghost_paths.items():
            with self.subTest(ghost=ghost):
                outcomes = replay(self.env, path)
                last = outcomes[-1]
                self.assertTrue(last.terminated)
                self.assertFalse(last.success)
                self.assertFalse(last.truncated)
                self.assertEqual(last.state.position, ghost)
                self.assertEqual(
                    last.reward, self.rewards.step + self.rewards.hazard
                )
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    self.env.step(Action.UP)

    def test_truncated_episode_at_the_configured_cap(self):
        cap = self.config.max_steps
        outcomes = replay(self.env, [blocked_action(self.env)] * cap)
        self.assertFalse(any(o.truncated for o in outcomes[:-1]))
        last = outcomes[-1]
        self.assertTrue(last.truncated)
        self.assertFalse(last.terminated or last.success)
        self.assertEqual(len(outcomes), cap)
        blocked_total = self.rewards.step + self.rewards.blocked_move
        self.assertEqual(sum(o.reward for o in outcomes), cap * blocked_total)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(Action.UP)

    def test_success_on_the_last_allowed_action_is_not_truncated(self):
        outcomes = replay(self.env, self.padded(self.success_path))
        self.assertEqual(len(outcomes), self.config.max_steps)
        self.assertTrue(outcomes[-1].success)
        self.assertFalse(outcomes[-1].truncated)

    def test_ghost_on_the_last_allowed_action_is_not_truncated(self):
        for ghost, path in self.ghost_paths.items():
            with self.subTest(ghost=ghost):
                outcomes = replay(self.env, self.padded(path))
                self.assertTrue(outcomes[-1].terminated)
                self.assertFalse(outcomes[-1].success or outcomes[-1].truncated)

    def test_reset_after_every_ending_starts_a_clean_episode(self):
        endings = [
            [blocked_action(self.env)] * self.config.max_steps,
            *self.ghost_paths.values(),
            self.success_path,
        ]
        for path in endings:
            replay(self.env, path)
            self.assertEqual(self.env.reset(seed=102), start_state(self.env))
        # The step counter was cleared too: a full route is not cut short.
        outcomes = [self.env.step(action) for action in self.success_path]
        self.assertTrue(outcomes[-1].success)

    def test_outcomes_do_not_depend_on_the_seed(self):
        # Movement is deterministic, so held-out seeds only matter for
        # stochastic policies (see docs/phase1_validation.md).
        seeds = (*self.config.evaluation.training_seeds, *self.config.evaluation.pilot_seeds)
        results = {tuple(replay(self.env, self.success_path, seed=s)) for s in seeds}
        self.assertEqual(len(results), 1)

    def test_random_play_always_ends_with_consistent_flags(self):
        r = self.rewards
        allowed = {
            r.step,
            r.step + r.blocked_move,
            r.step + r.collectible,
            r.step + r.hazard,
            r.step + r.exit,
        }
        cap = self.config.max_steps
        for seed in range(300):
            rng = Random(seed)
            self.env.reset(seed=seed)
            for count in range(1, cap + 1):
                outcome = self.env.step(rng.choice(list(Action)))
                self.assertIn(outcome.reward, allowed)
                self.assertFalse(outcome.terminated and outcome.truncated)
                if outcome.success:
                    self.assertTrue(outcome.terminated)
                    self.assertTrue(outcome.state.collected_mask, "exit opened without a key")
                if outcome.terminated or outcome.truncated:
                    break
            else:
                self.fail(f"seed {seed}: no ending within {cap} actions")
            if outcome.truncated:
                self.assertEqual(count, cap)
            self.assertLessEqual(count, cap)


if __name__ == "__main__":
    unittest.main()
