"""Unit tests for the pure game logic. Run: python -m pytest Scripts/focus_tug_of_war -q"""

from __future__ import annotations

import time

from focus_tug_of_war.config import DIFFICULTIES, AppConfig, GameMode, GoalConfig, PhysicsConfig, RSVPConfig
from focus_tug_of_war.focus_source import FocusSample
from focus_tug_of_war.opponent import ComputerOpponent, ConstantOpponent
from focus_tug_of_war.physics import RopePhysics
from focus_tug_of_war.rsvp import RSVPTask
from focus_tug_of_war.session import GoalTracker, Progress, RoundSession

DT = 1 / 60


def run(phys: RopePhysics, seconds: float, focus: float | None, opp: float, ok: bool = True) -> None:
    for _ in range(int(seconds / DT)):
        phys.step(DT, focus, opp, ok)


# ------------------------------------------------------------------ physics

def test_focus_above_opponent_pulls_toward_player() -> None:
    p = RopePhysics(PhysicsConfig())
    run(p, 3, 0.8, 0.5)
    assert p.state.position > 0.1


def test_focus_below_opponent_slips_away() -> None:
    p = RopePhysics(PhysicsConfig())
    run(p, 3, 0.2, 0.5)
    assert p.state.position < -0.1


def test_sustained_advantage_wins_and_ends() -> None:
    p = RopePhysics(PhysicsConfig())
    run(p, 30, 0.8, 0.5)
    assert p.winner == 1 and p.state.position == 1.0


def test_artifact_freezes_rope() -> None:
    p = RopePhysics(PhysicsConfig(artifact_penalty_threshold=1.1))  # disable penalty for this test
    run(p, 2, 0.9, 0.5)
    run(p, 0.5, 0.9, 0.5, ok=False)  # let velocity bleed off
    frozen_at = p.state.position
    run(p, 2, 0.9, 0.5, ok=False)  # high "focus" during artifact must not be rewarded
    assert abs(p.state.position - frozen_at) < 0.01
    assert p.state.frozen


def test_frequent_artifacts_give_opponent_an_edge() -> None:
    p = RopePhysics(PhysicsConfig())
    run(p, 8, 0.5, 0.5, ok=False)
    assert p.state.penalised
    assert p.state.position < 0


def test_training_clamps_instead_of_ending() -> None:
    p = RopePhysics(PhysicsConfig(), clamp_edges=True)
    run(p, 30, 0.9, 0.5)
    assert p.state.position == 1.0 and p.winner == 0


def test_large_dt_is_clamped() -> None:
    p = RopePhysics(PhysicsConfig())
    p.step(5.0, 1.0, 0.0, True)  # e.g. window dragged; must not teleport
    assert abs(p.state.position) < 0.05


# --------------------------------------------------------------------- goal

def test_goal_requires_continuous_hold() -> None:
    g = GoalTracker(level=0.6, hold_s=5.0)
    t = 0.0
    for focus in [0.7] * 240 + [0.4] + [0.7] * 240:  # 4 s, dip, 4 s
        t += DT
        g.update(DT, t, focus, True)
    assert not g.reached
    for _ in range(90):  # +1.5 s -> 5.5 s continuous
        t += DT
        g.update(DT, t, 0.7, True)
    assert g.reached and g.best_streak_s >= 5.0


def test_signal_loss_does_not_break_streak() -> None:
    g = GoalTracker(level=0.6, hold_s=3.0)
    t = 0.0
    for i in range(300):
        t += DT
        g.update(DT, t, 0.7, (i % 50) > 5)
    assert g.reached
    assert g.lost_s > 0


# --------------------------------------------------------------------- RSVP

def test_rsvp_no_consecutive_targets_and_counts() -> None:
    cfg = RSVPConfig(target_prob=0.5)
    task = RSVPTask(cfg, 120, seed=3)
    flags = [s.is_target for s in task.stimuli]
    assert not any(a and b for a, b in zip(flags, flags[1:]))
    assert not flags[0]
    n = task.targets_shown(120)
    assert n == sum(flags[: len([s for s in task.stimuli if s.onset_s < 120])])
    assert task.score_report(n, 120) == (n, True)
    assert task.score_report(n + 3, 120)[1] is False


def test_rsvp_blank_between_digits() -> None:
    cfg = RSVPConfig()
    task = RSVPTask(cfg, 10, seed=1)
    assert task.current(0.1) is not None
    assert task.current(cfg.on_s + 0.05) is None


# ---------------------------------------------------------------- opponents

def test_opponent_stays_in_range() -> None:
    for d in DIFFICULTIES:
        opp = ComputerOpponent(d, base_override=0.6 if d.base < 0 else None, seed=1)
        levels = [opp.level(i * 0.1) for i in range(2000)]
        assert all(0.05 <= v <= 0.95 for v in levels)
    assert ConstantOpponent(0.55).level(12.0) == 0.55


# ------------------------------------------------------------------ session

def test_round_session_stale_stream_counts_as_lost() -> None:
    cfg = AppConfig(mode=GameMode.GAME)
    goal = GoalConfig(level=0.5, hold_s=5, game_round_s=10)
    s = RoundSession(cfg, "Medium", ConstantOpponent(0.5), goal, seed=1)
    old = FocusSample(0.9, False, 1.0, t=time.monotonic() - 10)
    s.update(DT, old, time.monotonic())
    assert not s.signal_ok


def test_round_session_finishes_on_time() -> None:
    cfg = AppConfig(mode=GameMode.TRAINING)
    goal = GoalConfig(level=0.5, hold_s=2, session_s=3)
    s = RoundSession(cfg, "target", ConstantOpponent(0.5), goal, seed=1)
    while not s.finished:
        now = time.monotonic()
        s.update(DT, FocusSample(0.7, False, 1.0, now), now)
    res = s.result(reported=s.rsvp.targets_shown(s.t) if s.rsvp else None)
    assert res.goal_reached and res.task_verified in (True, None)


def test_progress_adapts_hold(tmp_path) -> None:
    goal = GoalConfig(level=0.5, hold_s=20, hold_step_s=5)
    prog = Progress.load(goal, tmp_path)
    cfg = AppConfig(mode=GameMode.TRAINING)

    def result(reached: bool, verified: bool = True):
        s = RoundSession(cfg, "t", ConstantOpponent(0.5), goal, seed=1)
        r = s.result()
        r.goal_reached, r.task_verified, r.lost_fraction = reached, verified, 0.0
        return r

    prog.record(result(True), goal)
    assert prog.hold_s == 25
    prog.record(result(True, verified=False), goal)  # unverified: no change
    assert prog.hold_s == 25
    prog.record(result(False), goal)
    prog.record(result(False), goal)
    assert prog.hold_s == 20
    prog.save(tmp_path)
    assert Progress.load(goal, tmp_path).hold_s == 20
