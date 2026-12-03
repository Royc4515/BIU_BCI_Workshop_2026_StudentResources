"""Main loop and screen state machine.

MENU -> BRIEF (instructions + countdown) -> PLAY -> REPORT (type the count) -> RESULTS -> MENU
"""

from __future__ import annotations

import time
from enum import Enum, auto
from pathlib import Path

import pygame

from .config import DIFFICULTIES, AppConfig, GameMode, GoalConfig, ViewMode
from .focus_source import FocusSource, KeyboardFocusSource, open_source
from .markers import MarkerOutlet
from .opponent import ComputerOpponent, ConstantOpponent
from .render import (BAD, GOLD, GOOD, PANEL, TEXT, TEXT_DIM, WARN, FONTS_CACHE, Frame, POVRenderer,
                     SideRenderer, draw_hud, text)
from .session import Progress, RoundResult, RoundSession

BRIEF_S = 6.0  # instructions + 3-2-1 countdown


class Screen(Enum):
    MENU = auto()
    BRIEF = auto()
    PLAY = auto()
    REPORT = auto()
    RESULTS = auto()


class FocusTugApp:
    def __init__(self, cfg: AppConfig, source_kind: str = "auto", value_format: str = "p") -> None:
        self.cfg = cfg
        self.source_kind = source_kind
        self.value_format = value_format
        pygame.init()
        flags = pygame.FULLSCREEN if cfg.fullscreen else 0
        self.surf = pygame.display.set_mode((cfg.width, cfg.height), flags)
        pygame.display.set_caption("Focus Tug-of-War")
        self.size = self.surf.get_size()
        self.fonts = FONTS_CACHE.get(self.size[1])
        self.renderers = {ViewMode.SIDE: SideRenderer(self.size), ViewMode.POV: POVRenderer(self.size)}
        self.clock = pygame.time.Clock()
        self.markers = MarkerOutlet(cfg.send_markers)
        self.progress = Progress.load(cfg.goal)
        self.source: FocusSource = KeyboardFocusSource()
        self.source_error = ""
        self.connect_source()
        self.screen = Screen.MENU
        self.session: RoundSession | None = None
        self.brief_t = 0.0
        self.report_text = ""
        self.result: RoundResult | None = None
        self.result_msg = ""
        self._goal_marker_sent = False
        self.running = True

    # ------------------------------------------------------------ helpers
    def connect_source(self) -> None:
        self._splash("Looking for a focus stream (LSL)...")
        self.source.close()
        try:
            self.source = open_source(self.source_kind, self.value_format)
            self.source_error = ""
        except Exception as exc:  # explicit kind not found: fall back but tell the user
            self.source = KeyboardFocusSource()
            self.source_error = str(exc)

    def _splash(self, msg: str) -> None:
        self.surf.fill(PANEL)
        text(self.surf, self.fonts.mid, msg, (self.size[0] / 2, self.size[1] / 2))
        pygame.display.flip()
        pygame.event.pump()

    def _goal(self) -> GoalConfig:
        g = self.cfg.goal
        return GoalConfig(level=self.progress.level, hold_s=self.progress.hold_s, session_s=g.session_s,
                          game_round_s=g.game_round_s, adapt=g.adapt, level_step=g.level_step,
                          hold_step_s=g.hold_step_s, level_min=g.level_min, level_max=g.level_max,
                          hold_max_s=g.hold_max_s)

    def _new_session(self) -> RoundSession:
        goal = self._goal()
        if self.cfg.mode == GameMode.TRAINING:
            opp = ConstantOpponent(goal.level)
            label = f"target {goal.level:.2f}"
        else:
            d = DIFFICULTIES[self.cfg.difficulty_index]
            base = goal.level if d.base < 0 else None
            opp = ComputerOpponent(d, base_override=base)
            label = d.name
        return RoundSession(self.cfg, label, opp, goal, seed=int(time.time()))

    # ------------------------------------------------------------- events
    def handle_key(self, key: int, uni: str) -> None:
        if self.screen == Screen.MENU:
            self._menu_key(key)
        elif self.screen in (Screen.BRIEF, Screen.PLAY):
            if key == pygame.K_ESCAPE:
                self.markers.send("round_abort")
                self.screen = Screen.MENU
            elif key == pygame.K_v:
                self.cfg.view = ViewMode.POV if self.cfg.view == ViewMode.SIDE else ViewMode.SIDE
                self.markers.send("view", view=self.cfg.view.value)
            elif key == pygame.K_a:
                self.source.toggle_artifact()
        elif self.screen == Screen.REPORT:
            if uni.isdigit() and len(self.report_text) < 3:
                self.report_text += uni
            elif key == pygame.K_BACKSPACE:
                self.report_text = self.report_text[:-1]
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.report_text:
                self._finish(int(self.report_text))
        elif self.screen == Screen.RESULTS:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_ESCAPE):
                self.screen = Screen.MENU

    def _menu_key(self, key: int) -> None:
        g = self.cfg.goal
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_m:
            self.cfg.mode = GameMode.TRAINING if self.cfg.mode == GameMode.GAME else GameMode.GAME
        elif key == pygame.K_v:
            self.cfg.view = ViewMode.POV if self.cfg.view == ViewMode.SIDE else ViewMode.SIDE
        elif pygame.K_1 <= key <= pygame.K_4:
            self.cfg.difficulty_index = key - pygame.K_1
        elif key == pygame.K_UP:
            self.progress.level = round(min(g.level_max, self.progress.level + 0.05), 2)
        elif key == pygame.K_DOWN:
            self.progress.level = round(max(g.level_min, self.progress.level - 0.05), 2)
        elif key == pygame.K_RIGHT:
            self.progress.hold_s = min(g.hold_max_s, self.progress.hold_s + 5)
        elif key == pygame.K_LEFT:
            self.progress.hold_s = max(5.0, self.progress.hold_s - 5)
        elif key == pygame.K_t:
            self.cfg.rsvp.enabled = not self.cfg.rsvp.enabled
        elif key == pygame.K_r:
            self.connect_source()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.session = self._new_session()
            self.brief_t = 0.0
            self._goal_marker_sent = False
            self.screen = Screen.BRIEF

    def _finish(self, reported: int | None) -> None:
        assert self.session is not None
        res = self.session.result(reported)
        try:
            res.log_path = str(self.session.save_log())
        except OSError:
            res.log_path = None
        self.result_msg = self.progress.record(res, self.cfg.goal)
        try:
            self.progress.save()
        except OSError:
            pass
        self.markers.send("report", reported=reported, actual=res.rsvp_actual, verified=res.task_verified)
        self.result = res
        self.screen = Screen.RESULTS

    # ------------------------------------------------------------- update
    def update(self, dt: float) -> None:
        keys = pygame.key.get_pressed()
        self.source.set_effort(bool(keys[pygame.K_SPACE]))
        sample = self.source.poll()
        if self.screen == Screen.BRIEF:
            self.brief_t += dt
            if self.brief_t >= BRIEF_S:
                assert self.session is not None
                self.screen = Screen.PLAY
                s = self.session
                self.markers.send("round_start", mode=s.mode.value, view=self.cfg.view.value,
                                  opponent=s.opponent_label, goal_level=s.goal.level, goal_hold=s.goal.hold_s)
        elif self.screen == Screen.PLAY:
            s = self.session
            assert s is not None
            prev_idx = s.rsvp.index_at(s.t) if s.rsvp else -1
            s.update(dt, sample, time.monotonic())
            if s.rsvp:
                idx = s.rsvp.index_at(s.t)
                if idx != prev_idx and idx < len(s.rsvp.stimuli):
                    st = s.rsvp.stimuli[idx]
                    self.markers.send("rsvp", digit=st.digit, target=int(st.is_target))
            if s.goal.reached and not self._goal_marker_sent:
                self._goal_marker_sent = True
                self.markers.send("goal_reached", t=round(s.t, 2))
            if s.finished:
                self.markers.send("round_end", winner=s.physics.winner, t=round(s.t, 2))
                if s.rsvp:
                    self.report_text = ""
                    self.screen = Screen.REPORT
                else:
                    self._finish(None)

    # --------------------------------------------------------------- draw
    def frame(self) -> Frame:
        s = self.session
        assert s is not None
        st = s.physics.state
        stim = s.rsvp.current(s.t) if (s.rsvp and self.screen == Screen.PLAY) else None
        return Frame(
            t=s.t, position=st.position, velocity=st.velocity, focus=s.focus, opponent=s.opp_level,
            signal_ok=s.signal_ok, penalised=st.penalised, surging=getattr(s.opponent, "is_surging", False),
            goal_level=s.goal.level, hold_s=s.goal.hold_s, streak_s=s.goal.streak_s,
            best_streak_s=s.goal.best_streak_s, goal_reached=s.goal.reached, time_left=s.time_left,
            digit=None if stim is None else stim.digit, mode=s.mode.value, opponent_label=s.opponent_label,
            source_name=self.source.name, keyboard_hint=isinstance(self.source, KeyboardFocusSource),
        )

    def draw(self) -> None:
        if self.screen == Screen.MENU:
            self._draw_menu()
        elif self.screen in (Screen.BRIEF, Screen.PLAY):
            f = self.frame()
            self.renderers[self.cfg.view].draw(self.surf, f)
            draw_hud(self.surf, f, self.fonts)
            if self.screen == Screen.BRIEF:
                self._draw_brief()
        elif self.screen == Screen.REPORT:
            self._draw_report()
        elif self.screen == Screen.RESULTS:
            self._draw_results()
        pygame.display.flip()

    def _overlay(self, alpha: int = 200) -> None:
        ov = pygame.Surface(self.size, pygame.SRCALPHA)
        ov.fill((8, 10, 18, alpha))
        self.surf.blit(ov, (0, 0))

    def _draw_menu(self) -> None:
        w, h = self.size
        fn = self.fonts
        self.surf.fill(PANEL)
        text(self.surf, fn.big, "FOCUS TUG-OF-WAR", (w / 2, h * 0.10), GOLD)
        text(self.surf, fn.small, "Pull the rope with your attention. Focused: it comes to you. Distracted: it slips away.",
             (w / 2, h * 0.17), TEXT_DIM)
        d = DIFFICULTIES[self.cfg.difficulty_index]
        rows = [
            ("[M] Mode", "GAME (vs computer)" if self.cfg.mode == GameMode.GAME else "TRAINING (hold your goal)"),
            ("[V] View", "Side view" if self.cfg.view == ViewMode.SIDE else "First-person (POV)"),
            ("[1-4] Opponent", "(game mode only)" if self.cfg.mode == GameMode.TRAINING else
             f"{d.name}" + (f" (= your goal level {self.progress.level:.2f})" if d.base < 0
                            else f" (pulls at ~{d.base:.2f})")),
            ("[Up/Down] Goal level", f"{self.progress.level:.2f}   (focus value that counts as 'focused')"),
            ("[Left/Right] Goal hold", f"{self.progress.hold_s:.0f} s continuous"),
            ("[T] Counting task", "ON - silently count the 7s" if self.cfg.rsvp.enabled else "OFF (not recommended)"),
            ("[R] Focus source", self.source.name),
        ]
        y = h * 0.27
        for k, v in rows:
            text(self.surf, fn.mid, k, (w * 0.36, y), TEXT_DIM, "midright")
            text(self.surf, fn.mid, v, (w * 0.39, y), TEXT, "midleft")
            y += h * 0.075
        if self.source_error:
            text(self.surf, fn.small, self.source_error + "  -> using keyboard simulator", (w / 2, y), BAD)
        y += h * 0.05
        n = sum(1 for r in self.progress.history if r.get("mode") == "training")
        wins = sum(1 for r in self.progress.history if r.get("mode") == "training" and r.get("goal_reached"))
        text(self.surf, fn.small, f"Training history: {wins}/{n} sessions reached the goal", (w / 2, y), TEXT_DIM)
        text(self.surf, fn.mid, "ENTER to start  -  ESC to quit", (w / 2, h * 0.93), GOOD)

    def _draw_brief(self) -> None:
        w, h = self.size
        fn = self.fonts
        self._overlay(215)
        left = BRIEF_S - self.brief_t
        lines = [
            "Keep your eyes on the centre box the whole round.",
            f"Silently count every {self.cfg.rsvp.target_digit} you see. You'll report the count at the end."
            if self.cfg.rsvp.enabled else "Stay focused on the centre box.",
            "Relax your jaw and forehead. Don't talk, don't move.",
            "Focused -> the rope comes to you.  Distracted -> it slips away.",
        ]
        if self.cfg.mode == GameMode.TRAINING and self.session is not None:
            lines.append(f"Goal: stay above {self.session.goal.level:.2f} for {self.session.goal.hold_s:.0f}s in a row.")
        y = h * 0.22
        for ln in lines:
            text(self.surf, fn.mid, ln, (w / 2, y))
            y += h * 0.07
        if left <= 3.0:
            text(self.surf, fn.huge, str(int(left) + 1), (w / 2, h * 0.72), GOLD)
        else:
            text(self.surf, fn.small, "get ready...", (w / 2, h * 0.72), TEXT_DIM)

    def _draw_report(self) -> None:
        w, h = self.size
        fn = self.fonts
        self.surf.fill(PANEL)
        text(self.surf, fn.big, f"How many {self.cfg.rsvp.target_digit}s did you count?", (w / 2, h * 0.32))
        box = pygame.Rect(0, 0, int(w * 0.18), int(h * 0.16))
        box.center = (w // 2, int(h * 0.52))
        pygame.draw.rect(self.surf, (30, 36, 54), box, border_radius=12)
        pygame.draw.rect(self.surf, TEXT_DIM, box, 2, border_radius=12)
        text(self.surf, fn.big, self.report_text or "_", box.center, GOLD)
        text(self.surf, fn.small, "type the number, then ENTER", (w / 2, h * 0.68), TEXT_DIM)

    def _draw_results(self) -> None:
        w, h = self.size
        fn = self.fonts
        r = self.result
        assert r is not None
        self.surf.fill(PANEL)
        if r.mode == "game":
            title, col = {1: ("YOU WIN!", GOOD), -1: ("The computer won", BAD)}.get(
                r.winner, ("Time's up: " + ("you're ahead" if r.final_position > 0 else "computer ahead"),
                           GOOD if r.final_position > 0 else WARN))
        else:
            title, col = (("GOAL REACHED", GOLD) if r.goal_reached else ("Training session done", TEXT))
        text(self.surf, fn.big, title, (w / 2, h * 0.12), col)
        rows = [
            ("Goal", f"focus >= {r.goal_level:.2f} for {r.goal_hold_s:.0f}s"
                     + (f"  -> reached at {r.goal_reached_at_s:.0f}s" if r.goal_reached else "  -> not reached")),
            ("Best continuous streak", f"{r.best_streak_s:.1f} s"),
            ("Time above goal level", f"{100 * r.above_fraction:.0f}%"),
            ("Mean focus", f"{r.mean_focus:.2f}"),
            ("Signal lost", f"{100 * r.lost_fraction:.0f}% of the round"),
        ]
        if r.rsvp_actual is not None:
            ok = "verified" if r.task_verified else "NOT verified - focus result is doubtful"
            rows.append(("Count task", f"you said {r.rsvp_reported}, actual {r.rsvp_actual}  ({ok})"))
        y = h * 0.26
        for k, v in rows:
            text(self.surf, fn.mid, k, (w * 0.40, y), TEXT_DIM, "midright")
            text(self.surf, fn.mid, v, (w * 0.43, y), TEXT, "midleft")
            y += h * 0.075
        if self.result_msg:
            text(self.surf, fn.mid, self.result_msg, (w / 2, y + h * 0.03), GOLD)
        if r.log_path:
            p = Path(r.log_path)
            text(self.surf, fn.small, f"Trace saved: {p.parent.parent.name}/{p.parent.name}/{p.name}", (w / 2, h * 0.86), TEXT_DIM)
        text(self.surf, fn.mid, "ENTER for menu", (w / 2, h * 0.93), GOOD)

    # --------------------------------------------------------------- loop
    def run(self) -> None:
        try:
            while self.running:
                dt = self.clock.tick(self.cfg.fps) / 1000.0
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        self.running = False
                    elif ev.type == pygame.KEYDOWN:
                        self.handle_key(ev.key, ev.unicode)
                self.update(dt)
                self.draw()
        finally:
            try:
                self.progress.save()
            except OSError:
                pass
            self.source.close()
            pygame.quit()
