"""Drawing code: side view, first-person (POV) view, and the shared HUD.

Design rule from the EEG side: the player's eyes stay on the RSVP digit at the
centre of the screen. All feedback (rope, meters) sits around it, in peripheral
vision, so following the action does not cause saccade artifacts in AF7/AF8.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

# ------------------------------------------------------------------- palette
SKY_TOP = (24, 32, 58)
SKY_BOTTOM = (70, 96, 140)
GROUND = (58, 92, 62)
GROUND_FAR = (44, 70, 50)
FIELD_LINE = (230, 230, 220)
ROPE = (196, 160, 106)
ROPE_DARK = (140, 108, 66)
RIBBON = (240, 64, 64)
PLAYER = (70, 150, 255)
CPU = (235, 80, 80)
CPU_GLOW = (255, 170, 60)
SKIN = (238, 196, 160)
TEXT = (240, 240, 245)
TEXT_DIM = (160, 170, 190)
GOOD = (80, 220, 120)
WARN = (250, 190, 60)
BAD = (240, 80, 80)
GOLD = (255, 210, 80)
PANEL = (12, 16, 28)


@dataclass
class Frame:
    """Everything a renderer needs for one frame (read-only snapshot)."""

    t: float
    position: float  # [-1, 1], +1 = player wins
    velocity: float
    focus: float | None
    opponent: float
    signal_ok: bool
    penalised: bool
    surging: bool
    goal_level: float
    hold_s: float
    streak_s: float
    best_streak_s: float
    goal_reached: bool
    time_left: float
    digit: int | None
    mode: str  # "game" | "training"
    opponent_label: str
    source_name: str
    keyboard_hint: bool


class Fonts:
    def __init__(self, h: int) -> None:
        self.huge = pygame.font.Font(None, int(h * 0.20))
        self.big = pygame.font.Font(None, int(h * 0.085))
        self.mid = pygame.font.Font(None, int(h * 0.050))
        self.small = pygame.font.Font(None, int(h * 0.036))


def _vgradient(size: tuple[int, int], top: tuple[int, int, int], bottom: tuple[int, int, int]) -> pygame.Surface:
    w, h = size
    surf = pygame.Surface((w, h))
    for y in range(h):
        u = y / max(1, h - 1)
        c = tuple(int(top[i] + (bottom[i] - top[i]) * u) for i in range(3))
        pygame.draw.line(surf, c, (0, y), (w, y))
    return surf


def text(surf: pygame.Surface, font: pygame.font.Font, msg: str, pos: tuple[float, float],
         color: tuple[int, int, int] = TEXT, anchor: str = "center") -> pygame.Rect:
    img = font.render(msg, True, color)
    rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    surf.blit(img, rect)
    return rect


# ------------------------------------------------------------- stick figures


def draw_side_puller(surf: pygame.Surface, feet_x: float, ground_y: float, facing: int, lean: float,
                     rope_y: float, color: tuple[int, int, int], robot: bool, scale: float, t: float) -> float:
    """Draw a figure pulling a horizontal rope. Returns the x of its hands.

    facing: +1 faces right, -1 faces left. lean: 0..1, how hard it leans back.
    """
    a = math.radians(8 + 32 * lean)  # lean-back angle from vertical
    back = -facing
    hip = (feet_x + back * 6 * scale, ground_y - 48 * scale)
    shoulder = (hip[0] + back * math.sin(a) * 58 * scale, hip[1] - math.cos(a) * 58 * scale)
    head = (shoulder[0] + back * math.sin(a) * 20 * scale, shoulder[1] - math.cos(a) * 20 * scale)
    hand_x = feet_x + facing * 46 * scale
    w = max(3, int(7 * scale))
    # legs: front leg braced forward, back leg under the hip
    pygame.draw.line(surf, color, hip, (feet_x + facing * 26 * scale, ground_y), w)
    pygame.draw.line(surf, color, hip, (feet_x + back * 14 * scale, ground_y), w)
    pygame.draw.line(surf, color, hip, shoulder, w + 2)
    pygame.draw.line(surf, color, shoulder, (hand_x, rope_y), w - 1)
    if robot:
        r = 15 * scale
        box = pygame.Rect(0, 0, 2 * r, 2 * r)
        box.center = (int(head[0]), int(head[1]))
        pygame.draw.rect(surf, color, box, border_radius=int(4 * scale))
        eye_y = box.centery - 2 * scale
        blink = 0.15 if (t % 4.0) < 0.12 else 1.0
        for dx in (-6, 6):
            pygame.draw.ellipse(surf, (255, 255, 255),
                                pygame.Rect(box.centerx + facing * 3 * scale + dx * scale - 3 * scale,
                                            eye_y - 3 * scale * blink, 6 * scale, 6 * scale * blink))
        pygame.draw.line(surf, color, (box.centerx, box.top), (box.centerx, box.top - 10 * scale), 2)
        pygame.draw.circle(surf, CPU_GLOW, (box.centerx, int(box.top - 12 * scale)), int(4 * scale))
    else:
        pygame.draw.circle(surf, SKIN, (int(head[0]), int(head[1])), int(15 * scale))
        pygame.draw.circle(surf, color, (int(head[0]), int(head[1] - 6 * scale)), int(13 * scale),
                           draw_top_left=True, draw_top_right=True)
    pygame.draw.circle(surf, SKIN if not robot else color, (int(hand_x), int(rope_y)), int(7 * scale))
    return hand_x


# --------------------------------------------------------------- side view


class SideRenderer:
    def __init__(self, size: tuple[int, int]) -> None:
        self.w, self.h = size
        self.sky = _vgradient((self.w, int(self.h * 0.74)), SKY_TOP, SKY_BOTTOM)

    def draw(self, surf: pygame.Surface, f: Frame) -> None:
        w, h = self.w, self.h
        cx = w / 2
        ground_y = h * 0.74
        rope_y = h * 0.64
        half = w * 0.15
        surf.blit(self.sky, (0, 0))
        pygame.draw.rect(surf, GROUND, pygame.Rect(0, ground_y, w, h - ground_y))
        # field lines: player's line on the LEFT (player pulls left)
        for x, col in ((cx, FIELD_LINE), (cx - half, PLAYER), (cx + half, CPU)):
            pygame.draw.line(surf, col, (x, ground_y), (x, h), 5)
            pygame.draw.polygon(surf, col, [(x, ground_y - 40), (x + 24, ground_y - 32), (x, ground_y - 24)])
            pygame.draw.line(surf, FIELD_LINE, (x, ground_y), (x, ground_y - 42), 3)

        shift = -f.position * half
        scale = h / 720 * 1.15
        p_lean = 0.0 if f.focus is None else min(1.0, max(0.0, f.focus))
        c_lean = min(1.0, max(0.0, f.opponent))
        p_hand = draw_side_puller(surf, cx - w * 0.25 + shift, ground_y, +1, p_lean, rope_y, PLAYER, False, scale, f.t)
        c_hand = draw_side_puller(surf, cx + w * 0.25 + shift, ground_y, -1, c_lean, rope_y, CPU, True, scale, f.t)
        # rope with slight sag, tighter when both pull hard
        sag = 10 * (1.0 - 0.5 * (p_lean + c_lean))
        pts = []
        for i in range(25):
            u = i / 24
            x = p_hand + (c_hand - p_hand) * u
            pts.append((x, rope_y + sag * math.sin(math.pi * u)))
        pygame.draw.lines(surf, ROPE_DARK, False, [(x, y + 2) for x, y in pts], 7)
        pygame.draw.lines(surf, ROPE, False, pts, 5)
        rib_x = cx + shift
        pygame.draw.polygon(surf, RIBBON, [(rib_x - 8, rope_y), (rib_x + 8, rope_y),
                                           (rib_x + 4, rope_y + 34), (rib_x - 4, rope_y + 34)])
        if f.surging:
            text(surf, FONTS_CACHE.get(h).small, "CPU surge!", (c_hand, rope_y - 140 * scale), CPU_GLOW)


# ---------------------------------------------------------------- POV view


class POVRenderer:
    """First-person: you hold the rope, the robot pulls from the far end of the field."""

    CAM_H = 1.3  # metres (slightly crouched, as in a real tug-of-war stance)
    HAND_H = 1.0

    def __init__(self, size: tuple[int, int]) -> None:
        self.w, self.h = size
        self.hy = self.h * 0.50  # horizon
        self.f = self.h * 1.05  # focal length in px
        self.sky = _vgradient((self.w, int(self.hy) + 1), SKY_TOP, SKY_BOTTOM)
        self.ground = _vgradient((self.w, self.h - int(self.hy)), GROUND_FAR, GROUND)

    def proj(self, x: float, y: float, z: float) -> tuple[float, float]:
        return (self.w / 2 + self.f * x / z, self.hy + self.f * (self.CAM_H - y) / z)

    def _ground_line(self, surf: pygame.Surface, z: float, color: tuple[int, int, int], half_w: float = 2.2) -> None:
        a = self.proj(-half_w, 0, z)
        b = self.proj(half_w, 0, z)
        width = max(2, int(0.08 * self.f / z))
        pygame.draw.line(surf, color, a, b, width)

    def _cone(self, surf: pygame.Surface, x: float, z: float, color: tuple[int, int, int]) -> None:
        base = self.proj(x, 0, z)
        top = self.proj(x, 0.5, z)
        r = 0.18 * self.f / z
        pygame.draw.polygon(surf, color, [(base[0] - r, base[1]), (base[0] + r, base[1]), top])

    def draw(self, surf: pygame.Surface, f: Frame) -> None:
        surf.blit(self.sky, (0, 0))
        surf.blit(self.ground, (0, int(self.hy)))
        # lane edges converge to the vanishing point
        for x in (-2.2, 2.2):
            pygame.draw.line(surf, FIELD_LINE, self.proj(x, 0, 1.2), self.proj(x, 0, 60), 2)

        z_center, span = 6.0, 2.6
        z_player_line, z_cpu_line = z_center - span, z_center + span
        for z, col in ((z_cpu_line, CPU), (z_center, FIELD_LINE), (z_player_line, PLAYER)):
            self._ground_line(surf, z, col)
            self._cone(surf, -2.4, z, col)
            self._cone(surf, 2.4, z, col)

        # ribbon & robot move along z: winning pulls them toward you
        z_rib = z_center - span * f.position
        z_cpu = z_rib + 4.5
        self._draw_robot(surf, z_cpu, f)

        pull = 0.0 if f.focus is None else (f.focus - f.opponent)
        shake = 2.0 * math.sin(f.t * 40) if (f.signal_ok and pull > 0.05) else 0.0
        z_far = z_cpu - 0.35
        near = self.rope_point(self.Z_NEAR, z_far)
        far = self.rope_point(z_far, z_far)
        pygame.draw.line(surf, ROPE_DARK, (near[0] + 3, near[1] + 4), (far[0] + 1, far[1] + 1), 14)
        pygame.draw.line(surf, ROPE, (near[0] + shake, near[1]), far, 10)
        rib = self.rope_point(z_rib, z_far)
        rw = max(4, 0.07 * self.f / z_rib)
        pygame.draw.polygon(surf, RIBBON, [(rib[0] - rw, rib[1]), (rib[0] + rw, rib[1]),
                                           (rib[0] + rw * 0.6, rib[1] + rw * 4), (rib[0] - rw * 0.6, rib[1] + rw * 4)])
        self._draw_hands(surf, z_far, shake)

    Z_NEAR = 0.55
    ROPE_X_NEAR = 0.22  # the rope runs from your right hip...
    ROPE_X_FAR = 0.08  # ...to the robot's hands

    def rope_point(self, z: float, z_far: float) -> tuple[float, float]:
        """Screen point of the rope at depth z (rope is straight in world space)."""
        u = (z - self.Z_NEAR) / max(1e-6, z_far - self.Z_NEAR)
        x = self.ROPE_X_NEAR + (self.ROPE_X_FAR - self.ROPE_X_NEAR) * u
        return self.proj(x, self.HAND_H, z)

    def _draw_hands(self, surf: pygame.Surface, z_far: float, shake: float) -> None:
        w, h = self.w, self.h
        fists = [self.rope_point(0.95, z_far), self.rope_point(0.68, z_far)]  # left (front) hand, right hand
        shoulders = [(w * 0.36, h * 1.08), (w * 0.86, h * 1.08)]
        fw = int(w * 0.075)
        for (fx, fy), (sx, sy) in zip(fists, shoulders):
            fx += shake
            pygame.draw.line(surf, (40, 100, 190), (sx, sy), (fx, fy + fw * 0.35), int(w * 0.07))
            pygame.draw.line(surf, PLAYER, (sx, sy), (fx, fy + fw * 0.35), int(w * 0.06))
        for (fx, fy) in fists:
            fx += shake
            r = pygame.Rect(0, 0, fw, int(fw * 0.85))
            r.center = (int(fx), int(fy))
            pygame.draw.rect(surf, (186, 140, 110), r.inflate(6, 6), border_radius=fw // 3)
            pygame.draw.rect(surf, SKIN, r, border_radius=fw // 3)
            for k in range(1, 4):
                x = r.left + r.width * k / 4
                pygame.draw.line(surf, (200, 155, 122), (x, r.top + 4), (x, r.top + r.height * 0.45), 2)
            # thumb wrapped over the rope
            pygame.draw.ellipse(surf, (226, 180, 146), pygame.Rect(r.left - fw * 0.12, r.centery, fw * 0.5, fw * 0.3))


    def _draw_robot(self, surf: pygame.Surface, z: float, f: Frame) -> None:
        s = self.f / z  # px per metre
        feet = self.proj(0, 0, z)
        lean = min(1.0, max(0.0, f.opponent))
        bob = math.sin(f.t * 6) * 0.02 * s * (1 + lean)
        col = CPU_GLOW if f.surging else CPU
        hip_y = feet[1] - 0.95 * s
        sh_y = hip_y - 0.6 * s * (1 - 0.15 * lean) + bob
        lw = max(3, int(0.16 * s))
        for dx in (-0.22, 0.22):
            pygame.draw.line(surf, col, (feet[0] + dx * 0.6 * s, hip_y), (feet[0] + dx * s, feet[1]), lw)
        body = pygame.Rect(0, 0, 0.5 * s, hip_y - sh_y)
        body.midbottom = (int(feet[0]), int(hip_y))
        pygame.draw.rect(surf, col, body, border_radius=max(1, int(0.06 * s)))
        head = pygame.Rect(0, 0, 0.36 * s, 0.32 * s)
        head.midbottom = (int(feet[0]), int(sh_y - 0.04 * s))
        pygame.draw.rect(surf, col, head, border_radius=max(1, int(0.06 * s)))
        blink = 0.15 if (f.t % 4.0) < 0.12 else 1.0
        for dx in (-0.08, 0.08):
            e = pygame.Rect(0, 0, 0.07 * s, 0.07 * s * blink)
            e.center = (int(head.centerx + dx * s), int(head.centery))
            pygame.draw.ellipse(surf, (255, 255, 255), e)
        pygame.draw.line(surf, col, head.midtop, (head.centerx, head.top - 0.15 * s), max(1, lw // 2))
        pygame.draw.circle(surf, CPU_GLOW, (head.centerx, int(head.top - 0.17 * s)), max(2, int(0.05 * s)))
        hand = self.proj(0, self.HAND_H, z - 0.35)
        for dx in (-0.25, 0.25):
            pygame.draw.line(surf, col, (body.centerx + dx * s, sh_y + 0.05 * s), hand, max(2, lw - 1))
        pygame.draw.circle(surf, col, (int(hand[0]), int(hand[1])), max(3, int(0.08 * s)))


# --------------------------------------------------------------------- HUD


class _FontsCache:
    def __init__(self) -> None:
        self._by_h: dict[int, Fonts] = {}

    def get(self, h: float) -> Fonts:
        key = int(h)
        if key not in self._by_h:
            self._by_h[key] = Fonts(key)
        return self._by_h[key]


FONTS_CACHE = _FontsCache()


def _vbar(surf: pygame.Surface, rect: pygame.Rect, frac: float, color: tuple[int, int, int]) -> None:
    pygame.draw.rect(surf, PANEL, rect, border_radius=8)
    frac = min(1.0, max(0.0, frac))
    fill = pygame.Rect(rect.left + 4, rect.bottom - 4 - (rect.height - 8) * frac, rect.width - 8, (rect.height - 8) * frac)
    pygame.draw.rect(surf, color, fill, border_radius=6)
    pygame.draw.rect(surf, TEXT_DIM, rect, 2, border_radius=8)


def draw_rsvp(surf: pygame.Surface, digit: int | None, fonts: Fonts) -> None:
    """Fixation panel at a fixed screen location. Same place in both views."""
    w, h = surf.get_size()
    box = pygame.Rect(0, 0, int(h * 0.17), int(h * 0.17))
    box.center = (w // 2, int(h * 0.30))
    panel = pygame.Surface(box.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, (10, 14, 24, 220), panel.get_rect(), border_radius=10)
    surf.blit(panel, box)
    pygame.draw.rect(surf, (90, 100, 130), box, 2, border_radius=10)
    if digit is None:
        pygame.draw.line(surf, TEXT_DIM, (box.centerx - 10, box.centery), (box.centerx + 10, box.centery), 3)
        pygame.draw.line(surf, TEXT_DIM, (box.centerx, box.centery - 10), (box.centerx, box.centery + 10), 3)
    else:
        text(surf, fonts.huge, str(digit), box.center, TEXT)


def draw_hud(surf: pygame.Surface, f: Frame, fonts: Fonts) -> None:
    w, h = surf.get_size()
    draw_rsvp(surf, f.digit, fonts)

    # top bar
    label = "GAME vs " + f.opponent_label if f.mode == "game" else "TRAINING"
    text(surf, fonts.mid, label, (20, 18), TEXT, "topleft")
    mins, secs = divmod(int(math.ceil(f.time_left)), 60)
    text(surf, fonts.mid, f"{mins}:{secs:02d}", (w - 20, 18), TEXT, "topright")
    text(surf, fonts.small, f"Source: {f.source_name}", (20, 18 + h * 0.055), TEXT_DIM, "topleft")

    # left: focus meter with goal line and opponent tick
    bar = pygame.Rect(0, 0, int(w * 0.035), int(h * 0.5))
    bar.midleft = (24, int(h * 0.55))
    fv = 0.0 if f.focus is None else f.focus
    col = TEXT_DIM if not f.signal_ok else (GOOD if fv >= f.goal_level else WARN)
    _vbar(surf, bar, fv, col)
    gy = bar.bottom - 4 - (bar.height - 8) * f.goal_level
    pygame.draw.line(surf, TEXT, (bar.left - 6, gy), (bar.right + 6, gy), 3)
    text(surf, fonts.small, "goal", (bar.right + 10, gy), TEXT, "midleft")
    if f.mode == "game":
        oy = bar.bottom - 4 - (bar.height - 8) * f.opponent
        pygame.draw.polygon(surf, CPU, [(bar.right + 2, oy), (bar.right + 14, oy - 7), (bar.right + 14, oy + 7)])
    text(surf, fonts.small, "FOCUS", (bar.centerx, bar.top - 14), TEXT_DIM)

    # right: sustained-focus streak toward the goal duration
    sbar = pygame.Rect(0, 0, int(w * 0.035), int(h * 0.5))
    sbar.midright = (w - 24, int(h * 0.55))
    frac = 1.0 if f.goal_reached else (f.streak_s / f.hold_s if f.hold_s > 0 else 0.0)
    _vbar(surf, sbar, frac, GOLD if f.goal_reached else PLAYER)
    text(surf, fonts.small, "HOLD", (sbar.centerx, sbar.top - 14), TEXT_DIM)
    text(surf, fonts.small, f"{f.streak_s:4.1f}/{f.hold_s:.0f}s", (sbar.left - 8, sbar.top + 14), TEXT, "midright")
    text(surf, fonts.small, f"best {f.best_streak_s:.1f}s", (sbar.left - 8, sbar.top + 40), TEXT_DIM, "midright")
    if f.goal_reached:
        text(surf, fonts.mid, "GOAL REACHED", (sbar.left - 8, sbar.bottom), GOLD, "bottomright")

    # signal status (kept away from the fixation panel)
    if not f.signal_ok:
        msg = "SIGNAL LOST - relax face & jaw, keep counting"
        text(surf, fonts.mid, msg, (w / 2, h * 0.11), BAD)
    if f.penalised:
        text(surf, fonts.small, "Frequent artifacts: opponent gets an edge", (w / 2, h * 0.155), WARN)
    if f.keyboard_hint:
        text(surf, fonts.small, "Simulator: hold SPACE to focus, A = fake artifact", (w / 2, h - 14), TEXT_DIM, "midbottom")
