import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import cv2
import numpy as np
import pygame as pg

COLORS = [
    "#ff686e",
    "#39dcff",
    "#fcc65b",
    "#9fff74",
    "#bc8aff",
    "#f87ed0",
    "#ff9159",
    "#57ecc0",
    "#7f9bff",
    "#e8eaf5",
]
WHITE = "#f0f3fb"
MUTED = "#9eaec8"


def surface(f):
    return pg.image.frombuffer(
        cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes(), (256, 224), "RGB"
    )


class Display:
    def __init__(self, mode, n):
        pg.display.init()
        pg.font.init()
        self.window = pg.display.set_mode((1160, 696), pg.RESIZABLE)
        pg.display.set_caption("NES   /   PPO training")
        self.screen = pg.Surface((1160, 696))
        self.fonts = {k: pg.font.SysFont("consolas", k) for k in (14, 16, 19, 24)}
        self.mode = mode
        self.visible = set(range(n))
        self.n = n
        self.fallback = False

    def events(self):
        for e in pg.event.get():
            if e.type == pg.QUIT or e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE:
                raise KeyboardInterrupt
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_TAB:
                    self.mode = "grid" if self.mode == "overlay" else "overlay"
                if e.unicode and e.unicode in "1234567890":
                    self.visible.symmetric_difference_update(
                        {(int(e.unicode) - 1) % 10}
                    )

    def text(self, msg, x, y, color=WHITE, size=16):
        self.screen.blit(self.fonts[size].render(str(msg), True, color), (x, y))

    def paint(self, frames, tracks, gen, stats, phase, weights):
        self.events()
        s = self.screen
        s.fill("#0a101d")
        self.text("NES   /   " + self.mode.upper(), 20, 12, "#62e4cd", 24)
        self.text(f"GEN {gen:05}    {phase}    {weights}", 292, 17, WHITE, 16)
        self.text("1 CNN   /   1 Adam   /   shared policy", 794, 17, MUTED)
        ids = [i for i in range(self.n) if i in self.visible]
        self.fallback = False
        if self.mode == "grid":
            for i in ids:
                x, y = 16 + i % 5 * 226, 102 + i // 5 * 248
                self.text(
                    f"{i + 1:02}  {tracks[i].frontier} px    {tracks[i].done}",
                    x,
                    y - 24,
                    COLORS[i],
                )
                s.blit(pg.transform.scale(surface(frames[i]), (220, 193)), (x, y))
        else:
            if ids:
                self.overlay(ids, frames, tracks)
            self.text("ID     PX     REWARD     FRAME   STATE", 799, 66, MUTED)
            for i, t in enumerate(tracks):
                self.text(
                    f"{i + 1:02}  {t.frontier:5}   {t.reward:7.2f}   {t.frames:6}   {t.done or 'live'}",
                    799,
                    94 + 26 * i,
                    COLORS[i] if i in ids else "#526079",
                )
            pg.draw.line(s, "#33435a", (797, 366), (1132, 366))
            labels = [
                ("PPO updates", stats["updates"]),
                ("Episodes", stats["episodes"]),
                ("Best distance", str(stats["distance"]) + " px"),
                ("Top level", stats["level"]),
                ("Deaths / clears", f"{stats['deaths']} / {stats['clears']}"),
                ("Best game (frames)", stats["time"] or "--"),
                ("Last mean reward", stats["mean"]),
                ("Best score", stats["score"]),
                ("Last weight delta", stats["delta"]),
            ]
            for j, (k, v) in enumerate(labels):
                self.text(k, 799, 385 + j * 26, MUTED)
                self.text(v, 1020, 385 + j * 26, WHITE)
        self.text(
            "TAB  overlay/grid      1-0  toggle agent      ESC  safe stop",
            39,
            669,
            MUTED,
        )
        if self.fallback:
            self.text("Alignment uncertain: full-frame blend", 780, 669, "#ffc867")
        pg.transform.scale(s, self.window.get_size(), self.window)
        pg.display.flip()

    def overlay(self, ids, frames, tracks):
        # Anchor to the leftmost camera. All x positions are relative to its viewport.
        ref = min(ids, key=lambda i: tracks[i].camera)
        base = tracks[ref]
        offsets = {i: tracks[i].camera - base.camera for i in ids}
        self.fallback = any(
            not tracks[i].pos
            or not tracks[i].aligned
            or tracks[i].level != base.level
            or offsets[i] + tracks[i].pos[0] > 248
            for i in ids
        )
        bg = surface(frames[ref])
        if self.fallback:
            for j, i in enumerate(ids, 1):
                layer = surface(frames[i])
                layer.set_alpha(round(255 / j))
                bg.blit(layer, (0, 0))
        else:
            for i in ids:
                x, y = tracks[i].pos
                patch = frames[i][max(0, y - 16) : y + 17, max(0, x - 8) : x + 9]
                sprite = surface_patch(patch, COLORS[i])
                bg.blit(sprite, (max(0, x - 8) + offsets[i], max(0, y - 16)))
        s = self.screen
        s.blit(pg.transform.scale(bg, (704, 616)), (39, 44))
        used = []
        for i in ids:
            if not tracks[i].pos:
                continue
            x, y = tracks[i].pos
            xx = 39 + round(2.75 * (x + (0 if self.fallback else offsets[i])))
            yy = 44 + round(2.75 * y)
            dx = max(50, min(xx, 728))
            dy = max(58, yy - 43)
            while any(abs(dx - a) < 24 and abs(dy - b) < 22 for a, b in used):
                dy -= 23
                if dy < 56:
                    dx += 25
                    dy = max(60, yy - 43)
            used.append((dx, dy))
            pg.draw.line(s, COLORS[i], (dx, dy), (xx, yy - 13), 1)
            pg.draw.circle(s, COLORS[i], (dx, dy), 11)
            self.text(str(i + 1), dx - (8 if i == 9 else 4), dy - 8, "#101724", 14)

    def close(self):
        pg.display.quit()


def surface_patch(patch, color):
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    rgba = np.zeros((*rgb.shape[:2], 4), np.uint8)
    for tint, palette in [
        (1.0, (181, 50, 32)),
        (0.46, (108, 110, 0)),
        (0.93, (235, 159, 35)),
    ]:
        mask = (rgb == palette).all(axis=2)
        rgba[mask, :3] = (
            np.array(pg.Color(color)[:3]) * tint if tint != 0.93 else palette
        )
        rgba[mask, 3] = 210
    return pg.image.frombuffer(rgba.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGBA")
