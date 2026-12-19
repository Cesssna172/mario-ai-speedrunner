"""A common camera for actual independent attempts. Stored samples are display-only."""

import os

import cv2
import numpy as np
import pygame as pg

PALETTE = np.array([[0, 0, 0], [32, 50, 181], [0, 110, 108], [35, 159, 235]], np.uint8)
RGBA = np.column_stack([PALETTE[:, ::-1], np.array([0, 255, 255, 255], np.uint8)])
HEIGHT = 192


def scene_id(t):
    """Keep legacy entrance maps separate from the room after an automatic pipe."""
    level = t.level[0] * 10 + t.level[1]
    return level + (100 if t.playable_frame is not None else 0) + 200 * getattr(t, "room", 0)


def scene_order(scene):
    return scene % 100, scene // 100


def lanes(samples, views, ghosts, replay, focus):
    groups = {key: [] for key in views}
    for sample in samples:
        if sample[4] or ghosts or replay:
            groups.setdefault(sample[0], []).append(sample)
    if focus and groups:
        key = max(views or groups, key=scene_order)
        live = [s for s in groups[key] if s[4]]
        groups = {key: sorted(live or groups[key], key=lambda s: s[1])[-1:]}
    return [(key, groups[key]) for key in sorted(groups, key=scene_order, reverse=True)]


def cut(frame, x, y):
    # Centre the native 20x36 crop even at screen boundaries.
    crop = np.zeros((36, 20), np.uint8)
    l, r = max(0, x - 10), min(256, x + 10)
    u, d = max(0, y - 18), min(224, y + 18)
    region = frame[u:d, l:r]
    for k, color in enumerate(PALETTE[1:], 1):
        mask = cv2.inRange(region, color, color)
        crop[u - y + 18 : d - y + 18, l - x + 10 : r - x + 10][mask != 0] = k
    return crop


class Reel:
    def __init__(self):
        self.rows = []
        self.sprites = []
        self.lookup = {}
        self.timeline = {}

    def add(self, i, frame, t):
        if not t.pos:
            return
        x, y = t.pos
        sprite = cut(frame, x, y)
        self.add_sprite(t.frames, i, scene_id(t), t.camera + x, y, sprite)

    def add_sprite(self, tick, i, scene, x, y, sprite):
        key = sprite.tobytes()
        if key not in self.lookup:
            self.lookup[key] = len(self.sprites)
            self.sprites.append(sprite)
        self.rows.append((tick, i, scene, x, y, self.lookup[key]))

    def save(self, path):
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(
                file,
                rows=np.asarray(self.rows, dtype=np.int32).reshape(-1, 6),
                sprites=np.asarray(self.sprites, dtype=np.uint8),
            )
        os.replace(tmp, path)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            sprites = data["sprites"]
            offset = len(self.sprites)
            self.sprites.extend(sprites)
            for tick, i, level, x, y, s in data["rows"].tolist():
                self.timeline.setdefault(tick, []).append((i, level, x, y, s + offset))


class Atlas:
    def __init__(self, folder):
        self.folder = folder
        self.maps = {}

    def get(self, level):
        if level not in self.maps:
            filename = self.folder / f"world-{level}.png"
            self.maps[level] = (
                cv2.imread(str(filename))
                if filename.exists()
                else np.empty((HEIGHT, 0, 3), np.uint8)
            )
        return self.maps[level]

    def observe(self, frame, t):
        if not t.aligned or not t.pos or t.done:
            return
        level = scene_id(t)
        current = self.get(level)
        cam = t.camera
        if cam + 256 <= current.shape[1] or cam > current.shape[1] or cam > 16000:
            return
        piece = frame[32:].copy()
        if cam == 0:
            # Remove the player from the initial scenery, keeping only observed sprites on top.
            x, y = t.pos
            patch = cut(frame, x, y)
            mask = np.zeros(piece.shape[:2], np.uint8)
            yy, xx = np.where(patch)
            mask[np.clip(yy + y - 50, 0, 191), np.clip(xx + x - 10, 0, 255)] = 255
            piece = cv2.inpaint(piece, mask, 2, cv2.INPAINT_NS)
        # Only extend with newly visible columns. The camera never scrolls back.
        self.maps[level] = np.concatenate(
            (current, piece[:, current.shape[1] - cam :]), axis=1
        )

    def save(self):
        for level, picture in self.maps.items():
            if picture.size:
                temp = self.folder / f"world-{level}.tmp.png"
                if not cv2.imwrite(str(temp), picture):
                    raise OSError("Cannot save panorama")
                os.replace(temp, self.folder / f"world-{level}.png")


class Race:
    def __init__(self, title="Эволюция"):
        pg.display.init()
        pg.font.init()
        self.window = pg.display.set_mode((1160, 660), pg.RESIZABLE)
        pg.display.set_caption("Mario AI  /  " + title)
        self.canvas = pg.Surface((1280, 720))
        self.font = pg.font.SysFont("arial", 84, bold=True)
        self.small = pg.font.SysFont("segoeui", 24, bold=True)
        self.note = pg.font.SysFont("segoeui", 18)
        self.ghosts = True
        self.focus = False
        self.hide = False
        self.cache = {}
        self.full = False
        self.skip = False

    def events(self):
        for e in pg.event.get():
            if e.type == pg.QUIT or e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE:
                raise KeyboardInterrupt
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_g:
                    self.ghosts = not self.ghosts
                if e.key == pg.K_l:
                    self.focus = not self.focus
                if e.key == pg.K_h:
                    self.hide = not self.hide
                if e.key == pg.K_SPACE:
                    self.skip = True
                if e.key == pg.K_F11:
                    self.full = not self.full
                    self.window = pg.display.set_mode(
                        (0, 0) if self.full else (1160, 660),
                        pg.FULLSCREEN if self.full else pg.RESIZABLE,
                    )

    def center(self, label, y, font, color="white"):
        surface = font.render(label, True, color)
        self.canvas.blit(surface, surface.get_rect(center=(640, y)))

    def sprite(self, patch, alpha):
        key = (patch.tobytes(), alpha)
        if key not in self.cache:
            if len(self.cache) > 1400:
                self.cache.clear()
            pic = pg.image.frombuffer(RGBA[patch].tobytes(), (20, 36), "RGBA").copy()
            pic.set_alpha(alpha)
            self.cache[key] = pic
        return self.cache[key]

    def draw_lane(self, atlas, scene, items, view, rect, replay):
        live = [s for s in items if s[4]]
        x = max((s[1] for s in live or items), default=0)
        picture = atlas.get(scene)
        width = min(picture.shape[1], 256 if self.focus else 560)
        left = max(0, min(picture.shape[1] - width, x - int(width * 0.72)))
        piece = picture[:, left:left + width].copy()
        if view is not None:
            cam, frame = view
            if not width or not live:
                piece = frame[32:].copy()
                left, width = cam, 256
            else:
                a, b = max(cam + 8, left), min(cam + 256, left + width)
                if b > a:
                    piece[:, a-left:b-left] = frame[32:, a-cam:b-cam]
        if width:
            # The 1-2 ceiling is above the normal panorama crop. Keep its
            # extra strip stable for the whole underground scene.
            extra = 32 if scene in (112, 142) else 0
            if extra:
                piece = np.pad(piece, ((extra, 0), (0, 0), (0, 0)))
                if view is not None:
                    a, b = max(cam, left), min(cam + 256, left + width)
                    if b > a:
                        piece[:extra, a-left:b-left] = frame[:extra, a-cam:b-cam]
            bg = pg.image.frombuffer(piece.tobytes(), (width, HEIGHT + extra), "BGR").convert()
            for _, px, y, patch, active in items:
                if left - 10 <= px < left + width + 10:
                    bg.blit(self.sprite(patch, 255 if active or replay else 132),
                            (px - left - 10, y - 50 + extra))
            area = bg.get_rect().fit(rect)
            self.canvas.blit(pg.transform.scale(bg, area.size), area)
        level = scene % 100
        label = f"{level // 10}-{level % 10}"
        if scene < 100 and level != 11:
            label += "  ·  Вход"
        if not replay and view is None:
            label += "  ·  Повтор"
        color = "#7de6c8" if view is not None or replay else "#acbcd6"
        tag = self.note.render(label, True, color)
        box = tag.get_rect(topleft=(rect.left + 18, rect.top + 6))
        pg.draw.rect(self.canvas, "#111a28", box.inflate(20, 10), border_radius=5)
        self.canvas.blit(tag, box)

    def draw(self, atlas, gen, samples, status, replay=False, views=None):
        self.events()
        canvas = self.canvas
        canvas.fill("black")
        views = views or {}
        groups = lanes(samples, views, self.ghosts, replay, self.focus)
        multiple = len(groups) > 1
        self.center(f"Поколение {gen}", 38 if multiple else 75,
                    self.small if multiple else self.font)
        height = 526 // max(1, len(groups))
        for row, (scene, items) in enumerate(groups):
            rect = (pg.Rect(0, 68 + row * height, 1280, height - 6) if multiple
                    else pg.Rect(0, 138, 1280, 448))
            self.draw_lane(atlas, scene, items, views.get(scene), rect, replay)
        self.center(status, 625, self.small)
        if not self.hide:
            self.center(
                "G   повторы      L   лидер      H   подсказки      F11   весь экран      Пробел   пропустить повтор      Esc   выход",
                680,
                self.note,
                "#9dabbf",
            )
        self.present()

    def present(self):
        rect = self.canvas.get_rect().fit(self.window.get_rect())
        self.window.fill("black")
        self.window.blit(pg.transform.scale(self.canvas, rect.size), rect)
        pg.display.flip()

    def playback(self, atlas, reel, gen, repeat, speed=1, export=None):
        self.skip = False
        clock = pg.time.Clock()
        ticks = sorted(reel.timeline)
        best_count = 0
        for tick in ticks:
            items = reel.timeline[tick]
            samples = [
                (lev, x, y, reel.sprites[idx], False) for i, lev, x, y, idx in items
            ]
            self.draw(
                atlas,
                gen,
                samples,
                f"Повтор поколения     /     {len(items)} на трассе     /     Кадр {tick}",
                True,
            )
            if export and tick >= 90 and len(items) >= best_count and tick <= 210:
                pg.image.save(self.canvas, str(export))
                best_count = len(items)
            if self.skip:
                break
            clock.tick(max(1, round(60 * speed / repeat)))

    def champion(self, path, gen, repeat, speed=1):
        import zipfile

        self.skip = False
        clock = pg.time.Clock()
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                self.events()
                f = cv2.imdecode(
                    np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR
                )
                pic = pg.image.frombuffer(
                    cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes(), (256, 224), "RGB"
                )
                self.canvas.fill("black")
                self.center(f"Лучший забег   /   Поколение {gen}", 49, self.small)
                self.canvas.blit(pg.transform.scale(pic, (704, 616)), (288, 85))
                self.present()
                if self.skip:
                    break
                clock.tick(max(1, round(60 * speed / repeat)))
