"""Measurements for the native 256x224 NesHawk viewport, default palette."""

import cv2
import numpy as np

# Bit signatures measured from the HUD countdown on the supplied cartridge.
DIGITS = {
    bytes.fromhex(s): 9 - i
    for i, s in enumerate(
        """
7cc6c67e060c7800 7cc6c67cc6c67c00 fec60c1830303000 3c60c0fcc6c67c00
fcc0fc0606c67c00 1c3c6cccfe0c0c00 7e0c183c06c67c00 7cc60e3c78e0fe00
1838181818187e00 384cc6c6c6643800""".split()
    )
}


def hud(f):
    bits = np.packbits(f[16:24, :, 1] > 250, axis=1)

    def read(x, n):
        result = 0
        for col in range(x // 8, x // 8 + n):
            digit = DIGITS.get(bits[:, col].tobytes())
            if digit is None:
                return None
            result = result * 10 + digit
        return result

    world, stage = read(152, 1), read(168, 1)
    level = (world, stage) if world and stage and world <= 8 and stage <= 4 else None
    return level, read(24, 6), read(208, 3), read(104, 2)


def red(f):
    return cv2.inRange(f, (29, 47, 178), (35, 53, 184))


def locate(f, last=(48, 192)):
    mask = red(f)
    # On a ceiling route the player can overlap the HUD. A moving
    # platform is also red, but lacks Mario's olive pixels.
    if not cv2.countNonZero(cv2.inRange(f[:32], (0, 107, 105), (3, 113, 111))):
        mask[:32] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        cv2.dilate(mask, np.ones((9, 5), np.uint8))
    )
    choices = []
    for x, y, w, h, area in stats[1:].tolist():
        if not (8 <= w <= 23 and 13 <= h <= 42):
            continue
        mid = x + w // 2
        patch = mask[y : y + h, x : x + w]
        ys, xs = np.where(patch)
        if len(xs) < 16:
            continue
        top = y + int(ys.min())
        bottom = y + int(ys.max())
        # A clipped moving platform can fit the bounding box after dilation.
        # Its red markings span only seven rows before dilation.
        if bottom - top < 7 and (x == 0 or x + w == f.shape[1]):
            continue
        rows = np.count_nonzero(mask[top : bottom + 1, x : x + w], axis=1)
        dead = (
            len(rows) == 14
            and list(rows[:2]) == [4, 6]
            and not rows[2:8].any()
            and list(rows[-2:]) == [6, 6]
        )
        # A red Koopa has red and orange pixels like small Mario, but white
        # shell trim instead of his olive hair and clothes. Check the sprite
        # itself before comparing positions, even when Mario is off-screen.
        if not dead:
            sprite = f[top:bottom + 1, x:x + w]
            olive = cv2.countNonZero(cv2.inRange(sprite, (0, 107, 105), (3, 113, 111)))
            if olive < 4 and cv2.countNonZero(cv2.inRange(
                sprite, (250, 250, 250), (255, 255, 255)
            )) >= 4:
                continue
            if top < 32 and (olive < 4 or bottom - top < 7):
                continue
        pos = (mid, (top + bottom) // 2)
        choices.append((abs(mid - last[0]) + abs(pos[1] - last[1]) * 0.35, pos, dead))
    if not choices:
        return None, False
    _, pos, dead = min(choices)
    return pos, dead


def scroll(old, new, limit):
    # The camera in SMB never pans left. Match scenery, excluding HUD and tiled floor.
    limit = min(80, limit)
    a = cv2.cvtColor(old[32:199], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(new[32:199], cv2.COLOR_BGR2GRAY)
    sample = b[:, 8 : 248 - limit]
    if sample.std() < 4:
        return 0, False
    scores = cv2.matchTemplate(a[:, 8:248], sample, cv2.TM_CCOEFF_NORMED)[0]
    dx = int(scores.argmax())
    return (dx, True) if scores[dx] > 0.76 else (0, False)


def warp_pipe(frame, world):
    """Read the printed destination over a pipe, allowing horizontal scroll."""
    digit = next(bits for bits, value in DIGITS.items() if value == world)
    glyph = np.unpackbits(np.frombuffer(digit, np.uint8)).reshape(8, 8)
    white = cv2.inRange(frame[64:176], (248, 248, 248), (255, 255, 255))
    if cv2.countNonZero(white) < 10:
        return None
    scores = cv2.matchTemplate(white, glyph * 255, cv2.TM_SQDIFF)
    for row, col in zip(*np.where(scores < 100)):
        # Digits are printed 24 pixels above the lip, slightly left of centre.
        x, y = int(col) + 8, int(row) + 88
        if 14 <= x < 242:
            lip = frame[y:y+6, x-14:x+14]
            green = (lip[:, :, 1] > 100) & (lip[:, :, 0] < 20)
            orange = (lip[:, :, 2] > 170) & (lip[:, :, 0] < 40)
            if green.mean() > 0.6 or (world == 8 and orange.mean() > 0.65):
                return x, y - 9
    return None


def ending(frame):
    # On the final rescue screen the second message contains the word MARIO
    # in the same typeface as the HUD. Require a second matching text block.
    mask = cv2.inRange(frame, (248, 248, 248), (255, 255, 255))
    sample = mask[8:16, 24:64]
    if cv2.countNonZero(sample) < 50:
        return False
    return (
        cv2.minMaxLoc(cv2.matchTemplate(mask[32:200], sample, cv2.TM_CCOEFF_NORMED))[1]
        > 0.99
    )
