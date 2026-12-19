import numpy as np

from vision.screen import ending, hud, locate, scroll, warp_pipe


class Tracker:
    def __init__(self, frame, config):
        self.w = config["reward"]
        self.old = frame
        self.level, self.score, _, self.coins = hud(frame)
        self.pos, dead = locate(frame)
        if self.level != (1, 1) or not self.pos or dead or abs(self.pos[0] - 48) > 4:
            raise RuntimeError(
                "Not at the entrance of 1-1. Check ROM, palette and crop."
            )
        self.origin = self.pos[0]
        self.camera = self.distance = self.frontier = self.base = 0
        self.frontier_frame = 0
        self.splits = []
        self.frames = self.stale = self.missing = self.clears = 0
        self.reward = 0.0
        self.done = ""
        self.aligned = True
        self.air = False
        self.offscreen = False
        self.last = self.pos
        self.start_jump = 0
        self.events = []
        self.clear_frame = None
        self.end_hits = 0
        self.dialogue_frame = None
        self.timer = None
        self.transition_until = 0
        self.entering = False
        self.playable_frame = None
        self.route = ["1-1"]
        self.route_frames = [0]
        self.resumed_frame = 0
        self.room = 0
        self.underground = False
        self.climb_until = 0
        self.pipe_target = None
        self.pipe_error = None
        self.pipe_frame = None

    def observe(self, f, n, limit, stall, speed=False):
        w = self.w
        self.frames += n
        self.stale += n
        level, score, timer, coins = hud(f)
        pos, dead = locate(f, self.last)
        dx, matched = scroll(self.old, f, 4 * n + 2)
        # After dropping below the viewport, a distant object cannot be a
        # recovery. Allow nearby bounces and genuine room transitions.
        if (self.offscreen and not self.entering and level == self.level and pos
                and not dead and self.missing + n <= 24
                and (abs(pos[0] + dx - self.last[0]) > 5 * (self.missing + n) + 8
                     or self.last[1] - pos[1] > 7 * (self.missing + n) + 8)):
            pos = None
        self.old = f
        self.aligned = matched
        self.pos = pos
        r = -w["time"] * n * (4 if speed else 1)
        # After the flagpole the game turns the remaining timer into points.
        # Keep the agent alive while control is temporarily disabled.
        if (
            timer is not None
            and self.timer is not None
            and timer < self.timer
            and score is not None
            and self.score is not None
            and score - self.score == 50 * (self.timer - timer)
        ):
            self.transition_until = self.frames + 480
        self.timer = timer
        if level and level > self.level:
            self.clears += 1
            self.clear_frame = self.frames
            self.level = level
            self.end_hits = 0
            self.dialogue_frame = None
            self.room = 0
            self.underground = False
            self.climb_until = 0
            self.pipe_target = self.pipe_error = self.pipe_frame = None
            # Only record observed destinations. A warp can skip whole worlds.
            self.route.append("%d-%d" % level)
            self.route_frames.append(None)
            # Some stages start with a life card, an automatic walk into a pipe
            # and a fade. The player cannot control any of that movement.
            self.entering = True
            self.playable_frame = None
            self.transition_until = self.frames + 900
            self.air = self.offscreen = False
            self.base = self.frontier
            self.camera = self.stale = self.missing = 0
            self.origin = 48
            self.events.append("level")
            r += w["clear"]
            dx = 0
        if self.entering:
            if level == self.level and timer is not None and pos and not dead:
                # The underground room has its own origin and camera. Do not
                # make the agent repeat the distance walked in the entry scene.
                self.entering = False
                self.playable_frame = self.frames
                self.route_frames[-1] = self.frames
                self.transition_until = self.frames
                self.base = self.frontier
                self.origin = pos[0]
                self.camera = self.missing = self.stale = dx = 0
                self.air = self.offscreen = False
                self.events.append("playable")
            elif self.frames > self.transition_until:
                self.entering = False
                self.done = "transition_timeout"
        if self.level[1] == 4 and not self.entering and level == self.level:
            self.end_hits = self.end_hits + 1 if ending(f) else 0
            if self.end_hits >= 3 and self.dialogue_frame is None:
                self.dialogue_frame = self.frames - 2 * n
                self.events.append("castle_dialogue")
                self.transition_until = self.frames + 900
            if self.end_hits >= 3 and self.level == (8, 4):
                self.done = "win"
                self.clears += 1
                self.clear_frame = self.frames
                r += w["win"]
        # A pipe may return to daylight without changing the level HUD.
        # Recognize the palette change across the fade, even if the first
        # surface frames have no avatar. Count only one such exit per stage.
        if (not self.entering and not self.room and level == self.level
                and timer is not None and pos and not dead):
            sky = f[32:96:4, ::4]
            if self.underground and (sky[:, :, 0] > 245).mean() > 0.55 and (
                    (sky[:, :, 1] > 130) & (sky[:, :, 1] < 160)
                    & (sky[:, :, 2] > 130) & (sky[:, :, 2] < 160)
            ).mean() > 0.55:
                self.room = 1
                self.surface_frame = self.frames
                self.frontier_frame = self.frames
                self.origin = pos[0] - (self.frontier - self.base)
                self.camera = self.stale = dx = 0
                self.air = self.offscreen = False
                self.events.append("surface")
            elif (sky.max(axis=2) < 12).mean() > 0.55:
                self.underground = True
        if not self.entering and (self.level == (4, 2) or
                                  (self.level == (1, 2) and not self.room)):
            target = warp_pipe(f, 4 if self.level == (1, 2) else 8)
            if target:
                self.pipe_target = target
            if self.pipe_target and pos and not dead:
                # Warp pipes can require moving left. Count only new best
                # approaches, so oscillating beside the pipe cannot buy time.
                x, y = self.pipe_target
                error = abs(pos[0] - x) + abs(pos[1] - y) * 0.5
                if self.pipe_error is None or error < self.pipe_error:
                    self.pipe_error = error
                    self.pipe_frame = self.frames
                    if error <= 140:
                        self.climb_until = self.frames + 360
        self.camera += dx
        life_card = (
            timer is None
            and np.mean(f[32:]) < 12
            and (f[96:115, 140:156, 1] > 250).sum() > 8
        )
        if life_card and level == self.level:
            if self.frames > self.transition_until:
                self.done = "death"
            self.pos = None
        elif dead:
            self.done = "death"
        elif pos:
            self.missing = 0
            self.last = pos
            # At a six-frame decision interval a fall can skip the last few
            # visible rows of the screen before the next observation.
            self.offscreen = pos[1] >= 197
            distance = self.base + self.camera + pos[0] - self.origin
            self.distance = max(0, distance)
            gain = max(0, distance - self.frontier)
            if gain:
                r += gain * w["progress"]
                r += (distance // 256 - self.frontier // 256) * w["area"]
                if distance // 256 > self.frontier // 256:
                    self.splits.append((distance // 256 * 256, self.frames))
                self.frontier_frame = self.frames
                self.frontier = distance
                self.stale = 0
            if pos[1] < 174 and not self.air:
                self.start_jump = self.frontier
                self.air = True
            if pos[1] >= 181 and self.air:
                if self.frontier - self.start_jump >= 48 and gain:
                    r += w["jump"]
                self.air = False
        else:
            self.missing += n
            if self.offscreen and self.missing >= 16 and not self.entering:
                self.done = "pit"
        if score is not None:
            # Small score awards without a new coin are a proxy for stomps.
            if (
                self.score is not None
                and score - self.score in (100, 200, 400, 800)
                and coins == self.coins
                and pos
                and self.air
            ):
                r += w["enemy"]
                self.events.append("score")
            self.score = score
        if coins is not None:
            self.coins = coins
        if self.frames <= self.transition_until:
            self.stale = 0
        if self.stale >= 60:
            r -= w["idle"] * n
        if self.done in ("death", "pit"):
            r -= w[self.done]
        if not self.done:
            # A lift or vine may take the player straight up for longer than
            # a normal stall. Do not change stale, a learned policy input.
            if (self.level in ((1, 2), (4, 2)) and pos and pos[1] < 60
                    and self.stale < stall and not self.entering):
                self.climb_until = self.frames + 180
            if self.stale >= stall and self.frames >= self.climb_until:
                self.done = "stuck"
                r -= w["stuck"]
            elif self.frames >= limit:
                self.done = "limit"
        self.reward += r
        return r

    def result(self):
        return dict(
            frames=self.frames,
            distance=self.frontier,
            frontier_frame=self.frontier_frame,
            splits=self.splits,
            level="%d-%d" % self.level,
            level_distance=max(0, self.frontier - self.base) if not self.entering else 0,
            route=self.route.copy(),
            route_frames=self.route_frames.copy(),
            resumed_frame=self.resumed_frame,
            vision_version=3,
            room=self.room,
            pipe_error=self.pipe_error,
            pipe_frame=self.pipe_frame,
            dialogue_frame=self.dialogue_frame,
            clears=self.clears,
            score=self.score,
            reason=self.done,
            reward=round(self.reward, 5),
            clear_frame=self.clear_frame,
            playable_frame=self.playable_frame,
        )
