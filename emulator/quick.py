"""Headless BizHawk QuickNES for search. Only video, gamepad and opaque snapshots."""

import ctypes as c
import zipfile
from pathlib import Path

import numpy as np

from emulator.pool import ACTIONS, DEFAULT_BIZ, DEFAULT_ROM, verify

BUTTONS = ["A", "B", "Select", "Start", "Up", "Down", "Left", "Right"]
MASKS = [sum(1 << BUTTONS.index(b) for b in a.split() if b != "none") for a in ACTIONS]


class Quick:
    def __init__(self, rom=DEFAULT_ROM, exe=DEFAULT_BIZ):
        rom, exe = Path(rom), Path(exe)
        info = verify(rom, exe)
        if zipfile.is_zipfile(rom):
            with zipfile.ZipFile(rom) as archive:
                data = archive.read(info["file"])
        else:
            data = rom.read_bytes()
        lib = self.lib = c.CDLL(str(exe.parent / "dll/libquicknes.dll"))
        ptr, i = c.c_void_p, c.c_int
        for name, result, args in (
            ("new", ptr, []),
            ("delete", None, [ptr]),
            ("loadines", c.c_char_p, [ptr, c.c_char_p, i]),
            (
                "emulate_frame",
                c.c_char_p,
                [ptr, c.c_uint, c.c_uint, c.c_byte, c.c_byte, c.c_uint],
            ),
            ("blit", None, [ptr, ptr, ptr, i, i, i, i]),
            ("state_size", c.c_char_p, [ptr, c.POINTER(i)]),
            ("state_save", c.c_char_p, [ptr, ptr, i]),
            ("state_load", c.c_char_p, [ptr, ptr, i]),
            ("set_sprite_limit", None, [ptr, i]),
        ):
            fn = getattr(lib, "qn_" + name)
            fn.restype, fn.argtypes = result, args
        rgb = np.fromfile(exe.parent / "NES/Palettes/QuickNes.pal", np.uint8).reshape(
            512, 3
        )
        self.colors = rgb.astype(np.uint32) @ np.array([65536, 256, 1], np.uint32)
        self.buffer = np.empty((240, 256, 4), np.uint8)
        self.core = lib.qn_new()
        if not self.core:
            raise RuntimeError("Cannot create QuickNES")
        try:
            self.check(lib.qn_loadines(self.core, data, len(data)))
            lib.qn_set_sprite_limit(self.core, 8)
            self.frame = 0
            self.advance(0, 150)
            self.advance(1 << BUTTONS.index("Start"), 2)
            self.advance(0, 198)
            self.initial = self.save()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(err):
        if err:
            raise RuntimeError(err.decode(errors="replace"))

    def advance(self, mask, n):
        for _ in range(n):
            self.check(self.lib.qn_emulate_frame(self.core, mask, 0, 0, 0, 1))
        self.frame += n

    def screen(self):
        self.lib.qn_blit(
            self.core, self.buffer.ctypes.data, self.colors.ctypes.data, 0, 0, 0, 0
        )
        return self.buffer[8:232, :, :3].copy()

    def save(self):
        size = c.c_int()
        self.check(self.lib.qn_state_size(self.core, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        self.check(self.lib.qn_state_save(self.core, buf, size.value))
        return self.frame.to_bytes(8, "little") + buf.raw

    def load(self, raw):
        self.check(self.lib.qn_state_load(self.core, raw[8:], len(raw) - 8))
        self.frame = int.from_bytes(raw[:8], "little")

    def reset(self):
        self.load(self.initial)
        self.advance(0, 1)
        return self.screen()

    def close(self):
        if self.core:
            self.lib.qn_delete(self.core)
            self.core = None
