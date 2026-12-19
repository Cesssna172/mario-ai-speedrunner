import hashlib
import json
import socket
import subprocess
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import numpy as np

from .ipc_server import receive, send

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = (
    "none",
    "Left",
    "Right",
    "A",
    "B",
    "Right B",
    "Right A",
    "Right A B",
    "Left A",
    "Left B",
    "A B",
    "Down",
    "Up",
    "Right Down",
    "Left A B",
)
DEFAULT_ROM = Path.home() / "Downloads" / "Super Mario Bros. (World).zip"
DEFAULT_BIZ = ROOT / "tools" / "BizHawk-2.11.1" / "EmuHawk.exe"
PAYLOAD = "facee9c577a5262dbe33ac4930bb0b58c8c037f7"


def verify(rom, exe, allow=False):
    for p in (rom, exe):
        if not p.is_file():
            raise FileNotFoundError(p)
    if zipfile.is_zipfile(rom):
        with zipfile.ZipFile(rom) as z:
            files = [f for f in z.infolist() if not f.is_dir()]
            if (
                len(files) != 1
                or files[0].file_size > 100000
                or not files[0].filename.lower().endswith(".nes")
            ):
                raise ValueError("Expected a single .nes in ZIP")
            name = files[0].filename
            data = z.read(files[0])
    else:
        name = rom.name
        data = rom.read_bytes()
    if (
        len(data) != 40976
        or data[:6] != b"NES\x1a\x02\x01"
        or data[6] & 0xFE
        or data[7] & 0xF3
    ):
        raise ValueError("Unexpected NES header, mapper or size")
    sha = hashlib.sha1(data[16:]).hexdigest()
    db = (exe.parent / "gamedb/NesCarts.xml").read_text(encoding="utf-8-sig")
    match = [s for s in db.split("<game ") if 'catalog="NES-SM-USA"' in s]
    ok = any(
        sha.upper() in line and 'system="NES-NTSC"' in line and 'dump="ok"' in line
        for s in match
        for line in s.splitlines()
    )
    info = dict(
        file=name,
        size=len(data),
        md5=hashlib.md5(data).hexdigest(),
        sha256=hashlib.sha256(data).hexdigest(),
        sha1=hashlib.sha1(data).hexdigest(),
        payload=sha,
        USA_NTSC_ok=ok,
    )
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data/verified.json").write_text(json.dumps(info, indent=2))
    if sha != PAYLOAD:
        raise ValueError("Not the original SMB USA payload")
    if not ok and not allow:
        raise ValueError(
            "Unknown cartridge in NesCarts.xml. Verify then use --confirm-unknown"
        )
    return info


class Worker:
    def __init__(self, stack, port, exe, rom):
        self.server = stack.enter_context(socket.socket())
        self.server.bind(("127.0.0.1", port))
        self.server.listen(1)
        self.server.settimeout(100)
        self.exe, self.rom, self.port = exe, rom, port
        self.sock = self.process = None

    def start(self):
        cfg = ROOT / "data" / f"worker-{self.port}.ini"
        source = self.exe.parent / "config.ini"
        prefs = (
            json.loads(source.read_text(encoding="utf-8-sig"))
            if source.exists()
            else {}
        )
        prefs.setdefault("PreferredCores", {})["NES"] = "NesHawk"
        prefs.setdefault("Rewind", {}).update(Enabled=False, BufferSize=8)
        prefs.update(
            DispMethod=1,
            SingleInstanceMode=False,
            SoundEnabled=False,
            RunInBackground=True,
            StartPaused=False,
            AcceptBackgroundInput=False,
            ClockThrottle=False,
            ScreenshotCaptureOsd=False,
            DisplayMessages=False,
        )
        cfg.write_text(json.dumps(prefs), encoding="utf8")
        options = {}
        if hasattr(subprocess, "STARTUPINFO"):
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            options["startupinfo"] = si
            options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self.process = subprocess.Popen(
            [
                str(self.exe),
                "--socket_ip=127.0.0.1",
                f"--socket_port={self.port}",
                f"--config={cfg}",
                f"--lua={ROOT / 'emulator/lua/agent_bridge.lua'}",
                str(self.rom),
            ],
            cwd=self.exe.parent,
            **options,
        )

    def connect(self, speed, allow, info):
        self.sock, _ = self.server.accept()
        self.sock.settimeout(65)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.meta = receive(self.sock).decode()
        print(self.process.pid, self.port, self.meta, flush=True)
        system, core, region, status, bad, digest, board, known = self.meta.split("|")
        if bad == "true" or "bad" in status.lower():
            raise ValueError("Bad dump")
        if system != "NES" or region.upper() != "NTSC" or core != "NesHawk":
            raise ValueError(self.meta)
        if digest.lower() != info["sha1"]:
            raise ValueError("Loaded ROM mismatch")
        # NES uses the separate headerless NesCarts database.
        if (
            status != "GoodDump" or (known != "true" and not info["USA_NTSC_ok"])
        ) and not allow:
            raise ValueError("Unknown in BizHawk. Verify and pass --confirm-unknown")
        send(self.sock, str(speed))
        self.frame = None

    def read(self, delta=None):
        frame = int(receive(self.sock))
        if delta is not None and frame != self.frame + delta:
            raise ConnectionError(f"frame mismatch: {self.frame} + {delta} -> {frame}")
        self.frame = frame
        self.png = receive(self.sock)
        image = cv2.imdecode(np.frombuffer(self.png, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (224, 256):
            raise ValueError("Expected 256x224 screenshot")
        return image

    def snapshot(self, path):
        send(self.sock, "save " + str(path.resolve()))
        self.read(0)

    def restore(self, path):
        send(self.sock, "load " + str(path.resolve()))
        return self.read()

    def close(self):
        if self.sock:
            try:
                send(self.sock, "quit")
            except OSError:
                pass
            self.sock.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(4)
            except subprocess.TimeoutExpired:
                self.process.kill()


def step(workers, actions):
    for i, (a, n) in actions.items():
        send(workers[i].sock, f"{n} {ACTIONS[a]}")
    return {i: workers[i].read(n) for i, (_, n) in actions.items()}


def reset(workers):
    for w in workers:
        send(w.sock, "reset")
    frames = [w.read() for w in workers]
    if len({w.frame for w in workers}) != 1 or any(
        not np.array_equal(f, frames[0]) for f in frames
    ):
        raise ConnectionError("Unequal starting states")
    return frames


@contextmanager
def pool(count=1, rom=DEFAULT_ROM, exe=DEFAULT_BIZ, port=43871, speed=0, allow=False):
    info = verify(rom, exe, allow)
    with ExitStack() as stack:
        workers = [Worker(stack, port + i, exe, rom) for i in range(count)]
        for w in workers:
            stack.callback(w.close)
            w.start()
        for w in workers:
            w.connect(speed, allow, info)
        info["runtime"] = [w.meta for w in workers]
        (ROOT / "data/verified.json").write_text(json.dumps(info, indent=2))
        for w in workers:
            w.read()
        yield workers
