def receive(sock):
    prefix = b""
    while True:
        part = sock.recv(1)
        if not part:
            raise ConnectionError("emulator closed socket")
        if part == b" ":
            break
        prefix += part
        if len(prefix) > 10 or not prefix.isdigit():
            raise ValueError(f"unexpected length prefix {prefix!r}")
    remaining = int(prefix)
    if remaining <= 0 or remaining > 10_000_000:
        raise ValueError("invalid length")
    data = bytearray()
    while len(data) < remaining:
        part = sock.recv(min(65536, remaining - len(data)))
        if not part:
            raise ConnectionError("short frame")
        data.extend(part)
    return bytes(data)


def send(sock, command):
    payload = command.encode("utf-8")
    sock.sendall(str(len(payload)).encode("ascii") + b" " + payload)
