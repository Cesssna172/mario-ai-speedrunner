from socket import socketpair

import pytest

from emulator.ipc_server import receive, send


def test_reads_adjacent_messages_and_binary_payload():
    a, b = socketpair()
    with a, b:
        a.sendall(b"3 a\x00b2 42")
        assert receive(b) == b"a\x00b"
        assert receive(b) == b"42"
        send(b, "6 Right A")
        assert receive(a) == b"6 Right A"


def test_short_frame():
    a, b = socketpair()
    with a, b:
        a.sendall(b"700 header")
        a.close()
        with pytest.raises(ConnectionError):
            receive(b)
