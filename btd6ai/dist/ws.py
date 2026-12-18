"""A small text-frame WebSocket, enough for /api/v1/live. No extra package."""
import base64
import hashlib
import os
import socket
import struct

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def accept_value(key):
    digest = hashlib.sha1((key + GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _frame(payload, opcode=0x1, mask=True):
    data = payload if isinstance(payload, (bytes, bytearray)) else str(payload).encode("utf-8")
    header = bytes([0x80 | (opcode & 0x0F)])
    length = len(data)
    mask_bit = 0x80 if mask else 0
    if length < 126:
        header += bytes([mask_bit | length])
    elif length < 65536:
        header += bytes([mask_bit | 126]) + struct.pack("!H", length)
    else:
        header += bytes([mask_bit | 127]) + struct.pack("!Q", length)
    if mask:
        key = os.urandom(4)
        masked = bytes(b ^ key[i % 4] for i, b in enumerate(data))
        return header + key + masked
    return header + data


def _read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf += chunk
    return buf


def read_frame(sock):
    head = _read_exact(sock, 2)
    opcode = head[0] & 0x0F
    masked = bool(head[1] & 0x80)
    length = head[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _read_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _read_exact(sock, 8))[0]
    mask = _read_exact(sock, 4) if masked else b""
    data = _read_exact(sock, length) if length else b""
    if masked:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return opcode, data


class SocketWS:
    """Client or server side of one WebSocket. `mask_send` is True for clients."""

    def __init__(self, sock, mask_send):
        self.sock = sock
        self.mask_send = bool(mask_send)

    def send_text(self, text):
        self.sock.sendall(_frame(text, 0x1, self.mask_send))

    def send_pong(self, data=b""):
        self.sock.sendall(_frame(data, 0xA, self.mask_send))

    def recv_text(self, timeout=None):
        """Next text message. Replies to ping. Returns None on a close frame."""
        if timeout is not None:
            self.sock.settimeout(timeout)
        while True:
            opcode, data = read_frame(self.sock)
            if opcode == 0x1:
                return data.decode("utf-8")
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                self.send_pong(data)
            if opcode == 0xA:
                continue

    def close(self):
        try:
            self.sock.sendall(_frame(b"", 0x8, self.mask_send))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def client_connect(url, timeout=10.0):
    """Open ws://host:port/path. Returns a SocketWS that masks outgoing frames."""
    if not url.startswith("ws://"):
        raise ValueError("only ws:// is used on the private network")
    rest = url[len("ws://"):]
    hostport, _, path = rest.partition("/")
    path = "/" + path
    host, _, port_text = hostport.partition(":")
    port = int(port_text or 80)
    sock = socket.create_connection((host, port), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        "GET %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: %s\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    ) % (path, hostport, key)
    sock.sendall(req.encode("ascii"))
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise ConnectionError("websocket upgrade failed")
        data += chunk
    head = data.split(b"\r\n\r\n", 1)[0].decode("iso-8859-1", "replace")
    if "101" not in head.split("\r\n", 1)[0]:
        sock.close()
        raise ConnectionError("websocket upgrade refused")
    if accept_value(key) not in head:
        sock.close()
        raise ConnectionError("websocket accept key mismatch")
    return SocketWS(sock, mask_send=True)
