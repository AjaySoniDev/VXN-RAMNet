"""Direct VisionX V1 TCP adapter (visionx-2 protocol on 192.168.4.1:8766)."""

from __future__ import annotations

import json
import socket
import struct
import time
from typing import Iterator

from ..contracts import SensorPacket

MAX_PAYLOAD_BYTES = 2_000_000


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("VisionX belt disconnected")
        buf.extend(chunk)
    return bytes(buf)


def stream_visionx_packets(
    host: str = "192.168.4.1",
    port: int = 8766,
    timeout_s: float = 5.0,
) -> Iterator[SensorPacket]:
    """Yield raw SensorPacket objects straight from VisionX-Belt AP."""
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        while True:
            json_len, jpeg_len = struct.unpack("!II", _recv_exact(sock, 8))
            if not (0 < json_len <= MAX_PAYLOAD_BYTES) or not (0 <= jpeg_len <= MAX_PAYLOAD_BYTES):
                raise ValueError(f"Invalid visionx-2 frame header: json={json_len}, jpeg={jpeg_len}")
            meta = json.loads(_recv_exact(sock, json_len).decode("utf-8"))
            jpeg = _recv_exact(sock, jpeg_len) if jpeg_len > 0 else b""
            if meta.get("protocol") != "visionx-2":
                raise ValueError(f"Unexpected protocol: {meta.get('protocol')}")
            if jpeg and not (jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
                raise ValueError("Corrupt JPEG frame markers")
            cam = meta.get("camera") or {}
            tof = meta.get("tof") or {}
            yield SensorPacket(
                session_id=str(meta["session"]),
                sequence=int(meta["sequence"]),
                pi_timestamp_ns=int(meta["pi_sent_ns"]),
                receiver_timestamp_ns=time.monotonic_ns(),
                imu_rows=meta.get("imu", []),
                jpeg_bytes=jpeg,
                frame_id=cam.get("frame_id"),
                frame_extracted_ns=cam.get("frame_extracted_ns"),
                width=int(cam.get("width", 640)),
                height=int(cam.get("height", 480)),
                imu_missing=int(meta.get("imu_missing", 0)),
                imu_read_errors=int(meta.get("imu_read_errors", 0)),
                camera_error=meta.get("camera_error"),
                calibrated=bool(meta.get("calibrated", False)),
                tof_distance_mm=tof.get("distance_mm"),
                tof_status=tof.get("status"),
            )
