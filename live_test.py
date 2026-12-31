#!/usr/bin/env python3
"""Interactive live test runner for VXN-RAMNet v1.0 over VisionX-Belt AP (192.168.4.1:8766)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from vxn_ramnet import DirectionMode, VXNRamNet
from vxn_ramnet.adapters.replay_folder import iter_replay_packets
from vxn_ramnet.adapters.visionx_tcp import stream_visionx_packets
from vxn_ramnet.calibration import ImuCalibration
from vxn_ramnet.encoder import LiteRTEncoder
from vxn_ramnet.imu_kinematics import ImuKinematics
from vxn_ramnet.quality_gate import QualityGate


def cmd_check(host: str, port: int, seconds: float) -> None:
    cal = ImuCalibration.from_json("configs/visionx_calibration.json")
    enc = LiteRTEncoder("models/efficientnet_b0_embed_fp16.tflite", "models/model_manifest.json")
    imu = ImuKinematics()
    qg = QualityGate()

    t0 = time.monotonic()
    frames_ok = 0
    lats: list[float] = []
    seen_turns: set[str] = set()
    print(f"=== LIVE CHECK ({seconds:.0f} s) on {host}:{port} ===", flush=True)
    for pkt in stream_visionx_packets(host, port):
        pkt = cal.apply_packet(pkt)
        m = imu.update(pkt.imu_rows)
        q, img = qg.check_and_prepare(pkt, m, time.monotonic_ns())
        lat_str = "-"
        if q.is_usable and img is not None:
            _, ms = enc.encode(img)
            lats.append(ms)
            frames_ok += 1
            lat_str = f"{ms:.1f}ms"
        if m.turn_event.value != "NONE":
            seen_turns.add(m.turn_event.value)
        acc_mag = 0.0
        if pkt.imu_rows:
            ax, ay, az = pkt.imu_rows[-1][2:5]
            acc_mag = math.sqrt(ax * ax + ay * ay + az * az)
        reason = q.drop_reason or "ok"
        print(
            f"seq={pkt.sequence:02d} fid={str(pkt.frame_id):>5} |a|={acc_mag:5.2f} "
            f"roll_fix={q.roll_corrected_deg:+5.1f}deg mot={m.motion_state.value:<7} "
            f"turn={m.turn_event.value:<10} yaw={m.delta_yaw_deg:+6.1f} "
            f"ok={q.is_usable}({reason}) enc={lat_str}",
            flush=True,
        )
        if time.monotonic() - t0 >= seconds:
            break

    avg_ms = sum(lats) / len(lats) if lats else 0.0
    max_ms = max(lats) if lats else 0.0
    print(f"\nSUMMARY: usable_frames={frames_ok} | avg_litert={avg_ms:.1f} ms | max_litert={max_ms:.1f} ms | turns_seen={sorted(seen_turns)}")
    print("RESULT:", "PASS" if (frames_ok >= max(5, int(seconds * 1.2)) and avg_ms < 250) else "RECHECK")


def cmd_learn(host: str, port: int, route: str, seconds: float, direction: str) -> None:
    engine = VXNRamNet.from_config("configs/default_v1.yaml")
    engine.start_learning(route, DirectionMode(direction))
    t0 = time.monotonic()
    print(f"=== LIVE LEARN '{route}' ({direction}) for {seconds:.0f} s ===", flush=True)
    try:
        for pkt in stream_visionx_packets(host, port):
            info = engine.learn(pkt)
            flag = "SAVED" if info["added"] else "skip "
            print(f"[{time.monotonic()-t0:4.1f}s] {flag} nodes={info['total_nodes']:02d} mot={info['motion_state']:<7} turn={info['turn_event']:<10} reason={info['reason']}", flush=True)
            if time.monotonic() - t0 >= seconds:
                break
    except KeyboardInterrupt:
        pass
    out = engine.finish_learning()
    print(f"SAVED ROUTE TO: {out}")


def cmd_assist(host: str, port: int, route: str, seconds: float, direction: str) -> None:
    engine = VXNRamNet.from_config("configs/default_v1.yaml")
    engine.start_assist(route, DirectionMode(direction))
    t0 = time.monotonic()
    lats: list[float] = []
    print(f"=== LIVE ASSIST '{route}' ({direction}) for {seconds:.0f} s ===", flush=True)
    try:
        for pkt in stream_visionx_packets(host, port):
            act = engine.assist(pkt)
            if act.latency_ms is not None:
                lats.append(act.latency_ms)
            speak = "SPEAK" if act.should_speak else "quiet"
            print(
                f"[{time.monotonic()-t0:4.1f}s] {speak} [{act.priority.value}] {act.action.value:<20} "
                f"prog={act.progress_percent:3d}% sim={act.similarity if act.similarity is not None else -1:5.3f} "
                f"mrg={act.margin if act.margin is not None else -1:6.3f} lat={act.latency_ms or 0:5.1f}ms -> \"{act.spoken}\"",
                flush=True,
            )
            if time.monotonic() - t0 >= seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    if lats:
        print(f"SUMMARY: steps={len(lats)} | avg_latency={sum(lats)/len(lats):.1f} ms | max_latency={max(lats):.1f} ms")


def cmd_replay(session_dir: str, route: str, direction: str) -> None:
    engine = VXNRamNet.from_config("configs/default_v1.yaml")
    engine.start_assist(route, DirectionMode(direction))
    print(f"=== OFFLINE REPLAY {session_dir} vs route '{route}' ===", flush=True)
    count = 0
    for pkt, emb in iter_replay_packets(session_dir):
        if emb is None:
            continue
        act = engine.assist(pkt, precomputed_embedding=emb)
        print(f"fid={str(pkt.frame_id):>5} -> {act.action.value:<20} ({act.progress_percent:3d}%) sim={act.similarity} [{act.reason}]")
        count += 1
    engine.stop()
    print(f"REPLAY DONE: {count} steps replayed without camera/belt/encoder!")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "learn", "assist", "replay"])
    p.add_argument("--host", default="192.168.4.1")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--route", default="live_test_01")
    p.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    p.add_argument("--session", default="")
    a = p.parse_args()
    if a.mode == "check":
        cmd_check(a.host, a.port, a.seconds)
    elif a.mode == "learn":
        cmd_learn(a.host, a.port, a.route, a.seconds, a.direction)
    elif a.mode == "assist":
        cmd_assist(a.host, a.port, a.route, a.seconds, a.direction)
    elif a.mode == "replay":
        cmd_replay(a.session, a.route, a.direction)


if __name__ == "__main__":
    main()
