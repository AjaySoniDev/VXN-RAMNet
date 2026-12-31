"""Simple CLI for VXN-RAMNet v1.0 (learn, assist, replay)."""

from __future__ import annotations

import argparse

from .adapters.visionx_tcp import stream_visionx_packets
from .engine import VXNRamNet


def main() -> None:
    parser = argparse.ArgumentParser(prog="vxn-ramnet", description="VXN-RAMNet v1.0 streaming engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_learn = sub.add_parser("learn", help="Learn a route from VisionX-Belt AP")
    p_learn.add_argument("--config", default="configs/default_v1.yaml")
    p_learn.add_argument("--host", default="192.168.4.1")
    p_learn.add_argument("--port", type=int, default=8766)
    p_learn.add_argument("--route", required=True)
    p_learn.add_argument("--direction", choices=["forward", "reverse"], default="forward")

    p_assist = sub.add_parser("assist", help="Run live Assist Mode from VisionX-Belt AP")
    p_assist.add_argument("--config", default="configs/default_v1.yaml")
    p_assist.add_argument("--host", default="192.168.4.1")
    p_assist.add_argument("--port", type=int, default=8766)
    p_assist.add_argument("--route", required=True)
    p_assist.add_argument("--direction", choices=["forward", "reverse"], default="forward")

    args = parser.parse_args()
    engine = VXNRamNet.from_config(args.config)

    if args.cmd == "learn":
        engine.start_learning(args.route, args.direction)
        print(f"Learning '{args.route}' ({args.direction}) from {args.host}:{args.port} — Ctrl+C to finish")
        try:
            for pkt in stream_visionx_packets(args.host, args.port):
                info = engine.learn(pkt)
                if info["added"]:
                    print(f"  + landmark #{info['total_nodes']} ({info['reason']})")
        except KeyboardInterrupt:
            pass
        out = engine.finish_learning()
        print(f"Saved route to: {out}")

    elif args.cmd == "assist":
        engine.start_assist(args.route, args.direction)
        print(f"Assisting '{args.route}' ({args.direction}) from {args.host}:{args.port} — Ctrl+C to stop")
        try:
            for pkt in stream_visionx_packets(args.host, args.port):
                act = engine.assist(pkt)
                if act.should_speak:
                    print(f"[{act.priority.value}] {act.action.value} ({act.progress_percent}%) -> \"{act.spoken}\" ({act.reason})")
        except KeyboardInterrupt:
            pass
        finally:
            engine.stop()


if __name__ == "__main__":
    main()
