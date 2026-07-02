from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def build_trtexec_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        "trtexec",
        f"--onnx={args.onnx}",
        f"--saveEngine={args.engine}",
        f"--memPoolSize=workspace:{args.workspace_gb * 1024}",
    ]
    if args.fp16:
        cmd.append("--fp16")
    if args.int8:
        cmd.append("--int8")
    if args.calibration_cache:
        cmd.append(f"--calib={args.calibration_cache}")
    if args.min_shapes:
        cmd.append(f"--minShapes={args.min_shapes}")
    if args.opt_shapes:
        cmd.append(f"--optShapes={args.opt_shapes}")
    if args.max_shapes:
        cmd.append(f"--maxShapes={args.max_shapes}")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TensorRT engines using trtexec")
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--calibration-cache", type=Path)
    parser.add_argument("--workspace-gb", type=int, default=8)
    parser.add_argument("--min-shapes", help="Example: images:1x3x640x640")
    parser.add_argument("--opt-shapes", help="Example: images:8x3x640x640")
    parser.add_argument("--max-shapes", help="Example: images:16x3x640x640")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.fp16 and args.int8:
        print("Building INT8 engine with FP16 fallback enabled.")
        args.fp16 = True

    cmd = build_trtexec_command(args)
    print(" ".join(str(part) for part in cmd))
    if not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
