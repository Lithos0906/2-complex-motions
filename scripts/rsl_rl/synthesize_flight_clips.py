#!/usr/bin/env python3
"""Bake synthesized flight phases into the recorded AMP expert JSON clips.

Reads every clip in `--in_dir`, identifies frames whose phase falls in any of
the configured flight windows (default KF3=0.43±0.06, KF7=0.93±0.06), then:

  (a) zeros the trailing 4-dim foot_contact column,         (always)
  (b) optionally overrides lin_vel_w[z] with a parabolic    (--add_vz)
      vertical profile (peak velocity `--vz_peak` m/s at
      window edges, zero at center — i.e. the apex of a
      ballistic arc).

By default writes back in place; pass `--out_dir` to write copies elsewhere.
Always saves a backup at `<in_dir>.preflight_backup/` the first time it
modifies a file.

Frame layout (65 dim, indices 0-based):
    root_pos       [0:3]
    root_quat_xyzw [3:7]
    joint_pos      [7:19]
    toe_pos_local  [19:31]
    lin_vel_w      [31:34]
    ang_vel_w      [34:37]
    joint_vel      [37:49]
    toe_vel_local  [49:61]
    foot_contact   [61:65]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil


LIN_VEL_S = 31
FOOT_CONTACT_S, FOOT_CONTACT_E = 61, 65
FRAME_DIM = 65


def parse_windows(arg: str) -> list[tuple[float, float]]:
    """Parse '--windows c1,hw1 c2,hw2 ...' into [(center, half_w), ...]."""
    out = []
    for tok in arg.split():
        c, h = tok.split(",")
        out.append((float(c), float(h)))
    return out


def synthesize_clip(clip: dict, windows: list[tuple[float, float]],
                    period: float, add_vz: bool, vz_peak: float) -> tuple[dict, int]:
    """Return (modified_clip, num_synth_frames)."""
    frame_dt = float(clip["FrameDuration"])
    frames = clip["Frames"]
    n_synth = 0

    for i, frame in enumerate(frames):
        if len(frame) != FRAME_DIM:
            raise RuntimeError(
                f"Expected frame dim {FRAME_DIM}, got {len(frame)} at frame {i}. "
                "Re-record with the updated record_lateral_amp.py."
            )
        phase = (i * frame_dt / period) % 1.0

        # Pick the closest window center; respect wrap-around for KF7 near 1.0.
        best_center = None
        best_signed_dt = None
        for c, hw in windows:
            d = abs(phase - c)
            d = min(d, 1.0 - d)  # wrap distance
            if d < hw:
                signed = phase - c
                if signed > 0.5:
                    signed -= 1.0
                elif signed < -0.5:
                    signed += 1.0
                # `signed` ∈ [-hw, +hw], 0 at window center.
                if best_center is None or abs(signed) < abs(best_signed_dt):
                    best_center = c
                    best_signed_dt = signed

        if best_center is None:
            continue

        # (a) zero foot_contact
        for k in range(FOOT_CONTACT_S, FOOT_CONTACT_E):
            frame[k] = 0.0

        # (b) optional parabolic lin_vel_z
        if add_vz:
            # signed_dt ∈ [-hw, +hw] -> velocity ∈ [+vz_peak, -vz_peak]
            # so at window start: rising; at center: apex (vz=0); at end: falling.
            hw = next(h for c, h in windows if c == best_center)
            t_norm = best_signed_dt / hw  # in [-1, +1]
            frame[LIN_VEL_S + 2] = -vz_peak * t_norm  # z-component

        n_synth += 1

    return clip, n_synth


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in_dir", type=str,
                        default="logs/amp_data/amp_json",
                        help="Directory of recorded AMP JSON clips (65-dim).")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Write modified clips here (default: in-place + backup).")
    parser.add_argument("--windows", type=str, default="0.43,0.06 0.93,0.06",
                        help="Flight phase windows: 'center,half_w center,half_w ...'")
    parser.add_argument("--period", type=float, default=1.0,
                        help="Gait period (seconds).")
    parser.add_argument("--add_vz", action="store_true",
                        help="Also inject parabolic lin_vel_z over the window.")
    parser.add_argument("--vz_peak", type=float, default=1.0,
                        help="Peak |lin_vel_z| at window edges (m/s) when --add_vz.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Report what would be done without writing files.")
    args = parser.parse_args()

    windows = parse_windows(args.windows)
    files = sorted(glob.glob(os.path.join(args.in_dir, "*.txt")))
    if not files:
        raise SystemExit(f"No clips found in {args.in_dir}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    else:
        backup_dir = os.path.normpath(args.in_dir) + ".preflight_backup"
        if not args.dry_run and not os.path.isdir(backup_dir):
            print(f"[synth] backing up originals to {backup_dir}")
            shutil.copytree(args.in_dir, backup_dir)

    print(f"[synth] windows={windows}, period={args.period}s, "
          f"add_vz={args.add_vz}, vz_peak={args.vz_peak}, dry_run={args.dry_run}")

    total_in = total_synth = 0
    for path in files:
        with open(path, "r") as f:
            clip = json.load(f)
        n_frames = len(clip["Frames"])
        clip, n_synth = synthesize_clip(clip, windows, args.period,
                                         args.add_vz, args.vz_peak)
        total_in += n_frames
        total_synth += n_synth

        if args.out_dir:
            out_path = os.path.join(args.out_dir, os.path.basename(path))
        else:
            out_path = path
        if not args.dry_run:
            with open(out_path, "w") as f:
                json.dump(clip, f)
        pct = 100.0 * n_synth / max(1, n_frames)
        print(f"  {os.path.basename(path)}: {n_synth}/{n_frames} frames synthesized ({pct:.1f}%)")

    print(
        f"[synth] done. {total_synth}/{total_in} frames "
        f"({100.0 * total_synth / max(1, total_in):.1f}%) have contact=0"
        + (f" + lin_vel_z parabola (peak {args.vz_peak} m/s)" if args.add_vz else "")
    )


if __name__ == "__main__":
    main()
