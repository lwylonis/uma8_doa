import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from doa_2d_core import BLOCK, C, FS, RING_RADIUS_M, mic_positions_center_plus_ring, wrap_deg


ANALYSIS_ROOT = Path("doa_2d_analysis")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic UMA-8 DOA smoke-test session in raw-session format."
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Session folder name under doa_2d_analysis. Default: smoke_<timestamp>",
    )
    parser.add_argument(
        "--samples-per-angle",
        type=int,
        default=5,
        help="Synthetic captures to generate per angle. Default: 5.",
    )
    parser.add_argument(
        "--angles",
        type=float,
        nargs="*",
        default=[-150.0, -90.0, -30.0, 30.0, 90.0, 150.0],
        help="Ground-truth angles in degrees. Default: -150 -90 -30 30 90 150.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.01,
        help="Additive white-noise standard deviation per channel. Default: 0.01.",
    )
    parser.add_argument(
        "--source-band-hz",
        type=float,
        nargs=2,
        default=[500.0, 4500.0],
        metavar=("FMIN", "FMAX"),
        help="Synthetic source band limits in Hz. Default: 500 4500.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for repeatability. Default: 1234.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Only generate the raw session; do not run the analyzer afterward.",
    )
    return parser.parse_args()


def sanitize_name(name):
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "smoke_session"


def unique_dir(base_dir):
    if not base_dir.exists():
        return base_dir
    for i in range(2, 1000):
        candidate = base_dir.with_name(f"{base_dir.name}_{i}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not find a unique synthetic session folder name.")


def angle_to_tag(angle_deg):
    return f"{angle_deg:+07.1f}".replace("+", "p").replace("-", "m").replace(".", "p")


def synthesize_frame(mic_pos, angle_deg, rng, noise_std, fmin_hz, fmax_hz):
    n = BLOCK
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    source = rng.standard_normal(n)
    source_spec = np.fft.rfft(source)
    band = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    source_spec = np.where(band, source_spec, 0.0)

    theta = np.deg2rad(angle_deg)
    look = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
    delays = -(mic_pos @ look) / C

    channels = []
    for tau in delays:
        shifted_spec = source_spec * np.exp(-1j * 2.0 * np.pi * freqs * tau)
        x = np.fft.irfft(shifted_spec, n=n)
        x += noise_std * rng.standard_normal(n)
        channels.append(x.astype(np.float32))
    return np.stack(channels, axis=1)


def create_session(args):
    ANALYSIS_ROOT.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_name = f"smoke_{timestamp}"
    session_name = sanitize_name(args.name or default_name)
    session_dir = unique_dir(ANALYSIS_ROOT / session_name)
    raw_dir = session_dir / "raw_takes"
    raw_dir.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(args.seed)
    mic_pos = mic_positions_center_plus_ring(RING_RADIUS_M)

    manifest_rows = []
    take_id = 0
    angles = [float(wrap_deg(a)) for a in args.angles]

    for ground_truth_deg in angles:
        for sample_idx in range(1, args.samples_per_angle + 1):
            take_id += 1
            frame = synthesize_frame(
                mic_pos=mic_pos,
                angle_deg=ground_truth_deg,
                rng=rng,
                noise_std=args.noise_std,
                fmin_hz=float(args.source_band_hz[0]),
                fmax_hz=float(args.source_band_hz[1]),
            )
            rel_path = Path("raw_takes") / (
                f"take_{take_id:04d}_angle_{angle_to_tag(ground_truth_deg)}"
                f"_sample_{sample_idx:02d}.npz"
            )
            np.savez_compressed(
                session_dir / rel_path,
                x=frame,
                sample_rate_hz=np.float64(FS),
                block_size=np.int32(BLOCK),
                ground_truth_deg=np.float64(ground_truth_deg),
                sample_idx=np.int32(sample_idx),
                take_id=np.int32(take_id),
                session_id=np.array(session_dir.name),
                capture_wall_time_iso=np.array(datetime.now().isoformat(timespec="seconds")),
                frame_end_perf_sec=np.float64(0.0),
            )
            manifest_rows.append(
                {
                    "session_id": session_dir.name,
                    "take_id": take_id,
                    "ground_truth_deg": ground_truth_deg,
                    "sample_idx": sample_idx,
                    "raw_take_path": str(rel_path),
                    "block_size": BLOCK,
                    "sample_rate_hz": FS,
                    "capture_wall_time_iso": datetime.now().isoformat(timespec="seconds"),
                    "frame_end_perf_sec": 0.0,
                }
            )

    with (session_dir / "raw_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    notes = (
        "synthetic_smoke_session=true\n"
        f"sample_rate_hz={FS}\n"
        f"block_size={BLOCK}\n"
        f"samples_per_angle={args.samples_per_angle}\n"
        f"angles_deg={', '.join(f'{a:+.1f}' for a in angles)}\n"
        f"noise_std={args.noise_std}\n"
        f"source_band_hz={args.source_band_hz[0]:.1f},{args.source_band_hz[1]:.1f}\n"
        f"seed={args.seed}\n"
        "model=far_field_in_plane_broadband_frequency_domain_fractional_delay\n"
    )
    (session_dir / "notes.txt").write_text(notes, encoding="utf-8")
    return session_dir


def main():
    args = parse_args()
    session_dir = create_session(args)
    print(f"Created synthetic smoke session: {session_dir}")
    print(f"Manifest: {session_dir / 'raw_manifest.csv'}")

    if args.skip_analysis:
        return

    from analyze_doa_2d_experiments import analyze_session

    analyze_session(session_dir)


if __name__ == "__main__":
    main()
