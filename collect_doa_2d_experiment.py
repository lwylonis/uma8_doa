import csv
from datetime import datetime
from pathlib import Path
import re
import shutil
import time

import numpy as np
import sounddevice as sd

from doa_2d_core import BLOCK, CH_ORDER, FS, RingBuffer, choose_device, open_input_stream, wrap_deg


CAPTURES_PER_ANGLE = 30
CAPTURE_INTERVAL_SEC = 0.5
ANALYSIS_ROOT = Path("doa_2d_analysis")


def prompt_ground_truth():
    while True:
        text = input(
            "\nEnter ground-truth angle in degrees, "
            "'undo' to discard the most recent angle, "
            "'done' to finish and save, or 'abort' to discard: "
        ).strip()
        lowered = text.lower()
        if lowered in {"abort", "cancel", "discard"}:
            return "ABORT"
        if lowered in {"undo", "u", "back"}:
            return "UNDO"
        if lowered in {"done", "quit", "q", "exit"}:
            return None
        if not text:
            print("Blank input ignored. Enter an angle, 'undo', 'done', or 'abort'.")
            continue
        try:
            return float(text)
        except ValueError:
            print("Invalid input. Enter a numeric angle, 'undo', 'done', or 'abort'.")


def prompt_experiment_name(default_name):
    text = input(f"\nEnter a name for this experiment folder [{default_name}]: ").strip()
    return text or default_name


def sanitize_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("._") or "experiment"


def unique_dir(base_dir):
    if not base_dir.exists():
        return base_dir
    for i in range(2, 1000):
        candidate = base_dir.with_name(f"{base_dir.name}_{i}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not find a unique experiment folder name.")


def wait_for_new_block(rb, last_processed_end_ts):
    while True:
        item = rb.get_last(BLOCK)
        if item is None:
            time.sleep(0.005)
            continue
        frame, frame_ts = item
        if frame_ts[-1] <= last_processed_end_ts:
            time.sleep(0.001)
            continue
        return frame, frame_ts


def angle_to_tag(angle_deg):
    return f"{angle_deg:+07.1f}".replace("+", "p").replace("-", "m").replace(".", "p")


def undo_last_angle_batch(temp_dir, manifest_rows, angle_history, angle_batches):
    if not angle_batches:
        print("Nothing to undo yet.")
        return 0

    batch = angle_batches.pop()
    removed_count = 0
    for rel_take_path in batch["raw_take_paths"]:
        abs_take_path = temp_dir / rel_take_path
        if abs_take_path.exists():
            abs_take_path.unlink()
        removed_count += 1

    del manifest_rows[-removed_count:]
    if angle_history:
        angle_history.pop()

    print(
        f"Removed the most recent angle batch: "
        f"{batch['ground_truth_deg']:+.1f} deg ({removed_count} captures)."
    )
    return int(manifest_rows[-1]["take_id"]) if manifest_rows else 0


def main():
    ANALYSIS_ROOT.mkdir(exist_ok=True)
    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_dir = ANALYSIS_ROOT / f"_tmp_{session_stamp}"
    raw_dir = temp_dir / "raw_takes"
    raw_dir.mkdir(parents=True, exist_ok=False)

    finalized = False
    manifest_rows = []
    angle_history = []
    angle_batches = []

    try:
        device_index = choose_device()
        dev = sd.query_devices(device_index)
        if dev["max_input_channels"] < 7:
            print(f"\nERROR: Selected device only has max_input_channels={dev['max_input_channels']}.")
            print("You need RAW mode + a device that exposes 8 inputs.")
            return

        startup_begin = time.perf_counter()
        rb = RingBuffer(capacity_frames=BLOCK * 4, channels=8)
        startup_ms = 1000.0 * (time.perf_counter() - startup_begin)

        def callback(indata, frames, time_info, status):
            if status:
                print(status)
            rb.push(indata.copy(), time.perf_counter())

        last_processed_end_ts = -float("inf")
        take_id = 0

        print("\nCollecting raw DOA experiment data.")
        print(f"Device: {dev['name']}")
        print(f"Captures per angle: {CAPTURES_PER_ANGLE}")
        print(f"Capture interval: {CAPTURE_INTERVAL_SEC:.2f} s")
        print(f"Block size: {BLOCK} samples")
        print(f"Sample rate: {FS} Hz")
        print(f"Temporary session folder: {temp_dir}")
        print("This script collects raw 7-mic frames only. Algorithms/geometries are applied later.\n")

        with open_input_stream(device_index, callback):
            while True:
                gt_deg = prompt_ground_truth()
                if gt_deg == "ABORT":
                    print("Aborting run. Discarding all collected measurements.")
                    return
                if gt_deg == "UNDO":
                    take_id = undo_last_angle_batch(temp_dir, manifest_rows, angle_history, angle_batches)
                    continue
                if gt_deg is None:
                    break
                gt_deg = float(wrap_deg(gt_deg))

                angle_history.append(gt_deg)
                print(f"Collecting {CAPTURES_PER_ANGLE} raw captures at ground truth {gt_deg:+.1f} deg...")
                next_sample_time = time.perf_counter()
                batch_take_paths = []

                for sample_idx in range(1, CAPTURES_PER_ANGLE + 1):
                    while time.perf_counter() < next_sample_time:
                        time.sleep(0.001)

                    frame, frame_ts = wait_for_new_block(rb, last_processed_end_ts)
                    last_processed_end_ts = frame_ts[-1]
                    frame7 = frame[:, :7][:, CH_ORDER].astype(np.float32, copy=False)

                    take_id += 1
                    rel_take_path = Path("raw_takes") / f"take_{take_id:04d}_angle_{angle_to_tag(gt_deg)}_sample_{sample_idx:02d}.npz"
                    abs_take_path = temp_dir / rel_take_path
                    np.savez_compressed(
                        abs_take_path,
                        x=frame7,
                        sample_rate_hz=np.float64(FS),
                        block_size=np.int32(BLOCK),
                        ground_truth_deg=np.float64(gt_deg),
                        sample_idx=np.int32(sample_idx),
                        take_id=np.int32(take_id),
                        session_id=np.array(session_stamp),
                        capture_wall_time_iso=np.array(datetime.now().isoformat(timespec="seconds")),
                        frame_end_perf_sec=np.float64(frame_ts[-1]),
                    )

                    manifest_rows.append(
                        {
                            "session_id": session_stamp,
                            "take_id": take_id,
                            "ground_truth_deg": gt_deg,
                            "sample_idx": sample_idx,
                            "raw_take_path": str(rel_take_path),
                            "block_size": BLOCK,
                            "sample_rate_hz": FS,
                            "capture_wall_time_iso": datetime.now().isoformat(timespec="seconds"),
                            "frame_end_perf_sec": frame_ts[-1],
                        }
                    )
                    batch_take_paths.append(rel_take_path)

                    rms = np.sqrt(np.mean(np.square(frame7.astype(np.float64)), axis=0))
                    print(
                        f"  capture {sample_idx:02d}/{CAPTURES_PER_ANGLE}: "
                        f"saved {rel_take_path.name} | "
                        f"median RMS={np.median(rms):.5f}"
                    )
                    next_sample_time += CAPTURE_INTERVAL_SEC

                angle_batches.append(
                    {
                        "ground_truth_deg": gt_deg,
                        "raw_take_paths": batch_take_paths,
                    }
                )

        if not manifest_rows:
            print("No measurements collected. Nothing saved.")
            return

        default_name = f"{session_stamp}_raw_session"
        folder_name = sanitize_name(prompt_experiment_name(default_name))
        final_dir = unique_dir(ANALYSIS_ROOT / folder_name)
        temp_dir.rename(final_dir)
        finalized = True

        manifest_path = final_dir / "raw_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

        notes_path = final_dir / "notes.txt"
        unique_angles = ", ".join(f"{a:+.1f}" for a in angle_history)
        notes_path.write_text(
            f"device_name={dev['name']}\n"
            f"sample_rate_hz={FS}\n"
            f"block_size={BLOCK}\n"
            f"captures_per_angle={CAPTURES_PER_ANGLE}\n"
            f"capture_interval_sec={CAPTURE_INTERVAL_SEC}\n"
            f"angles_entered={unique_angles}\n"
            f"startup_setup_time_ms={startup_ms:.2f}\n",
            encoding="utf-8",
        )

        print(f"\nSaved raw session to {final_dir}")
        print(f"Manifest: {manifest_path}")
        print("Run analyze_doa_2d_experiments.py on this folder to compute all algorithms and plots.")

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if not finalized and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
