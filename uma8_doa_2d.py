import matplotlib.pyplot as plt
import numpy as np
import time

from doa_2d_core import (
    BLOCK,
    DOA2DEstimator,
    FS,
    N_ANGLES,
    RING_RADIUS_M,
    RingBuffer,
    choose_algorithm,
    choose_device,
    choose_geometry,
    open_input_stream,
)

ALGORITHM = None
GEOMETRY = None
REPORT_PERIOD_SEC = 1.0


plt.ion()


def build_plot(mic_pos, global_labels, algorithm):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")

    ax.scatter(mic_pos[:, 0], mic_pos[:, 1], s=100, c="tab:blue")
    ring = plt.Circle((0.0, 0.0), RING_RADIUS_M, fill=False, linestyle="--", color="0.5")
    ax.add_patch(ring)

    for i, (x, y) in enumerate(mic_pos):
        dx = 0.004 if x >= 0 else -0.018
        dy = 0.004 if y >= 0 else -0.008
        ax.text(x + dx, y + dy, f"Mic {global_labels[i]}", fontsize=10)

    pad = 0.06
    ax.set_xlim(mic_pos[:, 0].min() - pad, mic_pos[:, 0].max() + pad)
    ax.set_ylim(mic_pos[:, 1].min() - pad, mic_pos[:, 1].max() + pad)
    ax.grid(True, alpha=0.3)

    ray_len = RING_RADIUS_M + 0.05
    doa_line, = ax.plot([0.0, ray_len], [0.0, 0.0], color="tab:red", linewidth=2.5)
    doa_tip = ax.scatter([ray_len], [0.0], s=80, c="tab:red")
    status_text = ax.text(
        0.02,
        0.98,
        f"Algorithm: {algorithm}\nAzimuth: --- deg",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    return fig, doa_line, doa_tip, status_text, ray_len


def main():
    algorithm = ALGORITHM if ALGORITHM is not None else choose_algorithm()
    geometry = GEOMETRY if GEOMETRY is not None else choose_geometry()
    device_index = choose_device()

    startup_begin = time.perf_counter()
    estimator = DOA2DEstimator(algorithm, geometry=geometry)
    mic_pos = estimator.mic_pos
    fig, doa_line, doa_tip, status_text, ray_len = build_plot(mic_pos, estimator.selected_indices, algorithm)
    startup_ms = 1000.0 * (time.perf_counter() - startup_begin)

    rb = RingBuffer(capacity_frames=BLOCK * 4, channels=8)

    import sounddevice as sd

    dev = sd.query_devices(device_index)
    if dev["max_input_channels"] < 7:
        print(f"\nERROR: Selected device only has max_input_channels={dev['max_input_channels']}.")
        print("You need RAW mode + a device that exposes 8 inputs.")
        return

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        rb.push(indata.copy(), time.perf_counter())

    last_processed_end_ts = -float("inf")
    last_print = time.time()
    stat_window_start = time.perf_counter()
    stat_count = 0
    stat_compute_sum = 0.0
    stat_compute_max = 0.0
    stat_total_sum = 0.0
    stat_total_max = 0.0
    stat_gui_sum = 0.0
    stat_frame_age_sum = 0.0
    stat_frame_age_max = 0.0
    stat_overrun_count = 0

    print("\nRunning 2D DOA visualization... Ctrl+C to stop.")
    print(f"Device: {dev['name']}")
    print(f"Algorithm: {algorithm}")
    print(f"Geometry: {geometry} -> mics {estimator.selected_indices}")
    print(f"Steered angles: {N_ANGLES}")
    print(f"Startup setup time: {startup_ms:.2f} ms")
    if algorithm in {"BEAMFORM", "MUSIC"}:
        from doa_2d_core import FFT_HOP, FFT_SIZE, FREQ_MAX_HZ, FREQ_MIN_HZ, SUBSPACE_BINS

        print(
            f"Spectral processing: size={FFT_SIZE}, hop={FFT_HOP}, "
            f"bins={SUBSPACE_BINS}, band={FREQ_MIN_HZ:.0f}-{FREQ_MAX_HZ:.0f} Hz"
        )
    print("Tip: Use a broadband source in the array plane for the clearest azimuth estimate.\n")

    with open_input_stream(device_index, callback):
        while True:
            item = rb.get_last(BLOCK)
            if item is None:
                time.sleep(0.01)
                continue

            frame, frame_ts = item
            if frame_ts[-1] <= last_processed_end_ts:
                time.sleep(0.001)
                continue
            last_processed_end_ts = frame_ts[-1]

            loop_start = time.perf_counter()
            X = estimator.prepare_input(frame)
            az_deg = float(estimator.estimate(X))
            compute_done = time.perf_counter()

            az_rad = np.deg2rad(az_deg)
            x_tip = ray_len * np.cos(az_rad)
            y_tip = ray_len * np.sin(az_rad)
            doa_line.set_data([0.0, x_tip], [0.0, y_tip])
            doa_tip.set_offsets([[x_tip, y_tip]])
            status_text.set_text(f"Algorithm: {algorithm}\nAzimuth: {az_deg:+.1f} deg")

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            loop_end = time.perf_counter()

            compute_sec = compute_done - loop_start
            total_sec = loop_end - loop_start
            gui_sec = loop_end - compute_done
            newest_age_sec = loop_end - frame_ts[-1]
            center_age_sec = loop_end - frame_ts[len(frame_ts) // 2]

            stat_count += 1
            stat_compute_sum += compute_sec
            stat_compute_max = max(stat_compute_max, compute_sec)
            stat_total_sum += total_sec
            stat_total_max = max(stat_total_max, total_sec)
            stat_gui_sum += gui_sec
            stat_frame_age_sum += center_age_sec
            stat_frame_age_max = max(stat_frame_age_max, center_age_sec)
            if total_sec > (BLOCK / FS):
                stat_overrun_count += 1

            now = time.time()
            if now - last_print > 0.25:
                print(f"\r[{algorithm}] Azimuth: {az_deg:+6.1f} deg", end="")
                last_print = now

            stat_now = time.perf_counter()
            if stat_now - stat_window_start >= REPORT_PERIOD_SEC:
                elapsed = stat_now - stat_window_start
                rate_hz = stat_count / elapsed if elapsed > 0 else 0.0
                avg_compute_ms = 1000.0 * stat_compute_sum / max(stat_count, 1)
                max_compute_ms = 1000.0 * stat_compute_max
                avg_total_ms = 1000.0 * stat_total_sum / max(stat_count, 1)
                max_total_ms = 1000.0 * stat_total_max
                avg_gui_ms = 1000.0 * stat_gui_sum / max(stat_count, 1)
                avg_age_ms = 1000.0 * stat_frame_age_sum / max(stat_count, 1)
                max_age_ms = 1000.0 * stat_frame_age_max
                block_ms = 1000.0 * BLOCK / FS
                newest_age_ms = 1000.0 * newest_age_sec
                print(
                    "\n"
                    f"[timing:{algorithm}] rate={rate_hz:.1f} est/s | "
                    f"compute avg/max={avg_compute_ms:.2f}/{max_compute_ms:.2f} ms | "
                    f"loop avg/max={avg_total_ms:.2f}/{max_total_ms:.2f} ms | "
                    f"gui avg={avg_gui_ms:.2f} ms | "
                    f"frame-center age avg/max={avg_age_ms:.2f}/{max_age_ms:.2f} ms | "
                    f"newest-sample age={newest_age_ms:.2f} ms | "
                    f"block={block_ms:.2f} ms | "
                    f"overrun>{block_ms:.2f}ms: {stat_overrun_count}"
                )
                stat_window_start = stat_now
                stat_count = 0
                stat_compute_sum = 0.0
                stat_compute_max = 0.0
                stat_total_sum = 0.0
                stat_total_max = 0.0
                stat_gui_sum = 0.0
                stat_frame_age_sum = 0.0
                stat_frame_age_max = 0.0
                stat_overrun_count = 0

            time.sleep(0.01)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
