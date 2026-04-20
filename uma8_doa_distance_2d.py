import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import time


FS = 48000
USE_CH = 8
BLOCK = 4096
C = 343.0

ARRAY_DIAM_M = 0.09
RING_RADIUS_M = ARRAY_DIAM_M * 0.40
DIGITAL_GAIN = 8.0
MAX_LAG_SEC = 0.0015

SEARCH_DIAM_MULTIPLE = 5.0
SEARCH_RADIUS_M = 0.5 * SEARCH_DIAM_MULTIPLE * ARRAY_DIAM_M
MIN_RANGE_M = 0.05
GRID_N = 121
TOP_K = 300

DEVICE_INDEX = None

CENTER_CH = 0
RING_CHS = [1, 2, 3, 4, 5, 6]


def mic_positions_center_plus_ring(r):
    pos = np.zeros((7, 2), dtype=np.float64)
    pos[0] = (0.0, 0.0)
    for k in range(6):
        ang = 2.0 * np.pi * k / 6.0
        pos[1 + k] = (r * np.cos(ang), r * np.sin(ang))
    return pos


def gcc_phat(x, y, fs, max_tau=None):
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)

    n = 1
    L = len(x) + len(y)
    while n < L:
        n <<= 1

    X = np.fft.rfft(x, n=n)
    Y = np.fft.rfft(y, n=n)
    R = X * np.conj(Y)
    R /= (np.abs(R) + 1e-12)

    cc = np.fft.irfft(R, n=n)
    cc = np.concatenate((cc[-(n // 2):], cc[: (n // 2)]))
    lags = np.arange(-n // 2, n // 2) / fs

    if max_tau is not None:
        mask = (lags >= -max_tau) & (lags <= max_tau)
        cc = cc[mask]
        lags = lags[mask]
    return cc, lags


def choose_device():
    print("\n=== Audio devices ===")
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        print(f"[{i}] {d['name']}  (max_in={d['max_input_channels']}, hostapi={d['hostapi']})")
    print("\nPick the UMA-8 ASIO/RAW device (should show max_in >= 8).")
    return int(input("Enter INPUT device index: ").strip())


class RingBuffer:
    def __init__(self, capacity_frames, channels):
        self.capacity = capacity_frames
        self.channels = channels
        self.buf = np.zeros((capacity_frames, channels), dtype=np.float32)
        self.write = 0
        self.filled = 0

    def push(self, x):
        n = x.shape[0]
        if n >= self.capacity:
            self.buf[:] = x[-self.capacity:]
            self.write = 0
            self.filled = self.capacity
            return
        end = self.write + n
        if end <= self.capacity:
            self.buf[self.write:end] = x
        else:
            k = self.capacity - self.write
            self.buf[self.write:] = x[:k]
            self.buf[:end - self.capacity] = x[k:]
        self.write = end % self.capacity
        self.filled = min(self.capacity, self.filled + n)

    def get_last(self, n):
        if self.filled < n:
            return None
        start = (self.write - n) % self.capacity
        if start < self.write:
            return self.buf[start:self.write].copy()
        return np.vstack((self.buf[start:], self.buf[:self.write])).copy()


mic_pos = mic_positions_center_plus_ring(RING_RADIUS_M)
ring_pos = mic_pos[1:]

grid_axis = np.linspace(-SEARCH_RADIUS_M, SEARCH_RADIUS_M, GRID_N)
XX, YY = np.meshgrid(grid_axis, grid_axis, indexing="xy")
grid_points_all = np.stack([XX.ravel(), YY.ravel()], axis=1)
grid_range_all = np.linalg.norm(grid_points_all, axis=1)
grid_mask = grid_range_all >= MIN_RANGE_M
grid_points = grid_points_all[grid_mask]
grid_range = grid_range_all[grid_mask]
P = grid_points.shape[0]

d0 = np.linalg.norm(grid_points - mic_pos[0], axis=1)
d_ring = np.zeros((P, 6), dtype=np.float64)
for i in range(6):
    d_ring[:, i] = np.linalg.norm(grid_points - ring_pos[i], axis=1)
tau_pred = (d_ring - d0[:, None]) / C


plt.ion()
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_title("UMA-8 2D DOA + Distance")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_aspect("equal", adjustable="box")

ax.scatter(mic_pos[:, 0], mic_pos[:, 1], s=100, c="tab:blue")
ring = plt.Circle((0.0, 0.0), RING_RADIUS_M, fill=False, linestyle="--", color="0.5")
search = plt.Circle((0.0, 0.0), SEARCH_RADIUS_M, fill=False, linestyle=":", color="0.7")
ax.add_patch(ring)
ax.add_patch(search)

for i, (x, y) in enumerate(mic_pos):
    dx = 0.004 if x >= 0 else -0.018
    dy = 0.004 if y >= 0 else -0.008
    ax.text(x + dx, y + dy, f"Mic {i}", fontsize=10)

pad = 0.06
ax.set_xlim(-SEARCH_RADIUS_M - pad, SEARCH_RADIUS_M + pad)
ax.set_ylim(-SEARCH_RADIUS_M - pad, SEARCH_RADIUS_M + pad)
ax.grid(True, alpha=0.3)

cloud = ax.scatter([], [], s=18, alpha=0.30, c="tab:orange")
doa_line, = ax.plot([0.0, 0.0], [0.0, 0.0], color="tab:red", linewidth=2.5)
peak = ax.scatter([0.0], [MIN_RANGE_M], s=90, c="tab:red")
status_text = ax.text(
    0.02,
    0.98,
    "Azimuth: --- deg\nDistance: --- m",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=11,
    bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
)


def main():
    global DEVICE_INDEX
    if DEVICE_INDEX is None:
        DEVICE_INDEX = choose_device()

    d = sd.query_devices(DEVICE_INDEX)
    if d["max_input_channels"] < 7:
        print(f"\nERROR: Selected device only has max_input_channels={d['max_input_channels']}.")
        print("You need RAW mode + a device that exposes 8 inputs.")
        return

    rb = RingBuffer(capacity_frames=BLOCK * 4, channels=USE_CH)

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        rb.push(indata.copy())

    ch_order = [CENTER_CH] + RING_CHS
    last_print = time.time()

    print("\nRunning 2D DOA + distance visualization... Ctrl+C to stop.")
    print(f"Device: {d['name']}")
    print(f"Grid: {GRID_N}x{GRID_N}, valid points: {P}")
    print("Tip: This assumes the source is in roughly the same horizontal plane as the array.\n")

    with sd.InputStream(
        device=DEVICE_INDEX,
        channels=USE_CH,
        samplerate=FS,
        blocksize=0,
        dtype="float32",
        callback=callback
    ):
        while True:
            frame = rb.get_last(BLOCK)
            if frame is None:
                time.sleep(0.01)
                continue

            X = frame[:, :7]
            X = X[:, ch_order] * DIGITAL_GAIN
            x0 = X[:, 0]

            cc_list = []
            lags = None
            for i in range(1, 7):
                cc, l = gcc_phat(X[:, i], x0, FS, max_tau=MAX_LAG_SEC)
                cc_list.append(cc)
                lags = l
            cc_arr = np.stack(cc_list, axis=0)

            idx = np.searchsorted(lags, tau_pred, side="left")
            idx = np.clip(idx, 0, len(lags) - 1)

            vals = np.empty((P, 6), dtype=np.float64)
            for i in range(6):
                vals[:, i] = cc_arr[i, idx[:, i]]
            score = np.sum(vals, axis=1)

            peak_i = int(np.argmax(score))
            peak_xy = grid_points[peak_i]
            az_deg = float(np.degrees(np.arctan2(peak_xy[1], peak_xy[0])))
            dist_m = float(grid_range[peak_i])

            k = min(TOP_K, P)
            top_idx = np.argpartition(score, -k)[-k:]
            top_pts = grid_points[top_idx]

            cloud.set_offsets(top_pts)
            doa_line.set_data([0.0, peak_xy[0]], [0.0, peak_xy[1]])
            peak.set_offsets([peak_xy])
            status_text.set_text(
                f"Azimuth: {az_deg:+.1f} deg\n"
                f"Distance: {dist_m:.3f} m\n"
                f"x={peak_xy[0]:+.3f} m, y={peak_xy[1]:+.3f} m"
            )

            fig.canvas.draw_idle()
            fig.canvas.flush_events()

            now = time.time()
            if now - last_print > 0.25:
                print(
                    f"\rAzimuth: {az_deg:+6.1f} deg, distance: {dist_m:.3f} m, "
                    f"x={peak_xy[0]:+.3f} m, y={peak_xy[1]:+.3f} m",
                    end=""
                )
                last_print = now

            time.sleep(0.01)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
