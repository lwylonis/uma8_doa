import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import time

# =========================
# User settings
# =========================
FS = 48000
USE_CH = 8                 # UMA-8 RAW provides 8 inputs; ignore ch7
BLOCK = 4096               # 2048/4096. Bigger is stabler but more latency.
C = 343.0                  # m/s

ARRAY_DIAM_M = 0.09
RING_RADIUS_M = ARRAY_DIAM_M * 0.40

# 3D search volume (meters)
XY_MULTIPLE = 6.0          # x/y span = XY_MULTIPLE * diameter
Z_MIN = 0.02               # avoid z=0 plane issues
Z_MAX = 0.80
NX, NY, NZ = 31, 31, 21    # reduce if CPU is high, e.g. 21,21,15

MAX_LAG_SEC = 0.0015
TOP_K = 400
DIGITAL_GAIN = 8.0

DEVICE_INDEX = None

# Channel mapping (confirmed)
CENTER_CH = 0
RING_CHS = [1, 2, 3, 4, 5, 6]   # CCW around ring

# =========================
# Geometry: 7 mics
# =========================
def mic_positions_center_plus_ring(r):
    pos = np.zeros((7, 3), dtype=np.float64)
    pos[0] = (0.0, 0.0, 0.0)
    for k in range(6):
        ang = 2.0 * np.pi * k / 6.0
        pos[1 + k] = (r * np.cos(ang), r * np.sin(ang), 0.0)
    return pos

mic_pos = mic_positions_center_plus_ring(RING_RADIUS_M)

# =========================
# GCC-PHAT
# =========================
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

# =========================
# Device selection
# =========================
def choose_device():
    print("\n=== Audio devices ===")
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        print(f"[{i}] {d['name']}  (max_in={d['max_input_channels']}, hostapi={d['hostapi']})")
    print("\nPick the UMA-8 ASIO/RAW device (should show max_in >= 8).")
    return int(input("Enter INPUT device index: ").strip())

# =========================
# Simple ring buffer
# =========================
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
        else:
            return np.vstack((self.buf[start:], self.buf[:self.write])).copy()

# =========================
# Build 3D grid + precompute delays
# =========================
half_xy = 0.5 * (XY_MULTIPLE * ARRAY_DIAM_M)

xs = np.linspace(-half_xy, half_xy, NX)
ys = np.linspace(-half_xy, half_xy, NY)
zs = np.linspace(Z_MIN, Z_MAX, NZ)

XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="xy")
grid_points = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)  # (P,3)
P = grid_points.shape[0]

d0 = np.linalg.norm(grid_points - mic_pos[0], axis=1)  # (P,)
d_ring = np.zeros((P, 6), dtype=np.float64)
for i in range(6):
    d_ring[:, i] = np.linalg.norm(grid_points - mic_pos[1 + i], axis=1)
tau_pred = (d_ring - d0[:, None]) / C  # (P,6)

# =========================
# Plot setup (3D)
# =========================
plt.ion()
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")
ax.set_title("UMA-8 Near-field 3D SRP-PHAT (point cloud)")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.set_xlim(xs[0], xs[-1])
ax.set_ylim(ys[0], ys[-1])
ax.set_zlim(zs[0], zs[-1])

# mic markers (static)
ax.scatter([0], [0], [0], marker="x", s=90, label="Mic 0 (center)")
ax.scatter(mic_pos[1:, 0], mic_pos[1:, 1], mic_pos[1:, 2], s=45, label="Mics 1..6 (ring)")
ax.legend(loc="upper right")

# dynamic artists (created once)
cloud = ax.scatter([], [], [], s=8, alpha=0.35)
peak = ax.scatter([0], [0], [0.2], s=120, marker="o")

# =========================
# Main loop
# =========================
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
    print("\nRunning 3D localization... Ctrl+C to stop.")
    print(f"Device: {d['name']}")
    print(f"Grid: {NX}x{NY}x{NZ} = {P} voxels")
    print("Tip: Use a continuous broadband sound (pink noise / music / hiss) for best results.\n")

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

            # Use ch0..ch6
            X = frame[:, :7]
            X = X[:, ch_order] * DIGITAL_GAIN
            x0 = X[:, 0]

            # GCC-PHAT for ring vs center
            cc_list = []
            lags = None
            for i in range(1, 7):
                cc, l = gcc_phat(X[:, i], x0, FS, max_tau=MAX_LAG_SEC)
                cc_list.append(cc)
                lags = l
            cc_arr = np.stack(cc_list, axis=0)  # (6, L)

            # Score all voxels by looking up cc at predicted delays
            idx = np.searchsorted(lags, tau_pred, side="left")
            idx = np.clip(idx, 0, len(lags) - 1)

            vals = np.empty((P, 6), dtype=np.float64)
            for i in range(6):
                vals[:, i] = cc_arr[i, idx[:, i]]
            score = np.sum(vals, axis=1)

            # Peak and cloud
            peak_i = int(np.argmax(score))
            peak_xyz = grid_points[peak_i]

            k = min(TOP_K, P)
            top_idx = np.argpartition(score, -k)[-k:]
            top_pts = grid_points[top_idx]

            # Update dynamic artists via _offsets3d
            cloud._offsets3d = (top_pts[:, 0], top_pts[:, 1], top_pts[:, 2])
            peak._offsets3d = ([peak_xyz[0]], [peak_xyz[1]], [peak_xyz[2]])

            fig.canvas.draw_idle()
            fig.canvas.flush_events()

            now = time.time()
            if now - last_print > 0.25:
                r = float(np.linalg.norm(peak_xyz))
                print(f"\rPeak: x={peak_xyz[0]:+.3f} m, y={peak_xyz[1]:+.3f} m, z={peak_xyz[2]:.3f} m, |r|≈{r:.3f} m", end="")
                last_print = now

            time.sleep(0.01)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
