import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt


ARRAY_DIAM_M = 0.09
RING_RADIUS_M = ARRAY_DIAM_M * 0.40


def mic_positions_center_plus_ring(r):
    pos = np.zeros((7, 2), dtype=np.float64)
    pos[0] = (0.0, 0.0)
    for k in range(6):
        ang = 2.0 * np.pi * k / 6.0
        pos[1 + k] = (r * np.cos(ang), r * np.sin(ang))
    return pos


def main():
    mic_pos = mic_positions_center_plus_ring(RING_RADIUS_M)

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
        ax.text(x + dx, y + dy, f"Mic {i}", fontsize=10)

    pad = 0.03
    ax.set_xlim(mic_pos[:, 0].min() - pad, mic_pos[:, 0].max() + pad)
    ax.set_ylim(mic_pos[:, 1].min() - pad, mic_pos[:, 1].max() + pad)
    ax.grid(True, alpha=0.3)
    out_path = "uma8_geometry_2d.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
