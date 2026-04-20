import time

import numpy as np


FS = 48000
USE_CH = 8
BLOCK = 4096
C = 343.0

ARRAY_DIAM_M = 0.09
RING_RADIUS_M = ARRAY_DIAM_M * 0.40
DIGITAL_GAIN = 8.0
MAX_LAG_SEC = 0.0015
N_ANGLES = 361

FFT_SIZE = 512
FFT_HOP = 256
FREQ_MIN_HZ = 700.0
FREQ_MAX_HZ = 4000.0
SUBSPACE_BINS = 12
EPS = 1e-12

CENTER_CH = 0
RING_CHS = [1, 2, 3, 4, 5, 6]
CH_ORDER = [CENTER_CH] + RING_CHS

ALGORITHMS = [
    "GCC_PHAT_SCAN",
    "SRP_PHAT_SCAN",
    "XCORR_SCAN",
    "XCORR_LS",
    "BEAMFORM",
    "MUSIC",
]

GEOMETRIES = {
    "FULL7": [0, 1, 2, 3, 4, 5, 6],
    "TRIANGLE3": [1, 3, 5],
    "RECT4": [2, 3, 5, 6],
}


def mic_positions_center_plus_ring(r):
    pos = np.zeros((7, 2), dtype=np.float64)
    pos[0] = (0.0, 0.0)
    for k in range(6):
        ang = 2.0 * np.pi * k / 6.0
        pos[1 + k] = (r * np.cos(ang), r * np.sin(ang))
    return pos


def wrap_deg(angle_deg):
    return ((angle_deg + 180.0) % 360.0) - 180.0


def choose_device():
    import sounddevice as sd

    print("\n=== Audio devices ===")
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        print(f"[{i}] {d['name']}  (max_in={d['max_input_channels']}, hostapi={d['hostapi']})")
    print("\nPick the UMA-8 ASIO/RAW device (should show max_in >= 8).")
    return int(input("Enter INPUT device index: ").strip())


def choose_algorithm():
    print("\n=== DOA algorithms ===")
    for i, name in enumerate(ALGORITHMS):
        print(f"[{i}] {name}")
    print("\nPick the DOA algorithm to use.")
    idx = int(input("Enter algorithm index: ").strip())
    return ALGORITHMS[idx]


def choose_geometry():
    names = list(GEOMETRIES.keys())
    print("\n=== Microphone geometries ===")
    for i, name in enumerate(names):
        print(f"[{i}] {name}  -> mics {GEOMETRIES[name]}")
    print("\nPick the microphone geometry to use.")
    idx = int(input("Enter geometry index: ").strip())
    return names[idx]


class RingBuffer:
    def __init__(self, capacity_frames, channels):
        self.capacity = capacity_frames
        self.channels = channels
        self.buf = np.zeros((capacity_frames, channels), dtype=np.float32)
        self.ts = np.zeros(capacity_frames, dtype=np.float64)
        self.write = 0
        self.filled = 0

    def push(self, x, t_end):
        n = x.shape[0]
        t = t_end - (np.arange(n, 0, -1, dtype=np.float64) / FS)
        if n >= self.capacity:
            self.buf[:] = x[-self.capacity:]
            self.ts[:] = t[-self.capacity:]
            self.write = 0
            self.filled = self.capacity
            return
        end = self.write + n
        if end <= self.capacity:
            self.buf[self.write:end] = x
            self.ts[self.write:end] = t
        else:
            k = self.capacity - self.write
            self.buf[self.write:] = x[:k]
            self.ts[self.write:] = t[:k]
            self.buf[:end - self.capacity] = x[k:]
            self.ts[:end - self.capacity] = t[k:]
        self.write = end % self.capacity
        self.filled = min(self.capacity, self.filled + n)

    def get_last(self, n):
        if self.filled < n:
            return None
        start = (self.write - n) % self.capacity
        if start < self.write:
            return self.buf[start:self.write].copy(), self.ts[start:self.write].copy()
        return (
            np.vstack((self.buf[start:], self.buf[:self.write])).copy(),
            np.concatenate((self.ts[start:], self.ts[:self.write])).copy(),
        )


def normalize_signal(x, eps=1e-12):
    y = x.astype(np.float64, copy=False) - float(np.mean(x))
    n = float(np.linalg.norm(y))
    if n < eps:
        return np.zeros_like(y)
    return y / n


def build_snapshot_spectra(X, fft_size, hop):
    if X.shape[0] < fft_size:
        return None
    n_snap = 1 + (X.shape[0] - fft_size) // hop
    idx = np.arange(fft_size)[None, :] + hop * np.arange(n_snap)[:, None]
    frames = X[idx]
    window = np.hanning(fft_size).astype(np.float64)
    frames = frames * window[None, :, None]
    return np.fft.rfft(frames, axis=1)


def choose_frequency_bins(spectra, candidate_bins, n_bins):
    if spectra is None or candidate_bins.size == 0:
        return np.array([], dtype=int)
    band_power = np.mean(np.abs(spectra[:, candidate_bins, :]) ** 2, axis=(0, 2))
    if band_power.size == 0:
        return np.array([], dtype=int)
    k = min(n_bins, band_power.size)
    rel_idx = np.argpartition(band_power, -k)[-k:]
    rel_idx = rel_idx[np.argsort(band_power[rel_idx])[::-1]]
    return candidate_bins[rel_idx]


def _parabolic_lag_refine(corr_vals, idx):
    if idx <= 0 or idx >= len(corr_vals) - 1:
        return float(idx)
    y0 = float(corr_vals[idx - 1])
    y1 = float(corr_vals[idx])
    y2 = float(corr_vals[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < EPS:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    return float(idx + np.clip(delta, -1.0, 1.0))


def _xcorr_limited(x, y, max_lag_samples):
    corr = np.correlate(x, y, mode="full")
    lags = np.arange(-len(y) + 1, len(x), dtype=float)
    if max_lag_samples > 0:
        mask = np.abs(lags) <= float(max_lag_samples)
        return lags[mask], corr[mask]
    return lags, corr


def _gcc_phat_limited(
    x,
    y,
    max_lag_samples,
    fs,
    phat_fmin,
    phat_fmax,
    apply_hann,
):
    if apply_hann:
        win = np.hanning(len(x))
        x = x * win
        y = y * win

    n_total = len(x) + len(y)
    n_fft = 1
    while n_fft < n_total:
        n_fft <<= 1

    x_spec = np.fft.rfft(x, n=n_fft)
    y_spec = np.fft.rfft(y, n=n_fft)
    cross = x_spec * np.conj(y_spec)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    band = np.ones_like(freqs, dtype=bool)
    if phat_fmin > 0.0:
        band &= freqs >= phat_fmin
    if phat_fmax > 0.0:
        band &= freqs <= phat_fmax
    if np.any(band):
        cross = np.where(band, cross, 0.0 + 0.0j)

    cross /= np.maximum(np.abs(cross), EPS)
    corr = np.fft.irfft(cross, n=n_fft)
    corr = np.concatenate((corr[-(n_fft // 2):], corr[: n_fft // 2]))
    lags = np.arange(-(n_fft // 2), n_fft // 2, dtype=float)
    if max_lag_samples > 0:
        mask = np.abs(lags) <= float(max_lag_samples)
        return lags[mask], corr[mask]
    return lags, corr


def estimate_tdoa_seconds_xcorr(frame, fs, ref_ch, max_lag_samples):
    n_ch = frame.shape[1]
    x_ref = normalize_signal(frame[:, ref_ch])
    out = {}
    for ch in range(n_ch):
        if ch == ref_ch:
            continue
        x = normalize_signal(frame[:, ch])
        lags, corr = _xcorr_limited(x, x_ref, max_lag_samples)
        idx = int(np.argmax(corr))
        idx_refined = _parabolic_lag_refine(corr, idx)
        lag = float(np.interp(idx_refined, np.arange(len(lags), dtype=float), lags))
        out[(ref_ch, ch)] = lag / float(fs)
    return out


def doa_from_tdoa_ls(tdoa_ref, mic_positions_xy, ref_ch, c_sound):
    rows = []
    rhs = []
    r_ref = mic_positions_xy[ref_ch]
    for ch in range(mic_positions_xy.shape[0]):
        if ch == ref_ch:
            continue
        key = (ref_ch, ch)
        if key not in tdoa_ref:
            continue
        dr = mic_positions_xy[ch] - r_ref
        rows.append([float(dr[0]), float(dr[1])])
        rhs.append(float(-c_sound * tdoa_ref[key]))
    if len(rows) < 2:
        return float("nan")
    A = np.asarray(rows, dtype=float)
    b = np.asarray(rhs, dtype=float)
    u_hat, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    norm_u = float(np.linalg.norm(u_hat))
    if norm_u < EPS:
        return float("nan")
    u = u_hat / norm_u
    return float(wrap_deg(np.degrees(np.arctan2(u[1], u[0]))))


def angle_scan_pairwise_scores(
    frame,
    mic_positions,
    c,
    fs,
    theta_scan_deg,
    max_lag_samples,
    corr_mode,
    phat_fmin,
    phat_fmax,
    phat_hann,
    use_abs_score,
):
    if corr_mode not in {"gcc_phat", "xcorr"}:
        raise ValueError("corr_mode must be 'gcc_phat' or 'xcorr'.")

    th = np.deg2rad(np.asarray(theta_scan_deg, dtype=float))
    u = np.stack([np.cos(th), np.sin(th)], axis=1)

    n_ch = frame.shape[1]
    score = np.zeros(len(theta_scan_deg), dtype=float)
    pair_count = 0

    for i in range(n_ch):
        x_i = normalize_signal(frame[:, i])
        for j in range(i + 1, n_ch):
            x_j = normalize_signal(frame[:, j])
            if corr_mode == "gcc_phat":
                lags, corr = _gcc_phat_limited(
                    x_i,
                    x_j,
                    max_lag_samples=max_lag_samples,
                    fs=fs,
                    phat_fmin=phat_fmin,
                    phat_fmax=phat_fmax,
                    apply_hann=phat_hann,
                )
            else:
                lags, corr = _xcorr_limited(x_i, x_j, max_lag_samples=max_lag_samples)

            corr_eval = np.abs(corr) if use_abs_score else corr
            m = float(np.max(np.abs(corr_eval)))
            if m > 0.0:
                corr_eval = corr_eval / m

            dr = mic_positions[i] - mic_positions[j]
            dt_pred = -(u @ dr) / c
            lag_pred = dt_pred * fs
            pair_vals = np.interp(lag_pred, lags, corr_eval, left=0.0, right=0.0)
            score += pair_vals
            pair_count += 1

    if pair_count > 0:
        score /= float(pair_count)
    score -= float(np.min(score))
    m = float(np.max(score))
    if m > 0.0:
        score /= m
    k_best = int(np.argmax(score))
    return score, float(theta_scan_deg[k_best]), float(score[k_best])


def get_geometry_positions(geometry):
    if geometry not in GEOMETRIES:
        raise ValueError(f"Unsupported geometry {geometry!r}")
    all_pos = mic_positions_center_plus_ring(RING_RADIUS_M)
    return all_pos[np.asarray(GEOMETRIES[geometry], dtype=int)]


class DOA2DEstimator:
    def __init__(self, algorithm, geometry="FULL7"):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported algorithm {algorithm!r}")
        if geometry not in GEOMETRIES:
            raise ValueError(f"Unsupported geometry {geometry!r}")

        self.algorithm = algorithm
        self.geometry = geometry
        self.all_mic_pos = mic_positions_center_plus_ring(RING_RADIUS_M)
        self.selected_indices = list(GEOMETRIES[geometry])
        self.mic_pos = self.all_mic_pos[self.selected_indices]

        self.angles_deg = np.linspace(-180.0, 180.0, N_ANGLES)
        self.angles_rad = np.deg2rad(self.angles_deg)
        self.look_dirs = np.stack([np.cos(self.angles_rad), np.sin(self.angles_rad)], axis=1)
        self.tau_pred_all = -(self.mic_pos @ self.look_dirs.T) / C

        self.reference_local_idx, self.reference_global_idx = self._choose_reference_mic()

        pair_list = []
        pair_baselines = []
        for i in range(len(self.mic_pos)):
            for j in range(i + 1, len(self.mic_pos)):
                pair_list.append((i, j))
                pair_baselines.append(self.mic_pos[i] - self.mic_pos[j])
        self.pair_list_all = pair_list
        self.pair_baselines = np.stack(pair_baselines, axis=0)
        self.tau_pred_pairs = -(self.pair_baselines @ self.look_dirs.T) / C
        max_pair_dist = float(np.max(np.linalg.norm(self.pair_baselines, axis=1)))
        self.max_lag_samples = int(round(min(MAX_LAG_SEC, 1.1 * max_pair_dist / C + 1.0 / FS) * FS))

        self.fft_freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / FS)
        self.subspace_freq_bins = np.where(
            (self.fft_freqs >= FREQ_MIN_HZ) & (self.fft_freqs <= FREQ_MAX_HZ)
        )[0]

    def _choose_reference_mic(self):
        if 0 in self.selected_indices:
            local_idx = self.selected_indices.index(0)
            return local_idx, 0

        centroid = np.mean(self.mic_pos, axis=0)
        dist = np.linalg.norm(self.mic_pos - centroid[None, :], axis=1)
        min_dist = float(np.min(dist))
        candidate_locals = np.where(np.isclose(dist, min_dist, atol=1e-12, rtol=0.0))[0]
        best_local = min(candidate_locals, key=lambda k: self.selected_indices[int(k)])
        return int(best_local), int(self.selected_indices[int(best_local)])

    def prepare_input(self, frame):
        X = frame[:, :7]
        X = X[:, CH_ORDER]
        return X[:, self.selected_indices] * DIGITAL_GAIN

    def estimate(self, X):
        if self.algorithm == "GCC_PHAT_SCAN":
            return self._doa_gcc_phat_scan(X)
        if self.algorithm == "SRP_PHAT_SCAN":
            return self._doa_srp_phat_scan(X)
        if self.algorithm == "XCORR_SCAN":
            return self._doa_xcorr_scan(X)
        if self.algorithm == "XCORR_LS":
            return self._doa_xcorr_ls(X)
        if self.algorithm == "BEAMFORM":
            return self._doa_beamform(X)
        if self.algorithm == "MUSIC":
            return self._doa_music(X)
        raise ValueError(f"Unsupported algorithm {self.algorithm!r}")

    def _doa_gcc_phat_scan(self, X):
        _, best_deg, _ = angle_scan_pairwise_scores(
            frame=X,
            mic_positions=self.mic_pos,
            c=C,
            fs=FS,
            theta_scan_deg=self.angles_deg,
            max_lag_samples=self.max_lag_samples,
            corr_mode="gcc_phat",
            phat_fmin=FREQ_MIN_HZ,
            phat_fmax=FREQ_MAX_HZ,
            phat_hann=True,
            use_abs_score=False,
        )
        return best_deg

    def _doa_srp_phat_scan(self, X):
        _, best_deg, _ = angle_scan_pairwise_scores(
            frame=X,
            mic_positions=self.mic_pos,
            c=C,
            fs=FS,
            theta_scan_deg=self.angles_deg,
            max_lag_samples=self.max_lag_samples,
            corr_mode="gcc_phat",
            phat_fmin=FREQ_MIN_HZ,
            phat_fmax=FREQ_MAX_HZ,
            phat_hann=True,
            use_abs_score=True,
        )
        return best_deg

    def _doa_xcorr_scan(self, X):
        _, best_deg, _ = angle_scan_pairwise_scores(
            frame=X,
            mic_positions=self.mic_pos,
            c=C,
            fs=FS,
            theta_scan_deg=self.angles_deg,
            max_lag_samples=self.max_lag_samples,
            corr_mode="xcorr",
            phat_fmin=0.0,
            phat_fmax=0.0,
            phat_hann=False,
            use_abs_score=False,
        )
        return best_deg

    def _doa_xcorr_ls(self, X):
        tdoa = estimate_tdoa_seconds_xcorr(
            frame=X,
            fs=FS,
            ref_ch=self.reference_local_idx,
            max_lag_samples=self.max_lag_samples,
        )
        return doa_from_tdoa_ls(
            tdoa_ref=tdoa,
            mic_positions_xy=self.mic_pos,
            ref_ch=self.reference_local_idx,
            c_sound=C,
        )

    def _doa_beamform(self, X):
        Xz = X.astype(np.float64, copy=True)
        Xz -= np.mean(Xz, axis=0, keepdims=True)

        spectra = build_snapshot_spectra(Xz, FFT_SIZE, FFT_HOP)
        freq_bins = choose_frequency_bins(spectra, self.subspace_freq_bins, SUBSPACE_BINS)
        if spectra is None or freq_bins.size == 0:
            return self._doa_srp_phat_scan(X)

        score = np.zeros(N_ANGLES, dtype=np.float64)
        for bin_idx in freq_bins:
            Y = spectra[:, bin_idx, :]
            f_hz = self.fft_freqs[bin_idx]
            A = np.exp(1j * 2.0 * np.pi * f_hz * self.tau_pred_all)
            beam_out = Y @ A
            score += np.mean(np.abs(beam_out) ** 2, axis=0)
        return float(self.angles_deg[int(np.argmax(score))])

    def _doa_music(self, X):
        Xz = X.astype(np.float64, copy=True)
        Xz -= np.mean(Xz, axis=0, keepdims=True)

        spectra = build_snapshot_spectra(Xz, FFT_SIZE, FFT_HOP)
        freq_bins = choose_frequency_bins(spectra, self.subspace_freq_bins, SUBSPACE_BINS)
        if spectra is None or freq_bins.size == 0:
            return self._doa_srp_phat_scan(X)

        score = np.zeros(N_ANGLES, dtype=np.float64)
        for bin_idx in freq_bins:
            Y = spectra[:, bin_idx, :]
            R = (Y.conj().T @ Y) / max(Y.shape[0], 1)
            _, evecs = np.linalg.eigh(R)
            noise_space = evecs[:, :-1]
            f_hz = self.fft_freqs[bin_idx]
            A = np.exp(1j * 2.0 * np.pi * f_hz * self.tau_pred_all)
            proj = noise_space.conj().T @ A
            denom = np.sum(np.abs(proj) ** 2, axis=0)
            score += 1.0 / (denom + EPS)
        return float(self.angles_deg[int(np.argmax(score))])


def open_input_stream(device_index, callback):
    import sounddevice as sd

    return sd.InputStream(
        device=device_index,
        channels=USE_CH,
        samplerate=FS,
        blocksize=0,
        dtype="float32",
        callback=callback,
    )


def current_timestamp():
    return time.perf_counter()
