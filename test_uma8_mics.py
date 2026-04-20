import time

import numpy as np
import sounddevice as sd

from doa_2d_core import CH_ORDER, FS, RingBuffer, choose_device


USE_CH = 8
RECORD_SEC = 3.0
RMS_EPS = 1e-12
CLIP_THRESH = 0.98


def dbfs(x):
    return 20.0 * np.log10(max(float(x), RMS_EPS))


def record_window(device_index, seconds, prompt):
    print(f"\n{prompt}")
    print(f"Recording for {seconds:.1f} seconds...")
    target_frames = int(FS * seconds)
    rb = RingBuffer(capacity_frames=int(FS * seconds * 3), channels=USE_CH)

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        rb.push(indata.copy(), time.perf_counter())

    with sd.InputStream(
        device=device_index,
        channels=USE_CH,
        samplerate=FS,
        blocksize=0,
        dtype="float32",
        callback=callback,
    ):
        deadline = time.perf_counter() + seconds + 3.0
        while rb.filled < target_frames:
            if time.perf_counter() > deadline:
                raise RuntimeError(
                    f"Timed out waiting for audio. Captured {rb.filled} of {target_frames} frames."
                )
            time.sleep(0.01)

    item = rb.get_last(target_frames)
    if item is None:
        raise RuntimeError("Not enough audio captured for analysis.")
    frame, _ = item
    return frame[:, :7][:, CH_ORDER]


def summarize_channels(frame):
    rms = np.sqrt(np.mean(np.square(frame.astype(np.float64)), axis=0))
    peak = np.max(np.abs(frame), axis=0)
    clip_frac = np.mean(np.abs(frame) >= CLIP_THRESH, axis=0)
    dc = np.mean(frame, axis=0)
    return rms, peak, clip_frac, dc


def classify_channels(silence_rms, active_rms):
    median_active = float(np.median(active_rms))
    results = []
    for i in range(len(active_rms)):
        gain_ratio = active_rms[i] / max(silence_rms[i], RMS_EPS)
        relative = active_rms[i] / max(median_active, RMS_EPS)
        if active_rms[i] < 5e-5:
            status = "very low / dead?"
        elif gain_ratio < 2.0:
            status = "not responding much"
        elif relative < 0.25:
            status = "weak"
        elif relative > 4.0:
            status = "much hotter than others"
        else:
            status = "ok"
        results.append((gain_ratio, relative, status))
    return results


def main():
    device_index = choose_device()
    dev = sd.query_devices(device_index)
    if dev["max_input_channels"] < 7:
        print(f"\nERROR: Selected device only has max_input_channels={dev['max_input_channels']}.")
        print("You need RAW mode + a device that exposes 8 inputs.")
        return

    print("\nUMA-8 microphone health check")
    print("This test has two phases:")
    print("1. Stay quiet for a few seconds so the script can measure the noise floor.")
    print("2. Make a clear broadband sound near the array, like speaking, clapping, or keys jingling.")
    print("For a stronger directional check, move the sound source around the array between runs.")

    input("\nPress Enter to start the silence phase...")
    silence = record_window(device_index, RECORD_SEC, "Silence phase: keep the room as quiet as practical.")

    input("\nPress Enter to start the active phase...")
    active = record_window(
        device_index,
        RECORD_SEC,
        "Active phase: speak, clap, or make broadband sound near the microphones.",
    )

    silence_rms, silence_peak, silence_clip, silence_dc = summarize_channels(silence)
    active_rms, active_peak, active_clip, active_dc = summarize_channels(active)
    classifications = classify_channels(silence_rms, active_rms)

    print("\nPer-channel results (using ch0..ch6 after the usual DOA channel order):")
    print(
        "Mic | Silence RMS (dBFS) | Active RMS (dBFS) | Active Peak (dBFS) | "
        "Gain vs silence | Relative vs median | Clip % | Status"
    )
    print("-" * 116)
    for i in range(active.shape[1]):
        gain_ratio, relative, status = classifications[i]
        print(
            f"{i:>3} | "
            f"{dbfs(silence_rms[i]):>17.1f} | "
            f"{dbfs(active_rms[i]):>16.1f} | "
            f"{dbfs(active_peak[i]):>18.1f} | "
            f"{gain_ratio:>15.2f} | "
            f"{relative:>18.2f} | "
            f"{100.0 * active_clip[i]:>6.2f} | "
            f"{status}"
        )

    print("\nInterpretation:")
    print("- 'ok' means the mic level looks broadly consistent with the others during the active phase.")
    print("- 'weak' means the channel responded, but much less than the median mic.")
    print("- 'not responding much' means the active sound barely rose above the silence floor.")
    print("- 'very low / dead?' means the channel stayed extremely small and may be disconnected or muted.")
    print("- 'much hotter than others' means the channel may have unusual gain, placement, or noise.")

    print("\nWhat to do:")
    print("1. First run the test with the room quiet, then make a clap or speak near the array.")
    print("2. If one mic looks dead or weak, repeat with the sound source close to that side of the array.")
    print("3. If all mics are similar and respond clearly above silence, the array is probably healthy.")
    print("4. If levels are all over the place, verify device mode, wiring, and whether the source location biased one side.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
