import threading
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from psychopy import visual, core, event

from meyelens import Camera, Meye, MeyeReader, MeyeRecorder


# ============================================================
# Optokinetic nystagmus (OKN) with Meye
# ============================================================
#
# A full-screen drifting sine grating evokes optokinetic nystagmus:
# slow eye movements following the grating (slow phases) alternating with
# quick resets in the opposite direction (fast phases).
#
# The script records MEYELens pupil features while the grating drifts left
# and right at several speeds, then measures for each block:
#   - slow-phase velocity (SPV)
#   - number and rate of nystagmus beats
#   - direction of the slow phase relative to the grating
#   - left/right asymmetry
#   - optokinetic after-nystagmus (OKAN) in the dark after each block

CAMERA_INDEX = 0
OUTPUT_FILENAME = "okn_meyept_test"  # default path: Documents/meyeDATA/


# ============================================================
# Screen setup
# ============================================================

# Used to convert degrees of visual angle into screen pixels.
# The closer the viewer, the larger the field and the stronger the OKN.
SCREEN_INDEX = 0
SCREEN_WIDTH_CM = 60.0
VIEW_DISTANCE_CM = 40.0


# ============================================================
# Stimulus parameters
# ============================================================

SF_CPD = 0.15      # spatial frequency, cycles per degree
CONTRAST = 1.0

# (speed in deg/s, direction): +1 = rightward, -1 = leftward.
# Directions alternate so that adaptation does not build up in one direction.
BLOCKS = [
    (10, +1), (10, -1),
    (20, -1), (20, +1),
    (40, +1), (40, -1),
]

BASELINE_SEC = 10.0  # dark screen before the first block
STIM_SEC = 20.0      # drifting grating
DARK_SEC = 15.0      # dark screen after each grating (OKAN and rest)


# ============================================================
# Analysis parameters
# ============================================================

MAX_GAP_SEC = 0.25    # blinks shorter than this are interpolated
FAST_K = 3.0          # fast-phase threshold, in robust standard deviations
MIN_THR_PX_S = 20.0   # minimum fast-phase threshold
MIN_RUN = 4           # minimum samples in a slow phase to fit its velocity
MIN_BEAT_PX = 4.0     # minimum fast-phase amplitude to count as a beat
MIN_SPV_PX_S = 5.0    # grating blocks below this, or without beats, = no OKN
OKAN_SEC = 5.0        # OKAN is measured in the first seconds of darkness

PHASE_NAMES = {0: "baseline", 1: "grating", 2: "dark (OKAN)"}


# ============================================================
# Background recording
# ============================================================

class RecorderThread(threading.Thread):
    """
    Save MEYELens frames continuously in the background.

    Camera acquisition and inference take about 30 ms per frame. Running them
    in the drawing loop would update the grating only ~30 times per second and
    make its motion jerky. Here the main thread redraws the grating at every
    screen refresh, and this thread records at the camera rate.

    The main thread describes what is on screen in `state`. Each saved frame
    receives the state that was current when its acquisition started.
    """

    def __init__(self, recorder):
        super().__init__(daemon=True)
        self.recorder = recorder
        self.state = {"block": 0, "phase": 0, "velocity": 0.0}
        self.onset = threading.Event()
        self.stopping = threading.Event()
        self.error = None

    def run(self):
        try:
            while not self.stopping.is_set():
                state = self.state
                onset = state["phase"] == 1 and self.onset.is_set()
                if onset:
                    self.onset.clear()

                self.recorder.save_frame(
                    trg1=int(onset),                                     # block onset pulse
                    trg2=state["block"],                                 # block number
                    trg3=state["velocity"] if state["phase"] == 1 else 0,  # grating velocity
                    trg4=state["phase"],                                 # 0 baseline, 1 grating, 2 dark
                )
        except Exception as exc:
            self.error = exc

    def stop(self):
        self.stopping.set()
        self.join(timeout=5)


def run_phase(win, rec, duration, block, phase, grating=None, velocity=0.0):
    """
    Show the grating (or a dark screen) for `duration` seconds,
    redrawing at every screen refresh.
    """

    clock = None

    while clock is None or clock.getTime() < duration:
        if rec.error is not None:
            raise rec.error
        if "escape" in event.getKeys(["escape"]):
            raise KeyboardInterrupt

        if grating is not None:
            t = 0.0 if clock is None else clock.getTime()
            # Increasing the phase moves a PsychoPy grating rightward.
            grating.phase = velocity * SF_CPD * t
            grating.draw()

        win.flip()

        if clock is None:
            # The first frame of this phase is on screen: start the timer
            # and tell the recorder what is being shown.
            clock = core.Clock()
            rec.state = {"block": block, "phase": phase, "velocity": velocity}
            if phase == 1:
                rec.onset.set()


# ============================================================
# Analysis
# ============================================================

def load_trace(path):
    """
    Load the recording and prepare the horizontal pupil trace.
    """

    df = MeyeReader(path).data

    t = df["t_frame"].to_numpy(float)
    x = df["pupil_x"].to_numpy(float)
    y = df["pupil_y"].to_numpy(float)
    area = df["pupil_area"].to_numpy(float)

    valid = np.isfinite(x) & np.isfinite(y) & (area > 0)

    # The camera can return the same image twice in a row. These repeated
    # frames would create artificial zero-velocity samples, so they are removed.
    repeated = np.zeros(len(df), dtype=bool)
    repeated[1:] = valid[1:] & (x[1:] == x[:-1]) & (y[1:] == y[:-1]) & (area[1:] == area[:-1])

    trace = pd.DataFrame({
        "t": t,
        "x": np.where(valid, x, np.nan),
        "y": np.where(valid, y, np.nan),
        "block": df["trg2"].to_numpy(int),
        "velocity": df["trg3"].to_numpy(float),
        "phase": df["trg4"].to_numpy(int),
    })[~repeated].reset_index(drop=True)

    # Sampling rate from frame timestamps.
    fs = 1.0 / np.median(np.diff(trace["t"]))

    # Interpolate short gaps (blinks), smooth with a 3-sample median filter
    # (it keeps fast phases sharp), and compute velocity.
    limit = max(1, int(round(MAX_GAP_SEC * fs)))
    for axis in ("x", "y"):
        pos = trace[axis].interpolate(limit=limit, limit_area="inside")
        pos = pos.rolling(3, center=True, min_periods=1).median().where(pos.notna())
        trace[f"{axis}_s"] = pos

        vel = np.full(len(pos), np.nan)
        vel[:-1] = np.diff(pos.to_numpy()) / np.diff(trace["t"].to_numpy())
        trace[f"v{axis}"] = vel

    print(f"Frames: {len(df)} | repeated frames removed: {int(repeated.sum())} | "
          f"missing pupil: {int((~valid).sum())} | sampling rate: {fs:.1f} Hz")

    return trace


def analyze_segment(seg, duration):
    """
    Find fast phases, then measure slow-phase velocity and beats.
    """

    v = seg["vx"].to_numpy()
    ok = np.isfinite(v)
    result = {"spv_x": np.nan, "spv_y": np.nan, "beats": 0, "beat_hz": np.nan}
    fast = np.zeros(len(v), dtype=bool)

    if ok.sum() < 10:
        return result, fast

    # Fast phases: samples far from the slow-phase velocity. The estimate is
    # repeated without the fast samples, so frequent beats do not inflate it.
    for _ in range(5):
        slow = ok & ~fast
        center = np.median(v[slow])
        spread = 1.4826 * np.median(np.abs(v[slow] - center))
        threshold = max(FAST_K * spread, MIN_THR_PX_S)
        new_fast = ok & (np.abs(v - center) > threshold)
        if np.array_equal(new_fast, fast):
            break
        fast = new_fast

    slow = ok & ~fast

    # Slow-phase velocity: slope of the position over each slow phase.
    # Fitting a line works even when the eye moves less than one pixel per frame.
    t = seg["t"].to_numpy()
    slopes = {"x": [], "y": []}
    edges = np.flatnonzero(np.diff(np.r_[0, slow.astype(int), 0]))

    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start < MIN_RUN:
            continue
        for axis in ("x", "y"):
            pos = seg[f"{axis}_s"].to_numpy()[start:stop + 1]
            good = np.isfinite(pos)
            if good.sum() >= MIN_RUN:
                slopes[axis].append(np.polyfit(t[start:stop + 1][good], pos[good], 1)[0])

    if slopes["x"]:
        result["spv_x"] = np.median(slopes["x"])
    if slopes["y"]:
        result["spv_y"] = np.median(slopes["y"])

    # Beats: fast phases moving opposite to the slow phase, with a real amplitude.
    opposite = fast & (np.sign(v) == -np.sign(result["spv_x"]))
    x_s = seg["x_s"].to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, opposite.astype(int), 0]))

    for start, stop in zip(edges[::2], edges[1::2]):
        if stop < len(x_s) and abs(x_s[stop] - x_s[start]) >= MIN_BEAT_PX:
            result["beats"] += 1

    result["beat_hz"] = result["beats"] / duration if duration > 0 else np.nan

    return result, fast


def analyze_okn(path):
    """
    Measure OKN in each block, print a summary, and plot the results.
    """

    path = Path(path)
    trace = load_trace(path)
    trace["fast"] = False

    # Grating velocity of each block, also used to label its dark period.
    block_velocity = trace[trace["phase"] == 1].groupby("block")["velocity"].first()

    rows = []
    for (block, phase), seg in trace.groupby(["block", "phase"], sort=False):
        if phase == 2:
            seg = seg[seg["t"] <= seg["t"].iloc[0] + OKAN_SEC]

        duration = seg["t"].iloc[-1] - seg["t"].iloc[0]
        result, fast = analyze_segment(seg, duration)
        trace.loc[seg.index, "fast"] = fast

        rows.append({
            "block": block,
            "phase": PHASE_NAMES[phase],
            "grating_deg_s": float(block_velocity.get(block, 0.0)),
            "duration_s": round(duration, 1),
            "spv_x_px_s": result["spv_x"],
            "spv_y_px_s": result["spv_y"],
            "beats": result["beats"],
            "beat_hz": result["beat_hz"],
        })

    summary = pd.DataFrame(rows)

    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ------------------------------------------------------------
    # Direction and asymmetry
    # ------------------------------------------------------------

    grating = summary[(summary["phase"] == "grating") & summary["spv_x_px_s"].notna()]
    responding = grating[(grating["spv_x_px_s"].abs() >= MIN_SPV_PX_S) & (grating["beats"] > 0)]

    if len(responding) < len(grating):
        missing = grating.drop(responding.index)["block"].tolist()
        print(f"\nNo OKN in block(s): {missing}")

    if len(responding):
        relation = np.sign(responding["spv_x_px_s"]) * np.sign(responding["grating_deg_s"])

        if (relation == relation.iloc[0]).all():
            # The camera image can be mirrored relative to the screen.
            mirror = "same as the screen" if relation.iloc[0] > 0 else "mirrored"
            print(f"\nSlow phase follows the grating in all {len(responding)} responding blocks "
                  f"(camera x axis: {mirror}).")
        else:
            print("\nSlow-phase direction is inconsistent across blocks: check the recording.")

        mean_spv = responding.groupby(responding["grating_deg_s"].abs())["spv_x_px_s"] \
            .apply(lambda s: s.abs().mean())
        print("Mean |SPV| by speed: "
              + ", ".join(f"{s:g} deg/s = {v:.1f} px/s" for s, v in mean_spv.items()))

        for speed, group in responding.groupby(responding["grating_deg_s"].abs()):
            left = group[group["grating_deg_s"] < 0]["spv_x_px_s"].abs().mean()
            right = group[group["grating_deg_s"] > 0]["spv_x_px_s"].abs().mean()
            if np.isfinite(left) and np.isfinite(right):
                print(f"Asymmetry (L-R)/(L+R) at {speed:g} deg/s: {(left - right) / (left + right):+.2f}")

    summary.to_csv(path.with_name(path.stem + "_okn_summary.csv"), index=False)

    # ------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [2, 2, 1.6]})
    ax_pos, ax_vel, ax_spv = axes
    t = trace["t"]

    # Shade grating blocks: red = rightward, blue = leftward.
    for block, seg in trace[trace["phase"] == 1].groupby("block"):
        velocity = seg["velocity"].iloc[0]
        color = "tab:red" if velocity > 0 else "tab:blue"
        for ax in (ax_pos, ax_vel):
            ax.axvspan(seg["t"].iloc[0], seg["t"].iloc[-1], color=color, alpha=0.05 + 0.004 * abs(velocity))
        ax_pos.text(seg["t"].mean(), 1.0, f"{'→' if velocity > 0 else '←'} {abs(velocity):g}°/s",
                    transform=ax_pos.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)

    fast = trace["fast"]

    ax_pos.plot(t, trace["x"], color="0.75", lw=0.8, label="raw")
    ax_pos.plot(t, trace["x_s"], color="black", lw=0.8, label="cleaned")
    ax_pos.plot(t[fast], trace["x_s"][fast], ".", color="tab:orange", ms=3, label="fast phase")
    ax_pos.set_ylabel("Pupil x (px)")
    ax_pos.set_title("Optokinetic nystagmus", pad=18)
    ax_pos.legend(loc="lower right", fontsize=8)

    ax_vel.plot(t, trace["vx"], color="black", lw=0.6)
    ax_vel.plot(t[fast], trace["vx"][fast], ".", color="tab:orange", ms=3)
    ax_vel.axhline(0, color="0.5", lw=0.5)
    limit = np.nanpercentile(np.abs(trace["vx"]), 99)
    ax_vel.set_ylim(-1.2 * limit, 1.2 * limit)
    ax_vel.set_ylabel("Horizontal velocity (px/s)")
    ax_vel.set_xlabel("Time (s)")

    for phase, marker, fill in (("grating", "o", "black"), ("dark (OKAN)", "s", "none")):
        s = summary[(summary["phase"] == phase) & (summary["block"] > 0)]
        ax_spv.scatter(s["grating_deg_s"], s["spv_x_px_s"], marker=marker, s=50,
                       facecolors=fill, edgecolors="black", label=phase)
    ax_spv.axhline(0, color="0.5", lw=0.5)
    ax_spv.axvline(0, color="0.5", lw=0.5)
    ax_spv.set_xlabel("Grating velocity (deg/s, + = rightward)")
    ax_spv.set_ylabel("Slow-phase velocity (px/s)")
    ax_spv.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path.with_name(path.stem + "_okn.png"), dpi=150)
    plt.show()

    return summary


# ============================================================
# Create model and camera
# ============================================================

meye = Meye()

with Camera(camera_index=CAMERA_INDEX) as cam:
    # Select the eye region. Select the ROI with the mouse then confirm with 's'.
    cam.select_roi(window_name="Select eye ROI")

    # Preview segmentation before recording.
    # Use this to tune pupil/eye thresholds.
    # Press q or ESC to exit preview.
    meye.preview(cam)

    # ------------------------------------------------------------
    # Create PsychoPy stimuli
    # ------------------------------------------------------------

    win = visual.Window(
        fullscr=True,
        screen=SCREEN_INDEX,
        units="pix",
        color="black",
    )
    win.mouseVisible = False

    # Pixels per degree of visual angle at the screen center.
    px_per_deg = (win.size[0] / SCREEN_WIDTH_CM) * VIEW_DISTANCE_CM * np.tan(np.radians(1.0))
    field_deg = np.degrees(2 * np.arctan(SCREEN_WIDTH_CM / 2 / VIEW_DISTANCE_CM))

    # Full-screen sine grating with vertical bars (horizontal motion).
    # No fixation point: fixating a point would suppress the OKN.
    grating = visual.GratingStim(
        win,
        tex="sin",
        units="pix",
        size=win.size,
        sf=SF_CPD / px_per_deg,  # cycles per pixel
        contrast=CONTRAST,
        ori=0,
    )

    instructions = visual.TextStim(
        win,
        text=(
            "Look at the centre of the screen and keep your gaze relaxed.\n\n"
            "Do NOT follow single stripes. Keep your head still.\n\n"
            "Press SPACE to start, ESC to stop at any time."
        ),
        height=28,
        wrapWidth=win.size[0] * 0.7,
        color="white",
    )

    # ------------------------------------------------------------
    # Create recorder
    # ------------------------------------------------------------

    recorder = MeyeRecorder(
        cam=cam,
        meye=meye,
        filename=OUTPUT_FILENAME,
        path_to_file=None,      # default output folder
        show_preview=False,     # must be False: the recorder runs in a background thread
    )

    rec = RecorderThread(recorder)
    saved_path = None

    try:
        instructions.draw()
        win.flip()
        if "escape" in event.waitKeys(keyList=["space", "escape"]):
            raise KeyboardInterrupt

        recorder.start(
            metadata={
                "experiment": "optokinetic_nystagmus",
                "screen_width_cm": SCREEN_WIDTH_CM,
                "view_distance_cm": VIEW_DISTANCE_CM,
                "field_deg": round(field_deg, 1),
                "px_per_deg": round(px_per_deg, 2),
                "sf_cpd": SF_CPD,
                "contrast": CONTRAST,
                "blocks": BLOCKS,
                "baseline_sec": BASELINE_SEC,
                "stim_sec": STIM_SEC,
                "dark_sec": DARK_SEC,
                "trg1": "block onset pulse",
                "trg2": "block number, 0 = baseline",
                "trg3": "grating velocity deg/s, + = rightward",
                "trg4": "phase: 0 baseline, 1 grating, 2 dark",
            }
        )

        saved_path = Path(recorder.writer.path)
        print(f"Stimulus field: {field_deg:.0f} deg wide")

        rec.start()

        # --------------------------------------------------------
        # Initial baseline: dark screen, no fixation point
        # --------------------------------------------------------

        print(f"Baseline (dark): {BASELINE_SEC} s")
        run_phase(win, rec, BASELINE_SEC, block=0, phase=0)

        # --------------------------------------------------------
        # Grating blocks, each followed by darkness
        # --------------------------------------------------------

        for block, (speed, direction) in enumerate(BLOCKS, start=1):
            velocity = speed * direction
            print(f"Block {block}/{len(BLOCKS)}: {speed} deg/s {'right' if direction > 0 else 'left'}")

            run_phase(win, rec, STIM_SEC, block=block, phase=1, grating=grating, velocity=velocity)
            run_phase(win, rec, DARK_SEC, block=block, phase=2)

    except KeyboardInterrupt:
        print("Experiment interrupted.")

    finally:
        # Always stop the background recorder and close the PsychoPy window safely.
        if rec.is_alive():
            rec.stop()
        recorder.stop()
        win.close()

    # Analyze the recording after the experiment.
    if saved_path is not None and saved_path.exists():
        print(f"Data saved to: {saved_path}")
        summary = analyze_okn(saved_path)

    # Close camera and writer resources.
    recorder.close_all()
