"""Per-rep report: the numbers of each rep, plus how exposed that rep is to the "plate hides the knee" error.

Usage (from the repository root, after extract_mediapipe.py and lift_reps.py):
  python src/metrics/rep_report.py <clip> --lift deadlift [--ignore 1] [--rom-tol 15] [--tempo-tol 0.35]
Needs outputs/<clip>/mediapipe_keypoints.npz and outputs/<clip>/<lift>_reps.csv.
If both outputs/<clip> and outputs/<clip>_rtm exist (and h36m_2d.npz), it also shows two model-side signals per rep.
Writes <lift>_rep_report.csv, <lift>_rep_report.md and <lift>_rep_report.png next to the input.

What each rep gets (all from the 2D angle curve, so side views only):
  status, bottom angle, descent / hold / ascent time, and the same "consistent with the rest of the set" check as
  hud_video.py. This is consistency, NOT a verdict on technique or safety.

The reliability part (deadlift only, because that is the lift I studied):
  The Fit3D controlled test (README, RESULTS.md section 11) drew a plate-sized disc over the true knee and measured how much
  the model's hip angle moved, split by posture of the lifter (hip angle < 100 deg: bent over, 100-140, >= 140: upright):
      RTMPose    +10.8 / +7.2 / +0.4 deg      MediaPipe    +15.8 / +14.9 / +0.7 deg
  For each rep I take the ascent (liftoff to back in the top zone), see what share of its frames fall in each posture bin,
  and weight those numbers. The result, "shift if knee covered", is the size of the error seen at that posture WHEN the knee
  is covered. It is not a detection: it does not say whether the plate covered the knee in this rep. I checked on my plate
  clip that every labelled hidden-knee frame was in the ascent (6 of 6), none at the bottom, so the bottom angle is
  less exposed than anything computed during the ascent (ascent time, angular speed).
  The two signals (RTMPose knee score, MediaPipe-RTMPose knee distance) are printed as numbers only. No threshold on them
  carried over between my two real clips (RESULTS.md section 9), so I do not turn them into a flag.

Limits: the shifts come from a drawn disc on 9 Fit3D subjects (deadlift), not from real plates; the posture bins are
applied to the clip's own angle curve, which is itself affected during the ascent; nothing here is validated as coaching.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from lift_reps import LIFTS, LM, angle, smooth        # noqa: E402
from hud_video import evaluate                         # noqa: E402

# Fit3D, drawn disc over the true knee: mean change of the 2D hip angle, deg (docs/fit3d_posture_output.txt, "full change").
EFFECT = {"rtmpose": (10.8, 7.2, 0.4), "mediapipe": (15.8, 14.9, 0.7)}
BINS = ("bent over (<100 deg)", "mid (100-140)", "upright (>=140)")
H36M_KNEE = {"left": 5, "right": 2}


def posture_shares(a):
    a = np.asarray(a, float)
    return np.array([(a < 100).mean(), ((a >= 100) & (a < 140)).mean(), (a >= 140).mean()])


def level(shift):
    if np.isnan(shift):
        return "n/a"
    return "HIGH" if shift >= 8 else "MODERATE" if shift >= 3 else "LOW"


def model_signals(clip, side):
    """RTMPose knee score and MediaPipe-vs-RTMPose knee distance per frame, if both runs exist; else None."""
    base = clip[:-4] if clip.endswith("_rtm") else clip
    try:
        from occlusion_signals import compute_signals
        sig, _, _ = compute_signals(base, side)
        score = -sig["low_conf"]
        return score, sig["disagree"]
    except Exception as e:                              # missing folder / file: just skip the signals
        print(f"(model-side signals skipped: {type(e).__name__}: {e})")
        return None


def main(clip, lift, ignore, rom_tol, tempo_tol):
    folder = Path("outputs") / clip
    cfg = LIFTS[lift]
    df = pd.read_csv(folder / f"{lift}_reps.csv")
    d = np.load(folder / "mediapipe_keypoints.npz")
    kp, fps = d["keypoints"], float(d["fps"])
    ev = evaluate(df, set(ignore), rom_tol, tempo_tol)

    names = cfg["triple"]
    vis = {s: np.nanmean(kp[:, [LM[s][n] for n in names], 2]) for s in LM}
    side = max(vis, key=vis.get)
    ang = smooth(angle(*[kp[:, LM[side][n], :2] for n in names]))
    model = "rtmpose" if "_rtm" in clip else "mediapipe"
    assessed = lift == "deadlift"
    sig = model_signals(clip, side) if assessed else None

    rows = []
    for r in df.itertuples():
        lo = int(round(r.liftoff_s * fps))
        hi = min(int(round((r.liftoff_s + r.ascent_s) * fps)), len(ang) - 1)
        share = posture_shares(ang[lo:hi + 1]) if hi > lo else np.full(3, np.nan)
        shift = float(share @ np.array(EFFECT[model])) if assessed else np.nan
        e = ev.iloc[r.Index]
        row = dict(rep=r.rep, status=e.status, bottom_deg=r.min_deg, d_bottom_deg=e.d_rom_deg,
                   ascent_s=r.ascent_s, d_ascent_pct=e.d_ascent_pct, hold_s=r.hold_s,
                   pct_bent=round(100 * share[0]) if assessed else np.nan, pct_mid=round(100 * share[1]) if assessed else np.nan,
                   pct_upright=round(100 * share[2]) if assessed else np.nan,
                   shift_if_knee_covered_deg=round(shift, 1) if assessed else np.nan,
                   ascent_exposure=level(shift))
        if sig is not None:
            score, dis = sig
            sl = slice(lo, min(hi + 1, len(score)))
            row["knee_score_ascent"] = round(float(np.nanmedian(score[sl])), 2)
            row["knee_dist_ascent_torso"] = round(float(np.nanmedian(dis[sl])), 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(folder / f"{lift}_rep_report.csv", index=False)

    # ---- markdown ----
    L = [f"# Rep report: {clip}, {lift}", "",
         f"Model: {model}. Side: {side}. {cfg['label']} from the 2D image (side view only). "
         f"{len(df)} reps found; excluded as setup: {sorted(ignore) or 'none'}.", "",
         "**Consistency, not technique.** `status` says whether a rep matches the rest of the set (bottom angle within "
         f"{rom_tol:.0f} deg of the median, ascent time within {tempo_tol * 100:.0f}%). It is not a verdict on form or safety.", ""]
    cols = ["Rep", "Status", "Bottom (deg)", "vs median", "Ascent (s)", "vs median"]
    if assessed:
        cols += ["Ascent posture (bent / mid / upright, %)", "Shift if knee covered (deg)", "Exposure"]
    if sig is not None:
        cols += ["Knee score", "Knee dist (torso)"]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in out.itertuples():
        c = [r.rep, r.status, f"{r.bottom_deg:.0f}", f"{r.d_bottom_deg:+.0f}", f"{r.ascent_s:.2f}", f"{r.d_ascent_pct:+.0f}%"]
        if assessed:
            c += [f"{r.pct_bent} / {r.pct_mid} / {r.pct_upright}", f"{r.shift_if_knee_covered_deg:.1f}", r.ascent_exposure]
        if sig is not None:
            c += [f"{r.knee_score_ascent:.2f}", f"{r.knee_dist_ascent_torso:.2f}"]
        L.append("| " + " | ".join(str(x) for x in c) + " |")
    L.append("")
    if assessed:
        work = out[~out.rep.isin(ignore)]
        counts = ", ".join(f"{k} {int((work.ascent_exposure == k).sum())}" for k in ("HIGH", "MODERATE", "LOW"))
        L += [f"Exposure of the {len(work)} work reps: {counts}. "
              + ("Every ascent starts bent over, so the column does not separate reps on this clip; it says the ascent-based numbers "
                 "of all of them carry the same possible error." if (work.ascent_exposure == "HIGH").all() else ""), ""]
        eff = EFFECT[model]
        L += ["## How to read the exposure columns", "",
              f"- **Shift if knee covered** is the average change of the hip angle that a plate-sized disc over the true knee caused in my "
              f"Fit3D test with {model} (+{eff[0]} deg bent over, +{eff[1]} mid, +{eff[2]} upright), weighted by how much of this rep's ascent "
              "was in each posture. It is the size of the error when the knee is covered, not a detection that it was covered in this rep.",
              "- The plate is at the floor next to the shin at the bottom of a deadlift, and on my plate clip all 6 labelled hidden-knee "
              "frames were in the ascent, so the bottom angle is less exposed than ascent time and anything else read off the ascent.",
              "- If the difference between two reps in an ascent-based number is not clearly larger than the shift, it cannot be told apart "
              "from the occlusion error.",
              "- Exposure buckets: HIGH is 8 deg or more, MODERATE 3 to 8, LOW under 3. They are only labels for the shift column.",
              "- How sure the shifts are: RTMPose bent over +10.8 [+8.4, +14.5] (347 frames); MediaPipe bent over +15.8 [-10.7, +36.1] "
              "(258 frames), so the MediaPipe numbers are rough. Real plate clip, RTMPose: hidden minus visible hip-angle error about +16 deg."]
        if sig is not None:
            L += ["- **Knee score** (RTMPose) and **Knee dist** (distance between the MediaPipe and RTMPose knee, in torso lengths) are shown "
                  "as raw medians over the ascent. I do not threshold them: on my real clips no cut-off carried over from one clip to the "
                  "other (RESULTS.md section 9), and the knee score was almost the same for hidden and visible knees on the plate clip.", ""]
    else:
        L += [f"Exposure to the hidden-knee error was only studied for the deadlift, so it is not assessed for the {lift}.", ""]
    L += ["## Limits", "",
          "The shifts come from a drawn disc on Fit3D deadlift subjects, not from real plates; posture is read from this clip's own angle "
          "curve, which the occlusion also affects; one camera angle; nothing here has been validated against a coach or a force plate.", ""]
    (folder / f"{lift}_rep_report.md").write_text("\n".join(L), encoding="utf-8")

    # ---- figure ----
    t = np.arange(len(ang)) / fps
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(t, ang, color="0.2", lw=1.2, label=cfg["label"])
    colors = {"HIGH": "#d95f02", "MODERATE": "#e6ab02", "LOW": "#1b9e77", "n/a": "0.7"}
    for r, o in zip(df.itertuples(), out.itertuples()):
        ax.axvspan(r.liftoff_s, r.liftoff_s + r.ascent_s, color=colors[o.ascent_exposure], alpha=0.35, lw=0)
        ax.annotate(str(r.rep), (r.bottom_time_s, r.min_deg), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    handles = [ax.lines[0]]
    if assessed:
        from matplotlib.patches import Patch
        handles += [Patch(color=v, alpha=0.35, label=f"ascent, exposure {k.lower()}") for k, v in colors.items() if k != "n/a"]
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (degrees)")
    ax.set_title(f"{clip}: {lift}, ascent shaded by exposure to the hidden-knee error ({model})", fontsize=10)
    ax.legend(handles=handles, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.tight_layout()
    fig.savefig(folder / f"{lift}_rep_report.png", dpi=150)

    print(out.to_string(index=False))
    print(f"\nSaved {lift}_rep_report.csv / .md / .png to {folder}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--lift", required=True, choices=list(LIFTS))
    ap.add_argument("--ignore", type=int, nargs="*", default=[], help="rep numbers to exclude (setup reps)")
    ap.add_argument("--rom-tol", type=float, default=15.0)
    ap.add_argument("--tempo-tol", type=float, default=0.35)
    a = ap.parse_args()
    main(a.clip, a.lift, a.ignore, a.rom_tol, a.tempo_tol)
