# Rep report: deadlift with plates (clip deadlift_set2)

![ascents shaded by exposure](rep_report_deadlift_plates.png)

Model: mediapipe. Side: left. Hip angle from the 2D image (side view only). 7 reps found; excluded as setup: [1].

**Consistency, not technique.** `status` says whether a rep matches the rest of the set (bottom angle within 15 deg of the median, ascent time within 35%). It is not a verdict on form or safety.

| Rep | Status | Bottom (deg) | vs median | Ascent (s) | vs median | Ascent posture (bent / mid / upright, %) | Shift if knee covered (deg) | Exposure | Knee score | Knee dist (torso) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EXCL | 51 | -16 | 1.47 | +83% | 51 / 20 / 29 | 11.3 | HIGH | 0.62 | 0.09 |
| 2 | CLEAN | 57 | -10 | 0.84 | +4% | 50 / 19 / 31 | 11.0 | HIGH | 0.63 | 0.15 |
| 3 | CLEAN | 69 | +2 | 0.77 | -4% | 38 / 25 / 38 | 9.9 | HIGH | 0.67 | 0.10 |
| 4 | CLEAN | 64 | -2 | 0.67 | -17% | 52 / 19 / 29 | 11.3 | HIGH | 0.63 | 0.15 |
| 5 | CLEAN | 73 | +6 | 0.57 | -29% | 50 / 28 / 22 | 12.2 | HIGH | 0.61 | 0.21 |
| 6 | CLEAN | 70 | +4 | 0.97 | +20% | 40 / 13 / 47 | 8.6 | HIGH | 0.67 | 0.09 |
| 7 | CLEAN | 64 | -2 | 0.87 | +8% | 44 / 15 / 41 | 9.5 | HIGH | 0.68 | 0.07 |

Exposure of the 6 work reps: HIGH 6, MODERATE 0, LOW 0. Every ascent starts bent over, so the column does not separate reps on this clip; it says the ascent-based numbers of all of them carry the same possible error.

## How to read the exposure columns

- **Shift if knee covered** is the average change of the hip angle that a plate-sized disc over the true knee caused in my Fit3D test with mediapipe (+15.8 deg bent over, +14.9 mid, +0.7 upright), weighted by how much of this rep's ascent was in each posture. It is the size of the error when the knee is covered, not a detection that it was covered in this rep.
- The plate is at the floor next to the shin at the bottom of a deadlift, and on my plate clip all 6 labelled hidden-knee frames were in the ascent, so the bottom angle is less exposed than ascent time and anything else read off the ascent.
- If the difference between two reps in an ascent-based number is not clearly larger than the shift, it cannot be told apart from the occlusion error.
- Exposure buckets: HIGH is 8 deg or more, MODERATE 3 to 8, LOW under 3. They are only labels for the shift column.
- How sure the shifts are: RTMPose bent over +10.8 [+8.4, +14.5] (347 frames); MediaPipe bent over +15.8 [-10.7, +36.1] (258 frames), so the MediaPipe numbers are rough. Real plate clip, RTMPose: hidden minus visible hip-angle error about +16 deg.
- **Knee score** (RTMPose) and **Knee dist** (distance between the MediaPipe and RTMPose knee, in torso lengths) are shown as raw medians over the ascent. I do not threshold them: on my real clips no cut-off carried over from one clip to the other (RESULTS.md section 9), and the knee score was almost the same for hidden and visible knees on the plate clip.

## Limits

The shifts come from a drawn disc on Fit3D deadlift subjects, not from real plates; posture is read from this clip's own angle curve, which the occlusion also affects; one camera angle; nothing here has been validated against a coach or a force plate.
