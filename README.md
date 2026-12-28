# Hand Gesture Recognition from Landmarks — Static Postures and Dynamic Motion

**Question:** How well can lightweight classical-ML models recognise everyday
hand gestures from landmarks alone — both static postures held in one frame
and dynamic motions traced over time — and how much do the scores change
when the test set is not interleaved with near-duplicate training frames?

I built this as a companion to my
[Nigerian Sign Language alphabet project](https://github.com/abdulbasit-lukman/nigerian-sign-language-recognition),
which covers static fingerspelling. This project is deliberately different:
common control gestures (open/close/pointer/OK/thumbs-up style postures and
stop/left/right/up/down motions) of the kind used for hands-free interface
control, including the motion gestures a single frame cannot represent.

## Headline results

Best model per task chosen by validation macro-F1 on the random split.
Full numbers in [`results/metrics.json`](results/metrics.json).

### Static postures — Open, Close, Pointer, Ok, Nice (test n = 2,255)

| Model | Random-split test macro-F1 | Ordered-block test macro-F1 |
|---|---|---|
| Logistic Regression | 0.9987 | 0.9925 |
| **SVM (RBF)** | **1.0000** | 0.9956 |
| Random Forest | 0.9996 | 0.9960 |

### Dynamic motions — Stop, Left, Right, Up, Down (test n = 2,250)

| Model | Random-split test macro-F1 | Ordered-block test macro-F1 |
|---|---|---|
| Logistic Regression | 0.9454 | 0.9433 |
| SVM (RBF) | 0.9520 | 0.9349 |
| **Random Forest** | **0.9823** | 0.9587 |

**Reading these numbers honestly:** a perfect static score does not mean
the problem is solved. Five very distinct postures, recorded as many
similar frames, are easy to separate, and the dataset has **no subject or
session IDs**, so I cannot test on a new person (see Limitations). The
ordered-block holdout — the last 15% of each class in file order, instead
of random rows — is my stricter check: static scores barely move
(1.0000 → 0.9956 for the SVM), while dynamic scores drop by about
2–3 points (Random Forest 0.9823 → 0.9587), which is the size of the
near-duplicate-frame effect I can measure with the metadata available.
Neither number estimates performance on a new user, a new camera, or a
landmark detector running live.

![Split comparison](figures/split_comparison.svg)
![Confusion matrices](figures/confusion_matrices.svg)
![Per-class F1](figures/per_class_f1.svg)
![Example landmarks and trajectories](figures/landmark_examples.svg)
![Class balance](figures/class_balance.svg)

Hardest dynamic classes for the Random Forest were **Down** (F1 0.9743)
and **Up** (0.9772); **Stop** was perfect (1.0000), which makes sense —
a near-stationary fingertip is unlike any directed motion. Up/Down and
Left/Right confusions are the expected failure mode when a motion is
short, slow, or starts mid-gesture.

## Dataset

- **Source:** Vera Morales & Perafan Ledezma (2026), *Hand Gesture
  Recognition Dataset: Static & Dynamic Landmarks*, Zenodo,
  **CC BY 4.0**, DOI [10.5281/zenodo.20032888](https://doi.org/10.5281/zenodo.20032888).
  I use the data under that licence with attribution; raw data is not
  redistributed here (`data/` is gitignored) and `train.py` downloads the
  3.2 MB archive from Zenodo and checks its md5.
- **Static:** 15,029 rows. Each row is 21 hand landmarks × (x, y) from one
  frame (42 values), wrist-centred and scale-normalised, coordinates in
  [-1, 1]. Five classes, roughly 3,000 rows each: Open (3,000),
  Close (3,026), Pointer (2,974), Ok (2,997), Nice (3,032).
- **Dynamic:** 15,000 rows. Each row is 16 (x, y) fingertip positions over
  time (32 values), relative to the first position. Five classes:
  Stop (2,962), Left (3,001), Right (3,014), Up (2,961), Down (3,062).
- **What the release does not say:** how many people contributed, how many
  sessions, or what camera/detector settings were used. Rows are sorted by
  class and neighbouring rows are very similar, consistent with consecutive
  captured frames. The record's stated row counts (15,028 static / 14,999
  dynamic) differ by one from the files as downloaded (15,029 / 15,000);
  I report the files I actually trained on.

## Method

1. **Features.** Static: 42 raw coordinates + 10 pairwise fingertip
   distances + 10 finger-joint angles = 62. Dynamic: 32 raw positions +
   30 step-to-step displacement vectors + 9 trajectory summaries (net
   displacement, path length, speed statistics, bounding-box size) = 71.
   The summaries describe the motion without depending on exactly which
   frame it happened in.
2. **Models compared** per task: Logistic Regression, SVM (RBF, C=10),
   Random Forest (200 trees), all with standardised features where
   applicable. Best model chosen by validation macro-F1.
3. **Two evaluations, both 70/15/15 train/val/test (seed 42):**
   a stratified random split, and an ordered-block holdout (first 70% of
   each class block trains, next 15% validates, last 15% tests). The
   second exists because random rows from consecutive frames leak
   near-duplicates into the test set.
4. **Raw-coordinate ablation** (random split, Logistic Regression and SVM
   on un-engineered values): static SVM also reaches 1.0000, so my extra
   features add nothing there; dynamic Logistic Regression improves from
   0.9144 (raw) to 0.9454 (engineered), while dynamic SVM is slightly
   better raw (0.9581) than engineered (0.9520). I kept the engineered
   features because they help the linear model and the best dynamic model
   overall is the Random Forest on engineered features — but the ablation
   is reported so that choice can be judged.

## Demo

```bash
python train.py            # trains, writes metrics/figures, saves models
python predict.py --task static  --values "0,0,-0.21,-0.08,..."  # 42 values
python predict.py --task dynamic --values "0,0,0.01,0,..."       # 32 values
python predict.py --task static  --file landmarks.csv            # one CSV row
```

Static values are 21 (x, y) landmarks, wrist first, wrist-centred and
scale-normalised as in the training data. Dynamic values are 16 (x, y)
fingertip positions relative to the first position. The trained model file
is gitignored, so run `train.py` first.

## Limitations — read before quoting the accuracy

- **No subject or session IDs.** I cannot do a person-disjoint split, so
  every score here is an upper bound for a new user. If most rows come
  from one or two people — which the release neither confirms nor denies —
  real-world performance on someone else's hand will be lower, possibly
  much lower for the dynamic task.
- **Near-duplicate frames.** Rows appear to be consecutive captures.
  The ordered-block holdout reduces interleaving but the test block may
  still come from the same session and person as training.
- **Landmarks in, landmarks out.** This evaluates the classifier, not the
  landmark detector. Lighting, skin tone, occlusion, camera angle and
  detector failures will all degrade a live system in ways this
  evaluation does not measure. Only (x, y) is provided; depth (z) was
  discarded by the dataset creators.
- **Five + five gestures is a control vocabulary, not a language.** These
  are interface commands. Nothing here recognises sign language, and the
  static "Nice"/"Ok" postures should not be confused with signs.
- **Handedness and mirroring are untested.** A left hand, or a mirrored
  selfie camera, flips Left/Right and changes posture geometry; the
  release does not document which hand was recorded.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py --smoke   # 1,500 rows/task, verifies the pipeline
.venv/bin/python train.py           # full run; downloads data from Zenodo
```

CPU-only; the full run trains 16 model fits across both tasks, both
splits and the ablation, and regenerates every figure and
`results/metrics.json`.

## Key takeaways

- Static posture classification from landmarks is saturated at this scale:
  even logistic regression is at 0.9987. The interesting problem is
  motion, where trajectory features and a Random Forest (0.9823) clearly
  beat linear models.
- Evaluation design matters more than the last point of accuracy: the
  ordered-block holdout costs the dynamic models 2–3 macro-F1 points,
  and a subject-disjoint split — impossible here — would likely cost more.
  Reporting both numbers is more credible than reporting the bigger one.
- Feature engineering should be ablated, not assumed: it helped dynamic
  logistic regression by 3 points, did nothing for the static SVM, and
  slightly hurt the dynamic SVM.

Design notes: [`NOTES.md`](NOTES.md).

## References

- Vera Morales, Y. E. & Perafan Ledezma, J. C. (2026). *Hand Gesture
  Recognition Dataset: Static & Dynamic Landmarks*. Zenodo.
  doi:10.5281/zenodo.20032888 (CC BY 4.0).
- Lugaresi et al. (2019). MediaPipe: A Framework for Building Perception
  Pipelines. arXiv:1906.08172 — the 21-landmark hand topology used here.
