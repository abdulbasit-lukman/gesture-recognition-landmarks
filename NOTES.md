# Design notes

## The one-sentence version
I trained small classical-ML classifiers to recognise five static hand
postures and five dynamic hand motions from landmark coordinates, and I
evaluated them two ways — a random split and an ordered-block holdout —
because the gap between those numbers is the honest part of the result.

## How this differs from my NSL alphabet project
My Nigerian Sign Language project recognises 25 static fingerspelling
handshapes. This one recognises common control gestures and, crucially,
*motion*: Stop/Left/Right/Up/Down are defined by how a fingertip moves
over 16 time steps, not by a single handshape. A static frame cannot
represent "swipe left" any more than it can represent the NSL letters J
and Z. Different vocabulary, different input, different failure modes.

## Why landmarks instead of images
A hand-tracking model (MediaPipe-style) turns a camera frame into 21
(x, y) points. Classifying those points instead of pixels makes the model
tiny, fast on CPU, and mostly invariant to background, clothing and
lighting. The cost: I inherit the detector's failures, and this project
only measures the classifier half of that pipeline.

## Why two evaluations
The dataset rows are sorted by class and neighbouring rows are nearly
identical — they look like consecutive video frames. If I split randomly,
near-copies of test frames sit in training and the score flatters me.
So I also hold out the *last* contiguous block of each class. That is
still not a new-person test — there are no subject IDs to split on — but
it removes the easiest form of leakage, and the dynamic models drop
2–3 macro-F1 points under it (Random Forest 0.9823 → 0.9587). The static
postures barely move (SVM 1.0000 → 0.9956) because five distinct postures
genuinely are easy to separate in landmark space.

## Why these features
- Static: raw coordinates already encode the posture. Fingertip distances
  and joint angles describe the same shape in rotation-friendlier terms
  (e.g. thumb-to-index distance is what makes "Ok"). The ablation showed
  they add nothing for the SVM here — raw coordinates also score 1.0000 —
  and I report that rather than pretending otherwise.
- Dynamic: raw positions depend on when in the 16 steps the motion
  happened. Step vectors, net displacement, path length and speed
  summaries describe the motion itself. They lift logistic regression
  from 0.9144 to 0.9454 macro-F1, though the SVM is marginally better on
  raw positions (0.9581 vs 0.9520). The Random Forest on engineered
  features is the best dynamic model overall.

## Why the Random Forest wins on motion
Direction classes are defined by thresholds and interactions ("moved far
left, little vertical drift, then stopped") that axis-aligned tree splits
capture well. A linear model must draw one boundary per class in feature
space, and an RBF SVM's smooth boundaries blur short or slow motions into
the wrong direction. On static postures the ordering flips: smooth
boundaries (SVM) are perfect and trees trail by a hair.

## Limitations to state before anyone asks
1. No subject/session IDs in the dataset — no new-person estimate exists.
   Every accuracy here is an upper bound.
2. Near-duplicate consecutive frames; the block holdout mitigates, not
   eliminates, session leakage.
3. Detector quality (lighting, skin tone, occlusion, handedness,
   mirroring) is untested; only (x, y), no depth.
4. Five postures + five motions is an interface-control vocabulary, not
   sign language and not a translator.
5. The dataset record does not document contributors, camera, or which
   hand was recorded, and its stated row counts differ by one from the
   downloaded files.

## Likely questions and short answers
- "100% accuracy — really?" — On a random split of five distinct
  postures with near-duplicate frames, yes, and that is exactly why I
  also report the ordered-block number and the missing-subject-ID caveat.
  Quote 0.9956 with the caveat, not 1.0000 without it.
- "Would it work on my hand, live?" — Untested. That needs subject IDs,
  a live detector in the loop, and left/right-hand handling.
- "Why not a CNN or LSTM?" — Landmarks + classical ML train in minutes on
  CPU and are enough at this vocabulary size. Sequence models earn their
  keep with longer, variable-length, two-handed gestures.
- "What is the next step?" — Collect or find data with recorded subject
  IDs, evaluate person-disjoint, then test the full camera → detector →
  classifier loop, including mirrored and left-hand input.
