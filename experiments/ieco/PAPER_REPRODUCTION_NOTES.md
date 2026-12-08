# Paper-aligned neural experiment

User direction: follow the UAVSig paper as closely as possible for all four
preprocessing versions. Source: `Drone_RF_Signal_Detection_and_Fingerprinting_UAVSig_Dataset_and_Deep_Learning_Approach.pdf`
in the repository root (six PDF pages; printed pages 431–436).

## Decisions established by the paper

- **Task:** jointly detect RF transmissions, localize them in time/frequency,
  and identify the individual physical drone. This is one-stage detection and
  fingerprinting, not identity classification on ground-truth crops.
- **Model:** reproduce the authors' custom fully convolutional YOLO-inspired
  residual network in Figure 1 (PDF p. 2 / printed p. 432). The adapted YOLO-Lite
  network is the paper's comparison baseline, not their proposed architecture.
- **Input:** full `(512,512,1)` spectrograms, one numeric channel. Hamming STFT
  length 512; linear squared-magnitude spectrogram normalized per image by
  min/max, equation (4). Each window spans about 5.2 ms.
- **Output:** `(15,15,c+5)` (PDF p. 3), hence `(15,15,9)` for four drones:
  four class scores, four box coordinates and one confidence per grid cell.
  Output activations are sigmoid. Preserve this output contract in all versions.
- **Architecture:** initial Conv2D(64,3×3), MaxPool(2×2), residual blocks with
  64/128/256/512 channels, Conv2D layers with 1024/2048 channels, two transposed
  convolutions with 2048 channels, and final Conv2D(9,2×2). Figure 1 gives
  batch normalization, LeakyReLU, skip connections, and stride information.
  Padding and residual-block stride details require explicit dimensional checks;
  do not substitute a modern off-the-shelf YOLO architecture silently.
- **Paper evaluation:** transmission detection precision/recall at IoU threshold
  0.5; drone classification accuracy **within correctly detected transmissions**
  (PDF p. 4, Section IV). Report these first for paper comparability. Add class-aware
  AP, per-drone metrics, confusion matrices, and end-to-end identity/detection
  metrics so conditional accuracy does not hide missed transmissions.
- **Capture split:** five captures per scenario for training, the sixth for test.
  The exact capture chosen is not stated. Our fixed replicate-05 test partition
  follows this structure and remains locked.

## Intentional experimental differences

The four versions remain original linear power, original dB, Gaussian-dB, and
CLAHE-linear. Only the original linear version directly follows equation (4).
The dB conversion and filters are the project's experimental changes; do not
apply an extra normalization that silently changes their frozen definitions.
All versions share the same architecture, labels, splits and training protocol.

Current raw data cover the single-drone scenarios. The closest paper comparison
is therefore its one-drone train / one-drone test case: Table II reports 97.2%
detection precision, 98.2% recall, and 81.6% conditional fingerprint accuracy.
These are reference results, not expected reproductions. The 90.9% result is
for two-drone training/testing and must not be used as the matching target.
Do not claim replication of multi-drone/controller experiments from this subset.

The 20-window-per-capture IECO cache was subsampled and required eligible
interior patches. For paper-aligned detection training, prepare the full
non-overlapping window set from the available raw captures and project all
transmission annotations to each window. Include legitimate empty windows;
do not select detector inputs using the proxy's eligible-crop rule. Reuse fixed
capture boundaries and preserve the locked test split.

For model/hyperparameter selection, hold out a development capture replicate.
Then, once settings and epoch budget are frozen, final paper-comparable fits
can use all five development captures per scenario and evaluate the sixth.
This creates additional retained models: account for both development and final
fits in compute/storage planning rather than silently treating all fits as 12.
Do not choose final-fit epochs or checkpoints using the locked test set.

## Details not resolved by the paper

The paper does not specify pretrained initialization, optimizer, learning rate,
batch size, number of epochs, seed policy, augmentation recipe, or a validation/
checkpoint-selection protocol. Author implementation should be checked if
available. Until then, these are unresolved implementation choices, not paper
facts. Training from scratch is a reasonable fallback if no author initialization
is available, but must be labeled as our choice.

Other unresolved details include exact padding/residual strides, LeakyReLU slope,
box encoding and cell assignment/collisions, confidence threshold and duplicate
suppression/matching procedure. Equation (5), visually inspected on PDF p. 3,
prints width/height and confidence residuals without the squares commonly used
in related objectives; do not silently replace it with a standard YOLO loss or
claim a guessed correction is the published implementation. Resolve/document
this before full training and validate loss behavior on small known examples.

Permanent retention of all weights, checkpoints and models remains mandatory.
No training jobs were submitted by this methodology update.
