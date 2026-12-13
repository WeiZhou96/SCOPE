# SCOPE

Core code for the paper **"Correspondence as supervision and as measurement: sparse vetted day–night pairs for all-day object detection"** (Wei Zhou, Zhenwei Zhou, Jing Lu, Zhenyu Chen, Li Yang).

SCOPE trains an all-day object detector from real day and night images plus a small set of vetted day–night image pairs. The pairs are used in two ways: as object-level supervision during training, and as the basis of a paired evaluation score (PDC). The auxiliary structures are training-only, so the deployed detector is the unchanged base detector.

## What is in this repository

| Module | Content | Paper |
|---|---|---|
| `scope_core/scoc.py` | Selective cross-illumination object consistency: prediction-level term, feature-level InfoNCE term, validity-weighted aggregation | Sec. 4.3, Eqs. (14)–(20) |
| `scope_core/validity.py` | Pair validity `v = q_fid · q_obs`: content fidelity, night observability cues, min–max calibration | Sec. 4.4, Eqs. (22)–(24) |
| `scope_core/screening.py` | Image-level screening of candidate pairs: box-preservation test, night-likelihood test, pool selection, nested budgets | Sec. 6.1 |
| `scope_core/cpp.py` | Class–scale prototype propagation: provisional initialization, EMA refresh, pull/push loss | Sec. 4.5, Eqs. (26)–(31) |
| `scope_core/objective.py` | Overall objective; projection head and prototype memory kept outside the detector | Sec. 4.6, Eqs. (32)–(33) |
| `scope_core/trainer.py` | Three-stage training procedure, optimizer, learning-rate warm-up, weight EMA | Algorithm 1, Sec. 6.3 |
| `scope_core/pdc.py` | Paired Detection Consistency: score, its two factors, component statistics, robustness variants, decision-level flip rates | Sec. 5, Eqs. (34)–(35), Appendix C |
| `scope_core/interface.py` | The interface a detector has to expose | Sec. 4.2 |
| `scope_core/adapters/hf_rtdetr.py` | Adapter for RT-DETR as implemented in HuggingFace `transformers` | Sec. 6.3 |
| `scope_core/adapters/fake_detector.py` | A small DETR-shaped detector used by the tests | – |
| `configs/scope_rtdetr_r50.yaml` | Hyperparameters | Sec. 6.3 |
| `tests/` | Unit tests, an end-to-end smoke test and tests on the RT-DETR code path | – |

Not included: SurveillanceTPD and the files derived from it (generated night images, pair indices, screening decisions), which involve the privacy of recorded road users, and trained checkpoints. Dataset-specific loading code is not part of the core; batches are passed in the format described below.

## Installation

```
pip install -e .
pip install transformers pytest      # RT-DETR adapter and tests
```

Python 3.10 or later. The code was tested with PyTorch 2.7.1, torchvision 0.22.1, SciPy 1.15.3 and transformers 5.14.1. The RT-DETR adapter reads internals of the `transformers` implementation and may need adjusting for other versions.

## Tests

```
python -m pytest tests -q
```

The suite runs on synthetic tensors and randomly initialized detectors; no weights are downloaded. Two tests exercise mixed precision on a GPU and are skipped when no CUDA device is present.

## Data format

Images are float tensors `(B, 3, H, W)` in `[0, 1]`. Annotations are a list with one dict per image:

| Key | Type | Meaning |
|---|---|---|
| `labels` | `LongTensor (n,)` | class indices |
| `boxes` | `FloatTensor (n, 4)` | normalized `(cx, cy, w, h)` |
| `scale`, `area` or `orig_size` | optional | source of the COCO-style scale bin used by the prototypes; the first one present is used, otherwise the network input size |

The two views of a pair share one annotation list, so row `k` of the day view and of the night view is the same object. Every pair carries a stable identifier (`pair_ids`), under which its validity weights are stored after warm-up and looked up during joint training.

## Usage

```python
import torch

from scope_core import ScopeConfig, ScopeTrainer, evaluate_pdc
from scope_core.adapters.hf_rtdetr import build_hf_rtdetr
from scope_core.data import PairBatch, ThreeStreamBatch

cfg = ScopeConfig.from_yaml("configs/scope_rtdetr_r50.yaml")
adapter = build_hf_rtdetr(num_labels=3)        # pass pretrained=... to start from public weights
trainer = ScopeTrainer(adapter, cfg)           # amp=True enables mixed precision on a GPU


def annotations(num_images):
    boxes = torch.tensor([[0.30, 0.40, 0.20, 0.20], [0.70, 0.60, 0.10, 0.30]])
    return [{"labels": torch.tensor([0, 2]), "boxes": boxes.clone()} for _ in range(num_images)]


size = 320                                     # the paper trains at 640
pair_targets = annotations(1)
batch = ThreeStreamBatch(
    day_images=torch.rand(4, 3, size, size), day_targets=annotations(4),
    night_images=torch.rand(4, 3, size, size), night_targets=annotations(4),
    pair_day_images=torch.rand(1, 3, size, size), pair_night_images=torch.rand(1, 3, size, size),
    pair_targets=pair_targets, pair_ids=["pair-0001"],
)
pairs = [PairBatch(batch.pair_day_images, batch.pair_night_images, pair_targets, batch.pair_ids)]

trainer.warmup_step(batch)                     # Stage 1: detection loss on the four streams
trainer.initialize_prototypes(pairs)           # Stage 2: validity weights and provisional prototypes
logs = trainer.joint_step(batch)               # Stage 3: detection + SCOC + CPP

result = evaluate_pdc(trainer.deployed_detector(), pairs, cfg.pdc)
print(result.pdc, result.availability_joint, result.stability)
```

`ScopeTrainer.fit` chains the three stages over caller-supplied batch iterables; `scope_core.data.ThreeStreamSampler` draws indices at the 4:4:1 stream ratio. Stage 2 takes a `ValidityEstimator` (a self-supervised crop encoder plus an `ObservabilityCalibrator` fitted on a held-out calibration subset) or precomputed weights through `validity_fn`; without either, every paired object has weight one. `load_dinov2_vitb14_encoder` and `load_clip_night_scorer` wrap the public DINOv2 and CLIP weights for the validity and screening scores.

The trainer runs in a single process. Launching it on several GPUs (data sharding and gradient synchronization) is left to the training script.

To train another detector with SCOPE, implement `scope_core.interface.DetectorAdapter`: per stream batch it returns the last-layer class logits, boxes and object-query features, the Hungarian matches, and the detector's own detection loss.

## PDC on your own detector

`pdc_score` takes the matched day and night responses of the paired objects directly:

```python
import torch

from scope_core import pdc_score

logits_day, logits_night = torch.randn(50, 3), torch.randn(50, 3)      # (N, C) logits of the matched queries
boxes_day = torch.rand(50, 4) * 0.2 + 0.4                              # (N, 4) normalized (cx, cy, w, h)
boxes_night = boxes_day + 0.01 * torch.randn(50, 4)
result = pdc_score(logits_day, logits_night, boxes_day, boxes_night)
print(result.pdc, result.availability_joint, result.stability, result.component_means)
```

`evaluate_pdc` runs a detector adapter over held-out pairs and applies the same score; `PdcConfig` selects the component weights, the divergence, clipping, the objectness threshold and the matching rule of the robustness variants.

## Configurable details

The following settings are not fixed by the paper. The values below are the defaults of this code and can be changed in the configuration.

| Setting | Default |
|---|---|
| When the objectness rule of SCOC is evaluated (`scoc.objectness_gate`) | `online`: at every iteration; `warmup`: once after warm-up, folded into the stored weights |
| Under- and over-exposure thresholds of the observability cues | luminance below 0.10 and above 0.90 |
| Local contrast and gradient cues | Michelson contrast and mean Sobel magnitude on the 224×224 object crop |
| Minimum number of valid paired objects for a class–scale bin to get its own initial prototype | 5 |
| Ramp of the weight-EMA decay | `decay · (1 − exp(−updates / 2000))` |
| Epoch of the three-stream sampler | one pass over the real-day set; the shorter streams are cycled |
