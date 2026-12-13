"""Hyper-parameters of SCOPE, with the paper section, equation or table that states each value.

Fields marked "implementation detail (not stated in the paper)" are values the paper does not give;
their defaults are the choices of this code.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProjectionConfig:
    in_dim: int = 256        # D_z. RT-DETR-R50 decoder width (public default); implementation detail (not stated in the paper).
    hidden_dim: int = 512    # D_h, Sec. 6.3
    out_dim: int = 256       # D, Sec. 6.3
    bias: bool = False       # Eq. (13): g(z) = W2 ReLU(W1 z), no bias written.


@dataclass
class ScocConfig:
    lambda_b: float = 2.0    # Sec. 6.3
    lambda_g: float = 0.5    # Sec. 6.3
    lambda_s: float = 0.5    # Sec. 6.3
    alpha: float = 1.0       # Sec. 6.3, weight of the feature-level term in Eq. (19)
    tau: float = 0.1         # Sec. 6.3, InfoNCE temperature
    tau_obj: float = 0.05    # Sec. 6.3, objectness threshold (Sec. 4.3.1)
    normalize: str = "count"         # Sec. 4.3.3: divide by |O_p|; "validity" = self-normalised by sum(v)
    objectness_gate: str = "online"  # when the objectness rule of Sec. 4.3.1 is evaluated: "online" (every iteration) | "warmup" (once, stored) | "off"
    infonce_symmetric: bool = False  # implementation detail (not stated in the paper): Eq. (18) is day->night only
    use_pred: bool = True            # ablation switches (Table 10)
    use_feat: bool = True


@dataclass
class ValidityConfig:
    tau_geom: float = 0.7                                   # Sec. 4.4
    b: tuple = (1.0, 1.0, 1.0, 1.5, 1.5)                    # Sec. 4.4, b_1..b_5
    gate: str = "product"                                   # Eq. (22); "none" | "fid" | "obs" | "product" (Table 11, Block A)
    crop_size: int = 224                                    # Sec. 4.4, RoI-aligned 224x224 crops
    under_exposure_threshold: float = 0.10                  # implementation detail (not stated in the paper)
    over_exposure_threshold: float = 0.90                   # implementation detail (not stated in the paper)
    normalize_cues: tuple = (True, True, True, True, True)  # Sec. 4.4 "cues are min-max normalized" (which ones: not stated in the paper)
    hard_threshold: float | None = None                     # Sec. 6.9.3 ablation: hard v >= 0.5 filter


@dataclass
class CppConfig:
    num_classes: int = 3      # vehicle / person / non-motor rider, Sec. 6.1.1
    num_scales: int = 3       # small / medium / large, Sec. 4.5
    momentum: float = 0.99    # m, Sec. 4.5 / Sec. 6.3
    delta: float = 0.5        # push margin, Sec. 6.3
    beta: float = 0.3         # push weight, Sec. 6.3
    t_freeze: int = 500       # Sec. 6.3
    init_eps: float = 1e-6    # epsilon of Eq. (27); value is an implementation detail (not stated in the paper)
    sparse_min_count: int = 5 # implementation detail (not stated in the paper): a bin with fewer valid paired objects is "sparse" (Sec. 4.5)


@dataclass
class ObjectiveConfig:
    lambda1: float = 0.5      # Sec. 4.6
    lambda2: float = 0.05     # Sec. 4.6


@dataclass
class ScheduleConfig:
    warmup_epochs: int = 20                 # E_1, Sec. 6.3
    joint_epochs: int = 40                  # E_2, Sec. 6.3
    stream_ratio: tuple = (4, 4, 1)         # |B_rd| : |B_rn| : |B_p|, Sec. 6.3 (the "1" counts pairs)
    num_gpus: int = 8                       # Sec. 6.3
    image_size: int = 640                   # Sec. 6.3
    lr: float = 1e-4                        # Sec. 6.3
    lr_backbone: float = 1e-5               # Sec. 6.3
    weight_decay: float = 1e-4              # Sec. 6.3
    lr_warmup_iters: int = 2000             # Sec. 6.3, linear warm-up then constant
    grad_clip_norm: float = 0.1             # Sec. 6.3
    weight_ema_decay: float = 0.9999        # Sec. 6.3
    weight_ema_warmups: int = 2000          # implementation detail (not stated in the paper): ramp of the public RT-DETR ModelEMA
    mixed_precision: bool = True            # Sec. 6.3
    seeds: tuple = (0, 1, 2)                # Sec. 6.3
    num_queries: int = 300                  # Q, Sec. 6.3


@dataclass
class PdcConfig:
    weights: tuple = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)   # (w_c, w_b, w_s), Sec. 5.1
    tau_obj: float = 0.05                                 # Sec. 5.1 / Sec. 6.3
    clip: float | None = 1.0                              # Eq. (34); None = "no clipping" variant (App. Table C.5)
    divergence: str = "skl"                               # "skl" (Eq. (34)) | "js" (Appendix C.5)
    matching: str = "hungarian"                           # Sec. 5.1 | "box_overlap" (Appendix C.5)
    box_overlap_min_iou: float = 0.5                      # Appendix C.5


@dataclass
class ScreeningConfig:
    box_iou_threshold: float = 0.85                       # Sec. 6.1.1
    night_likelihood_threshold: float = 0.7               # Sec. 6.1.1
    top_k: int = 200                                      # Sec. 6.1.1
    night_prompt: str = "a traffic surveillance photo at night"         # Sec. 6.1.1
    day_prompt: str = "a traffic surveillance photo in the daytime"     # Sec. 6.1.1
    clip_logit_scale: float = 100.0                       # implementation detail (not stated in the paper; CLIP default temperature)


@dataclass
class ScopeConfig:
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    scoc: ScocConfig = field(default_factory=ScocConfig)
    validity: ValidityConfig = field(default_factory=ValidityConfig)
    cpp: CppConfig = field(default_factory=CppConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    pdc: PdcConfig = field(default_factory=PdcConfig)
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScopeConfig":
        return _build(cls, data or {})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ScopeConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls, data: dict[str, Any]):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise KeyError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    defaults = cls()
    for name, value in data.items():
        default_value = getattr(defaults, name)
        if dataclasses.is_dataclass(default_value):
            kwargs[name] = _build(type(default_value), value or {})
        elif isinstance(default_value, tuple) and isinstance(value, (list, tuple)):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)
