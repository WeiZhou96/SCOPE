"""SCOPE training procedure, paper Algorithm 1 and Sec. 6.3.

Stage 1  detector warm-up: E_1 epochs on L_det alone, over the real-day, real-night and paired streams.
Stage 2  provisional prototype initialisation: for every paired object extract z^d, z^n, the
         normalised projections u^d, u^n and the validity weight v = q_fid * q_obs; initialise P.
Stage 3  joint consistency training: L = L_det + lambda_1 L_scoc + lambda_2 L_cpp; the prototype
         memory is frozen for the first T_freeze iterations and refreshed by EMA afterwards.

``ScopeTrainer`` works with any detector that implements ``scope_core.interface.DetectorAdapter``.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Iterable, Optional

import torch
from torch import Tensor, nn

from .config import ScheduleConfig, ScopeConfig
from .data import PairBatch, ThreeStreamBatch
from .interface import MatchedObjects, StreamOutput, gather_matched
from .objective import ScopeAuxiliary, ScopeCriterion
from .scoc import objectness, objectness_gate
from .validity import ValidityEstimator


# ---------------------------------------------------------------------------------- optimisation
def linear_warmup_factor(iteration: int, warmup_iters: int) -> float:
    """Learning-rate factor: linear warm-up over the first ``warmup_iters`` iterations, then constant (Sec. 6.3)."""
    if warmup_iters <= 0:
        return 1.0
    return min(1.0, (iteration + 1) / float(warmup_iters))


def build_optimizer(adapter, aux: nn.Module, cfg: ScheduleConfig) -> torch.optim.Optimizer:
    """AdamW, lr 1e-4 (1e-5 for the backbone), weight decay 1e-4 (Sec. 6.3).

    The projection head is trained with the non-backbone learning rate.
    """
    backbone_ids = {id(p) for p in adapter.backbone_parameters()}
    backbone, rest = [], []
    for p in adapter.detector_parameters():
        if not p.requires_grad:
            continue
        (backbone if id(p) in backbone_ids else rest).append(p)
    groups = [
        {"params": backbone, "lr": cfg.lr_backbone, "name": "backbone"},
        {"params": rest, "lr": cfg.lr, "name": "detector"},
        {"params": [p for p in aux.parameters() if p.requires_grad], "lr": cfg.lr, "name": "scope_aux"},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


class WeightEMA:
    """Exponential moving average of the detector weights, decay 0.9999; "the model evaluated" (Sec. 6.3).

    The decay follows the public RT-DETR ``ModelEMA`` ramp, decay * (1 - exp(-updates / warmups)).
    """

    def __init__(self, module: nn.Module, decay: float = 0.9999, warmups: int = 2000) -> None:
        self.module = copy.deepcopy(module).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.warmups, self.updates = decay, warmups, 0

    def decay_at(self, updates: int) -> float:
        if self.warmups <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-updates / self.warmups))

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        self.updates += 1
        d = self.decay_at(self.updates)
        source = module.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(source[key].detach(), alpha=1.0 - d)
            else:
                value.copy_(source[key])


# --------------------------------------------------------------------------------------- trainer
class ScopeTrainer:
    def __init__(self, adapter, cfg: ScopeConfig, aux: Optional[ScopeAuxiliary] = None,
                 optimizer: Optional[torch.optim.Optimizer] = None, use_weight_ema: bool = True,
                 amp: bool = False) -> None:
        self.adapter = adapter
        self.cfg = cfg
        self.aux = aux if aux is not None else ScopeAuxiliary(cfg, adapter.feature_dim)
        # The projection head and the prototype memory live on the detector's device.
        self.aux.to(next(iter(adapter.detector_parameters())).device)
        self.criterion = ScopeCriterion(self.aux, cfg)
        self.optimizer = optimizer if optimizer is not None else build_optimizer(adapter, self.aux, cfg.schedule)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda it: linear_warmup_factor(it, cfg.schedule.lr_warmup_iters))
        self.weight_ema = (WeightEMA(adapter, cfg.schedule.weight_ema_decay, cfg.schedule.weight_ema_warmups)
                           if use_weight_ema else None)
        self.amp = amp
        self.scaler = torch.amp.GradScaler(enabled=amp)
        self.stage = 1
        self.global_iter = 0   # optimisation steps over Stage 1 + Stage 3 (drives the lr warm-up)
        self.stage3_iter = 0   # t of Algorithm 1
        self.validity_store: dict = {}
        self._validity_is_trivial = True   # True while every stored weight equals 1

    # ------------------------------------------------------------------------------ helpers
    def _device_type(self, images: Tensor) -> str:
        return "cuda" if images.is_cuda else "cpu"

    def _stream(self, images: Optional[Tensor], targets: Optional[list[dict]], compute_loss: bool = True,
                ) -> tuple[Optional[StreamOutput], Optional[MatchedObjects]]:
        if images is None or targets is None or images.shape[0] == 0:
            return None, None
        with torch.autocast(device_type=self._device_type(images), enabled=self.amp):
            out = self.adapter.forward_stream(images, targets, compute_loss=compute_loss)
        out.logits, out.boxes, out.query_features = out.logits.float(), out.boxes.float(), out.query_features.float()
        matched = gather_matched(out, targets, tuple(images.shape[-2:]))
        return out, matched

    def _all_parameters(self) -> list[nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def _optimize(self, loss: Tensor) -> tuple[float, bool]:
        """One optimisation attempt; returns the gradient norm and whether the parameters were updated.

        Under mixed precision the gradient scaler skips the update when the gradients are not
        finite. The learning-rate schedule, the weight EMA and the iteration counter then stay
        where they are, so that they count parameter updates and not attempts.
        """
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self._all_parameters(), self.cfg.schedule.grad_clip_norm)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        stepped = self.scaler.get_scale() >= scale_before   # the scaler lowers its scale iff it skipped the step
        if stepped:
            self.scheduler.step()
            if self.weight_ema is not None:
                self.weight_ema.update(self.adapter)
            self.global_iter += 1
        return float(grad_norm), stepped

    def _detection_losses(self, outs: dict[str, Optional[StreamOutput]]) -> dict[str, Optional[Tensor]]:
        return {name: (o.det_loss.float() if o is not None and o.det_loss is not None else None)
                for name, o in outs.items()}

    def _forward_four_streams(self, batch: ThreeStreamBatch):
        o_rd, m_rd = self._stream(batch.day_images, batch.day_targets)
        o_rn, m_rn = self._stream(batch.night_images, batch.night_targets)
        o_pd, m_pd = self._stream(batch.pair_day_images, batch.pair_targets)
        o_pn, m_pn = self._stream(batch.pair_night_images, batch.pair_targets)
        outs = {"real_day": o_rd, "real_night": o_rn, "pair_day": o_pd, "pair_night": o_pn}
        return outs, (m_rd, m_rn, m_pd, m_pn)

    # ---------------------------------------------------------------- Stage 1: detector warm-up
    def warmup_step(self, batch: ThreeStreamBatch) -> dict[str, float]:
        """One Stage-1 iteration: update theta by minimising L_det only (Algorithm 1)."""
        self.stage = 1
        self.adapter.train()
        outs, _ = self._forward_four_streams(batch)
        det_terms = self._detection_losses(outs)
        loss = self.criterion.total(self.criterion.detection(det_terms))
        grad_norm, stepped = self._optimize(loss)
        logs = {"loss": float(loss.detach()), "grad_norm": grad_norm, "stage": 1.0,
                "optimizer_stepped": float(stepped)}
        logs.update({f"det/{k}": float(v.detach()) for k, v in det_terms.items() if v is not None})
        return logs

    # --------------------------------------------- Stage 2: provisional prototype initialisation
    @torch.no_grad()
    def initialize_prototypes(self, pair_batches: Iterable[PairBatch],
                              validity_estimator: Optional[ValidityEstimator] = None,
                              validity_fn: Optional[Callable[[PairBatch], list[Tensor]]] = None,
                              generator: Optional[torch.Generator] = None) -> dict:
        """Stage 2 (Algorithm 1).

        For each paired object: features z^d, z^n from the warm-up detector, normalised projections
        u^d, u^n, and the validity weight v. ``validity_estimator`` computes v from the images and the
        warm-up detector's matched predictions (Sec. 4.4); ``validity_fn`` may supply precomputed
        weights instead; with neither, v = 1. The weights are stored per ``pair_id`` and stay fixed
        during Stage 3 (Secs. 4.3.3 and 4.4).
        """
        self.stage = 2
        was_training = self.adapter.training
        self.adapter.eval()
        u_d_all, u_n_all, v_all, labels_all, scales_all = [], [], [], [], []
        store: dict = {}
        for index, pb in enumerate(pair_batches):
            _, m_d = self._stream(pb.day_images, pb.targets, compute_loss=False)
            _, m_n = self._stream(pb.night_images, pb.targets, compute_loss=False)
            counts = [int(t["labels"].numel()) for t in pb.targets]
            if validity_estimator is not None:
                v_list = []
                splits = [torch.split(x, counts) for x in (m_d.boxes, m_n.boxes, objectness(m_n.logits))]
                for i, target in enumerate(pb.targets):
                    out = validity_estimator(pb.day_images[i], pb.night_images[i],
                                             target["boxes"].to(pb.day_images.device),
                                             splits[0][i], splits[1][i], splits[2][i])
                    v_list.append(out.v.to(m_d.logits.device).float().reshape(-1))
            elif validity_fn is not None:
                v_list = [v.to(m_d.logits.device).float().reshape(-1) for v in validity_fn(pb)]
            else:
                v_list = [torch.ones(c, device=m_d.logits.device) for c in counts]
            if [int(x.numel()) for x in v_list] != counts:
                raise ValueError(f"validity weights per pair {[int(x.numel()) for x in v_list]} "
                                 f"do not match the number of paired objects per pair {counts}")
            v = torch.cat(v_list) if v_list else torch.zeros(0, device=m_d.logits.device)
            # Sec. 4.3.1: an object whose matched query is below tau_obj on either view receives v = 0.
            gate = objectness_gate(m_d.logits, m_n.logits, self.cfg.scoc.tau_obj).to(v.dtype)
            if self.cfg.scoc.objectness_gate == "warmup":
                v = v * gate
                v_list = list(torch.split(v, counts))
            ids = pb.pair_ids if pb.pair_ids is not None else [(index, i) for i in range(len(counts))]
            for pair_id, v_i in zip(ids, v_list):
                if pair_id in store:
                    raise ValueError(f"pair id {pair_id!r} occurs more than once in Stage 2")
                store[pair_id] = v_i.detach().cpu().clone()
            v_init = v if self.cfg.scoc.objectness_gate == "off" else v * gate
            u_d_all.append(self.criterion.embed(m_d.features))
            u_n_all.append(self.criterion.embed(m_n.features))
            v_all.append(v_init)
            labels_all.append(m_d.labels)
            scales_all.append(m_d.scales)
        if not u_d_all:
            raise ValueError("Stage 2 needs at least one paired batch")
        self.aux.prototypes.init_from_pairs(
            torch.cat(u_d_all), torch.cat(u_n_all), torch.cat(v_all), torch.cat(labels_all), torch.cat(scales_all),
            eps=self.cfg.cpp.init_eps, sparse_min_count=self.cfg.cpp.sparse_min_count, generator=generator)
        self.validity_store = store
        self._validity_is_trivial = all(bool((w == 1).all()) for w in store.values())
        self.stage3_iter = 0
        self.adapter.train(was_training)
        return store

    # ------------------------------------------------------- Stage 3: joint consistency training
    def _pair_validity(self, batch: ThreeStreamBatch, num_objects: int, device) -> Tensor:
        """Fixed validity weights of the paired objects of this batch, one per object.

        Order of precedence: weights carried by the batch, weights stored in Stage 2 under the
        batch's pair ids, and v = 1 only when Stage 2 stored nothing but ones. A batch that cannot
        be linked to non-trivial stored weights is an error, never a silent fall-back to v = 1.
        """
        if batch.pair_validity is not None:
            parts = [x.float().reshape(-1) for x in batch.pair_validity]
            v = torch.cat(parts) if parts else torch.zeros(0)
        elif batch.pair_ids is not None and self.validity_store:
            missing = [i for i in batch.pair_ids if i not in self.validity_store]
            if missing:
                raise KeyError(f"no Stage-2 validity weights stored for pair ids {missing}")
            parts = [self.validity_store[i].float().reshape(-1) for i in batch.pair_ids]
            v = torch.cat(parts) if parts else torch.zeros(0)
        elif self.validity_store and not self._validity_is_trivial:
            raise ValueError("Stage 2 stored validity weights, but this batch carries neither pair_ids nor "
                             "pair_validity; give every pair a stable id in Stage 2 and in Stage 3")
        else:
            parts = None
            v = torch.ones(num_objects)
        if parts is not None and batch.pair_targets is not None:
            counts = [int(t["labels"].numel()) for t in batch.pair_targets]
            if [int(p.numel()) for p in parts] != counts:
                raise ValueError(f"validity weights per pair {[int(p.numel()) for p in parts]} "
                                 f"do not match the number of paired objects per pair {counts}")
        if int(v.numel()) != num_objects:
            raise ValueError(f"{int(v.numel())} validity weights for {num_objects} paired objects")
        return v.to(device)

    def joint_step(self, batch: ThreeStreamBatch) -> dict[str, float]:
        """One Stage-3 iteration (Algorithm 1)."""
        if not self.aux.prototypes.initialized and self.cfg.objective.lambda2 != 0:
            raise RuntimeError("run initialize_prototypes (Stage 2) before joint training")
        self.stage = 3
        self.adapter.train()
        self.aux.train()
        # Detection loss on all annotated images.
        outs, (m_rd, m_rn, m_pd, m_pn) = self._forward_four_streams(batch)
        det_terms = self._detection_losses(outs)
        det = self.criterion.detection(det_terms)
        logs: dict[str, float] = {f"det/{k}": float(v.detach()) for k, v in det_terms.items() if v is not None}

        # Validity-weighted SCOC on the paired objects.
        l_scoc = None
        if m_pd is not None and m_pn is not None and self.cfg.objective.lambda1 != 0:
            v = self._pair_validity(batch, m_pd.num, m_pd.logits.device)
            l_scoc, scoc_logs = self.criterion.scoc(m_pd, m_pn, v)
            logs.update({f"scoc/{k}": float(x) for k, x in scoc_logs.items()})

        # Pull / push on the real unpaired objects.
        l_cpp, real, u_real = None, None, None
        real_parts = [m for m in (m_rd, m_rn) if m is not None]
        if real_parts and self.cfg.objective.lambda2 != 0:
            real = MatchedObjects.cat(real_parts)
            l_cpp, cpp_logs, u_real = self.criterion.cpp(real)
            logs.update({f"cpp/{k}": float(x) for k, x in cpp_logs.items()})

        # Update theta by minimising L = L_det + lambda_1 L_scoc + lambda_2 L_cpp.
        loss = self.criterion.total(det, l_scoc, l_cpp)
        logs["grad_norm"], stepped = self._optimize(loss)

        # Refresh P by the normalised EMA on the current real-unpaired batch once t >= T_freeze.
        # An attempt whose parameter update was skipped is not an iteration: no refresh, t unchanged.
        refreshed = False
        if stepped:
            if real is not None and u_real is not None and self.stage3_iter >= self.cfg.cpp.t_freeze:
                self.aux.prototypes.ema_update(u_real, real.labels, real.scales, self.cfg.cpp.momentum)
                refreshed = True
            self.stage3_iter += 1  # t <- t + 1
        logs.update({"loss": float(loss.detach()), "det": float(det.detach()), "stage": 3.0,
                     "prototypes_refreshed": float(refreshed), "t": float(self.stage3_iter),
                     "optimizer_stepped": float(stepped)})
        return logs

    # ------------------------------------------------------------------------------- driver
    def fit(self, stage1_batches: Iterable[ThreeStreamBatch], stage2_pair_batches: Iterable[PairBatch],
            stage3_batches: Iterable[ThreeStreamBatch], validity_estimator: Optional[ValidityEstimator] = None,
            validity_fn: Optional[Callable[[PairBatch], list[Tensor]]] = None) -> list[dict[str, float]]:
        """Run the three stages over caller-supplied batch iterables.

        ``stage1_batches`` should cover E_1 = 20 epochs and ``stage3_batches`` E_2 = 40 epochs
        (Sec. 6.3); building them from a dataset is the caller's job (``scope_core.data.ThreeStreamSampler``).
        """
        history = [self.warmup_step(batch) for batch in stage1_batches]
        self.initialize_prototypes(stage2_pair_batches, validity_estimator, validity_fn)
        history.extend(self.joint_step(batch) for batch in stage3_batches)
        return history

    def deployed_detector(self) -> nn.Module:
        """The model that is evaluated and deployed: the weight-EMA detector if kept, else the detector.

        Neither contains the projection head or the prototype memory.
        """
        return self.weight_ema.module if self.weight_ema is not None else self.adapter
