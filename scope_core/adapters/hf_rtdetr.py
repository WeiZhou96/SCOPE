"""Adapter from SCOPE to a public RT-DETR implementation: HuggingFace ``transformers``
(``RTDetrForObjectDetection``; checked against transformers 5.14.1).

What is read from the detector, and where it comes from in the public code:

* ``query_features``  ``RTDetrModel(...).last_hidden_state``: the hidden state returned by the last
                      ``RTDetrDecoderLayer`` (paper Sec. 4.2: "the matched object query ..., read from the
                      output of the last decoder layer");
* ``logits``          ``intermediate_logits[:, -1]`` = ``class_embed[-1](last_hidden_state)``, C
                      independent sigmoid logits with no background class (paper Sec. 4.3.1);
* ``boxes``           ``intermediate_reference_points[:, -1]``, normalised (cx, cy, w, h);
* ``matches``         ``RTDetrHungarianMatcher`` on the last-layer outputs, the matcher of the RT-DETR
                      criterion (paper Secs. 4.2, 4.3.1 and 5.1);
* ``det_loss``        ``RTDetrLoss``: varifocal + L1 + GIoU on the last layer, the auxiliary decoder
                      layers, the encoder proposals and the contrastive-denoising groups, normalised
                      by the number of boxes of the stream batch.

In training mode RT-DETR prepends contrastive-denoising queries to the decoder input. They are not
object queries of the image: this adapter splits them off (``dn_num_split``) before anything is read
or matched, so SCOPE only ever sees the ``num_queries`` regular queries. The detection loss is
assembled here from ``RTDetrModel`` outputs instead of taken from
``RTDetrForObjectDetection.forward(labels=...)``, because in transformers 5.14.1 that method passes
the un-split last-layer logits (denoising + regular queries) to the main Hungarian term.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import Tensor, nn

from ..interface import StreamOutput


def _aux(outputs_class, outputs_coord) -> list[dict]:
    return [{"logits": a, "pred_boxes": b} for a, b in zip(outputs_class, outputs_coord)]


class HFRTDetrAdapter(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        from transformers.loss.loss_rt_detr import RTDetrLoss

        self.model = model
        self.config = model.config
        self.criterion = RTDetrLoss(self.config)
        self.num_classes = int(self.config.num_labels)
        self.feature_dim = int(self.config.d_model)

    # ------------------------------------------------------------------ parameter groups
    def detector_parameters(self) -> Iterable[nn.Parameter]:
        return self.model.parameters()

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        return self.model.model.backbone.parameters()

    # ----------------------------------------------------------------------------- forward
    def forward_stream(self, images: Tensor, targets: list[dict], compute_loss: bool = True) -> StreamOutput:
        labels = [{"class_labels": t["labels"].to(images.device), "boxes": t["boxes"].to(images.device).float()}
                  for t in targets]
        use_denoising = self.model.training and compute_loss
        out = self.model.model(pixel_values=images, labels=labels if use_denoising else None)

        logits_all = out.intermediate_logits               # (B, L, [dn +] Q, C)
        boxes_all = out.intermediate_reference_points      # (B, L, [dn +] Q, 4)
        hidden = out.last_hidden_state                     # (B, [dn +] Q, D_z)
        dn_meta = out.denoising_meta_values
        dn_logits = dn_boxes = None
        if dn_meta is not None:
            split = dn_meta["dn_num_split"]
            dn_logits, logits_all = torch.split(logits_all, split, dim=2)
            dn_boxes, boxes_all = torch.split(boxes_all, split, dim=2)
            hidden = hidden[:, split[0]:]
        logits, boxes = logits_all[:, -1], boxes_all[:, -1]

        # Matching and the detection loss run in single precision even when the forward pass is under
        # autocast. In half precision the sigmoid of a confident logit rounds to exactly 1, the focal
        # matching cost becomes non-finite, and the criterion could match differently from SCOPE.
        det_loss: Optional[Tensor] = None
        det_dict: Optional[dict] = None
        with torch.autocast(device_type=images.device.type, enabled=False):
            logits32, boxes32 = logits.float(), boxes.float()
            matches = self.criterion.matcher({"logits": logits32.detach(), "pred_boxes": boxes32.detach()}, labels)
            if compute_loss:
                outputs = {"logits": logits32, "pred_boxes": boxes32}
                if self.config.auxiliary_loss:
                    aux = _aux(logits_all[:, :-1].float().transpose(0, 1), boxes_all[:, :-1].float().transpose(0, 1))
                    aux.extend(_aux([out.enc_topk_logits.float()], [out.enc_topk_bboxes.float()]))
                    outputs["auxiliary_outputs"] = aux
                    if dn_meta is not None:
                        outputs["dn_auxiliary_outputs"] = _aux(dn_logits.float().transpose(0, 1),
                                                               dn_boxes.float().transpose(0, 1))
                        outputs["denoising_meta_values"] = dn_meta
                det_dict = self.criterion(outputs, labels)
                det_loss = sum(det_dict.values())
        return StreamOutput(logits=logits, boxes=boxes, query_features=hidden, matches=matches,
                            det_loss=det_loss, det_loss_dict=det_dict)


def build_hf_rtdetr(num_labels: int = 3, pretrained: Optional[str] = None, **config_overrides) -> HFRTDetrAdapter:
    """Build the adapter around a public RT-DETR.

    * ``pretrained=None``: random initialisation from ``RTDetrConfig`` (default: ResNet-50-vd
      bottleneck backbone, 300 queries, 6 decoder layers, d_model 256). Nothing is downloaded.
    * ``pretrained="PekingU/rtdetr_r50vd"`` (or a local path): public weights; the class heads are
      re-initialised for ``num_labels`` classes. This downloads files and is never done by the tests.
    """
    from transformers import RTDetrConfig, RTDetrForObjectDetection

    if pretrained is None:
        model = RTDetrForObjectDetection(RTDetrConfig(num_labels=num_labels, **config_overrides))
    else:
        model = RTDetrForObjectDetection.from_pretrained(pretrained, num_labels=num_labels,
                                                         ignore_mismatched_sizes=True, **config_overrides)
    return HFRTDetrAdapter(model)


def build_tiny_hf_rtdetr(num_labels: int = 3, num_queries: int = 20, d_model: int = 32) -> HFRTDetrAdapter:
    """A down-scaled RT-DETR (same code path, small widths) for fast CPU tests."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection
    from transformers.models.rt_detr.configuration_rt_detr_resnet import RTDetrResNetConfig

    backbone = RTDetrResNetConfig(embedding_size=16, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1],
                                  layer_type="basic", out_features=["stage2", "stage3", "stage4"])
    config = RTDetrConfig(
        backbone_config=backbone, encoder_hidden_dim=d_model, encoder_in_channels=[32, 64, 128],
        encoder_ffn_dim=2 * d_model, encoder_attention_heads=4, d_model=d_model, num_queries=num_queries,
        decoder_in_channels=[d_model] * 3, decoder_ffn_dim=2 * d_model, decoder_layers=2,
        decoder_attention_heads=4, num_denoising=8, num_labels=num_labels,
    )
    return HFRTDetrAdapter(RTDetrForObjectDetection(config))
