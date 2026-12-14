"""CLOEN: Clinically-constrained Lesion-evidence Ordinal Network.

Shared encoder -> (1) UNet++ lesion decoder (6 lesion maps)
               -> (2) lesion-evidence pooling (area, presence, quadrant area per lesion)
               -> (3) grade head on [global image feature, lesion evidence]
                      ordinal (CORN) or plain softmax for ablations
Dropout in the grade head is reused for MC-Dropout uncertainty.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from data import LESIONS

# Ablation variants used in the paper
VARIANTS = {
    "A": dict(use_seg=False, use_evidence=False, ordinal=False, use_consist=False),  # grading only
    "B": dict(use_seg=True, use_evidence=False, ordinal=False, use_consist=False),   # joint seg + grading
    "C": dict(use_seg=True, use_evidence=True, ordinal=True, use_consist=False),     # + lesion evidence + ordinal
    "D": dict(use_seg=True, use_evidence=True, ordinal=True, use_consist=True),      # full CLOEN
    # journal ablation: separate the two changes between B and C
    "E": dict(use_seg=True, use_evidence=True, ordinal=False, use_consist=False),    # B + lesion evidence (softmax)
    "F": dict(use_seg=True, use_evidence=False, ordinal=True, use_consist=False),    # B + CORN (no evidence)
}


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)

IDX = {l: i for i, l in enumerate(LESIONS)}


class EvidencePool(nn.Module):
    """Lesion probability maps (B,L,H,W) -> evidence vector (B, 6L)."""

    def __init__(self, topk_frac=0.01):
        super().__init__()
        self.topk_frac = topk_frac

    def forward(self, prob):
        B, L, H, W = prob.shape
        flat = prob.flatten(2)
        area = flat.mean(-1)                                      # soft area fraction
        k = max(1, int(self.topk_frac * H * W))
        score = flat.topk(k, dim=-1).values.mean(-1)              # lesion presence score in [0,1]
        quad = F.adaptive_avg_pool2d(prob, 2).flatten(2)          # area per image quadrant
        vec = torch.cat([torch.log(area + 1e-4), score, torch.log(quad + 1e-4).flatten(1)], 1)
        return vec, area, score


def load_retfound(model, path):
    """Load a RETFound (MAE, ViT-L/16) checkpoint into a timm ViT; position embeddings are resized if needed."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "decoder", "mask_token"))}
    if "pos_embed" in sd and sd["pos_embed"].shape != model.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        n_prefix = 1 if getattr(model, "cls_token", None) is not None else 0
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], model.patch_embed.grid_size,
                                                 num_prefix_tokens=n_prefix)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"RETFound loaded: {len(missing)} missing, {len(unexpected)} unexpected keys")


class CLOEN(nn.Module):
    def __init__(self, cfg, variant="D"):
        super().__init__()
        v = VARIANTS[variant]
        self.use_seg, self.use_evidence, self.ordinal = v["use_seg"], v["use_evidence"], v["ordinal"]
        mc = cfg["model"]
        self.K = cfg["num_grades"]
        self.detach_evidence = mc["detach_evidence"]
        self.backbone = None
        self.backbone_size = int(mc.get("backbone_input", 0) or 0)
        if mc.get("timm_backbone"):
            # grading-only baselines from other model families (journal): ResNet, ViT, RETFound
            assert not self.use_seg, "timm_backbone is only for grading-only variant A"
            import timm
            kw = {}
            if "vit" in mc["timm_backbone"] and self.backbone_size:
                kw["img_size"] = self.backbone_size
            ckpt = mc.get("backbone_ckpt", "")
            self.backbone = timm.create_model(mc["timm_backbone"], pretrained=bool(mc["pretrained"]) and not ckpt,
                                              num_classes=0, **kw)
            if ckpt:
                load_retfound(self.backbone, ckpt)
            self.seg = None
            feat_dim = self.backbone.num_features
        else:
            self.seg = smp.UnetPlusPlus(
                encoder_name=mc["encoder"],
                encoder_weights="imagenet" if mc["pretrained"] else None,
                classes=len(LESIONS),
            )
            if not self.use_seg:          # variant A: drop the decoder entirely
                self.seg.decoder = None
                self.seg.segmentation_head = None
            feat_dim = self.seg.encoder.out_channels[-1]
        self.evidence = EvidencePool(mc["evidence_topk"])
        ev_dim = 6 * len(LESIONS) if self.use_evidence else 0
        p = mc["head_dropout"]
        self.head = nn.Sequential(
            nn.Dropout(p), nn.Linear(feat_dim + ev_dim, 256), nn.GELU(),
            nn.Dropout(p), nn.Linear(256, self.K - 1 if self.ordinal else self.K),
        )
        # group-adversarial head (journal): predicts the filename group from the global feature
        # through a gradient-reversal layer, so the encoder is pushed to remove group information
        self.adv_weight = float(mc.get("adv_weight", 0.0))
        self.adv_lambda = 0.0                     # set by train.py every epoch (ramped up)
        if self.adv_weight > 0:
            self.group_head = nn.Sequential(nn.Linear(feat_dim, 128), nn.GELU(), nn.Linear(128, 1))

    def features(self, x):
        """Everything except the grade head (run once; head can be re-run for MC-Dropout)."""
        if self.backbone is not None:
            if self.backbone_size and x.shape[-1] != self.backbone_size:
                x = F.interpolate(x, size=(self.backbone_size, self.backbone_size), mode="bilinear",
                                  align_corners=False)
            g = self.backbone(x)
            out = {"global": g, "head_input": g}
            return out
        feats = self.seg.encoder(x)
        self._last_feat = feats[-1]                 # used by gradcam.py
        g = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        out = {"global": g}
        if self.use_seg:
            dec = self.seg.decoder(feats)
            seg_logits = self.seg.segmentation_head(dec)
            prob = torch.sigmoid(seg_logits.float())
            vec, area, score = self.evidence(prob)
            out.update(seg_logits=seg_logits, lesion_area=area, lesion_score=score, evidence=vec)
        h = g
        if self.use_evidence:
            ev = out["evidence"].detach() if self.detach_evidence else out["evidence"]
            h = torch.cat([g.float(), ev], 1)
        out["head_input"] = h
        return out

    def forward(self, x):
        out = self.features(x)
        out["grade_logits"] = self.head(out["head_input"].to(self.head[1].weight.dtype))
        if self.adv_weight > 0:
            g = grad_reverse(out["global"].float(), self.adv_lambda)
            out["group_logit"] = self.group_head(g).squeeze(1)
        return out

    def enable_mc_dropout(self):
        self.eval()
        for m in self.head.modules():
            if isinstance(m, nn.Dropout):
                m.train()


# ----------------------------------------------------------------------------- ordinal helpers
def grade_probs(logits, ordinal, T=1.0):
    """Return (class_probs B,K ; cumulative P(y>k) B,K-1) for either head type."""
    logits = logits.float() / T
    if ordinal:                                   # CORN: conditional probabilities -> cumulative
        cum = torch.cumprod(torch.sigmoid(logits), dim=1)
        ones = torch.ones_like(cum[:, :1])
        zeros = torch.zeros_like(cum[:, :1])
        ext = torch.cat([ones, cum, zeros], 1)
        cls = (ext[:, :-1] - ext[:, 1:]).clamp_min(0)
        cls = cls / cls.sum(1, keepdim=True).clamp_min(1e-8)
    else:
        cls = torch.softmax(logits, 1)
        cum = torch.flip(torch.cumsum(torch.flip(cls, [1]), 1), [1])[:, 1:]
    return cls, cum


def predict_grade(cls, cum, ordinal):
    return (cum > 0.5).sum(1) if ordinal else cls.argmax(1)


def evidence_cum(area, score, he_tau):
    """Lesion-implied upper bounds on P(grade > k), k = 0..3, following ICDR logic.

    grade>=1 needs any lesion; grade>=2 needs a lesion other than MA;
    grade>=3 needs IRMA, extensive HE, or NV; grade>=4 needs NV.
    FGADR does not annotate venous beading or vitreous/pre-retinal haemorrhage,
    so these bounds are soft (used with a margin and a small loss weight).
    """
    p = score.clamp(0, 1)
    none_all = torch.prod(1 - p, 1)
    non_ma = torch.prod(torch.cat([1 - p[:, :IDX["MA"]], 1 - p[:, IDX["MA"] + 1:]], 1), 1)
    he_ext = torch.sigmoid((area[:, IDX["HE"]] - he_tau) / (0.25 * he_tau))
    e0 = 1 - none_all
    e1 = 1 - non_ma
    e2 = 1 - (1 - p[:, IDX["IRMA"]]) * (1 - he_ext) * (1 - p[:, IDX["NV"]])
    e3 = p[:, IDX["NV"]]
    e1 = torch.minimum(e1, e0)
    e2 = torch.minimum(e2, e1)
    e3 = torch.minimum(e3, e2)
    return torch.stack([e0, e1, e2, e3], 1)


def inconsistency(cum, ev, levels=(0, 1, 2, 3)):
    """How far the predicted grade goes beyond the segmented evidence, on the rule levels in use."""
    lv = list(levels)
    over = (cum[:, lv] - ev[:, lv]).clamp_min(0).sum(1)
    if 3 in lv:   # missed PDR when NV is clearly segmented
        over = over + (ev[:, 3] - cum[:, 3]).clamp_min(0)
    return over
