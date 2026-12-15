import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENCY_CLASSES = [
    "20_paper",
    "50_paper",
    "100_paper",
    "200_paper",
    "500_paper",
    "1000_paper",
    "1000_polymer",
    "1_coin",
    "5_coin",
    "10_coin",
    "20_coin",
]


class ConvBNAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SalapiMultiTaskNet(nn.Module):
    """
    Shared backbone with three parallel heads:
      1) Localization head -> [cx, cy, w, h] normalized in [0, 1]
      2) Denomination head -> logits over CURRENCY_CLASSES
      3) Authenticity head -> logit for genuine (1.0) vs counterfeit (0.0)
    """

    def __init__(self, num_classes: int = len(CURRENCY_CLASSES), num_boxes: int = 1):
        super().__init__()
        self.num_boxes = num_boxes

        self.backbone = nn.Sequential(
            ConvBNAct(3, 32, k=3, s=2, p=1),
            ConvBNAct(32, 64, k=3, s=2, p=1),
            ConvBNAct(64, 128, k=3, s=2, p=1),
            ConvBNAct(128, 192, k=3, s=2, p=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        feat_dim = 192
        self.box_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_boxes * 4),
            nn.Sigmoid(),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_classes),
        )
        self.auth_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        boxes = self.box_head(feats)
        cls_logits = self.cls_head(feats)
        auth_logit = self.auth_head(feats).squeeze(-1)
        return boxes, cls_logits, auth_logit


class MultiTaskUncertaintyLoss(nn.Module):
    """
    Learns log-variance s_i = log(sigma_i^2):
      0.5 * exp(-s_i) * L_i + 0.5 * s_i
    """

    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(3, dtype=torch.float32))

    def forward(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
        cls_logits: torch.Tensor,
        target_cls: torch.Tensor,
        auth_logit: torch.Tensor,
        target_auth: torch.Tensor,
    ):
        loss_box = F.smooth_l1_loss(pred_boxes, target_boxes, reduction="mean")
        loss_cls = F.cross_entropy(cls_logits, target_cls, reduction="mean")
        loss_auth = F.binary_cross_entropy_with_logits(
            auth_logit, target_auth.float(), reduction="mean"
        )

        losses = [loss_box, loss_cls, loss_auth]
        total = torch.tensor(0.0, device=pred_boxes.device)
        for i, l_i in enumerate(losses):
            s_i = self.log_vars[i]
            total = total + 0.5 * torch.exp(-s_i) * l_i + 0.5 * s_i

        metrics = {
            "loss_total": float(total.detach().cpu()),
            "loss_box": float(loss_box.detach().cpu()),
            "loss_cls": float(loss_cls.detach().cpu()),
            "loss_auth": float(loss_auth.detach().cpu()),
            "sigma1": float(torch.exp(0.5 * self.log_vars[0]).detach().cpu()),
            "sigma2": float(torch.exp(0.5 * self.log_vars[1]).detach().cpu()),
            "sigma3": float(torch.exp(0.5 * self.log_vars[2]).detach().cpu()),
        }
        return total, metrics