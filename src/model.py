import torch
import torch.nn as nn
import timm


NUM_GRADES = 5


class OrdinalRegressionHead(nn.Module):
    """
    Coral-style ordinal regression: learns 4 binary thresholds
    P(grade >= k) for k in {1, 2, 3, 4}.
    Final grade = sum of binary predictions.
    Respects clinical ordering: No DR < Mild < Moderate < Severe < Proliferative.
    """
    def __init__(self, in_features: int, num_classes: int = NUM_GRADES, dropout: float = 0.35):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.thresholds = nn.Linear(512, num_classes - 1)

    def forward(self, x: torch.Tensor):
        h = self.fc(x)
        logits = self.thresholds(h)
        probs = torch.sigmoid(logits)
        return logits, probs


class DRGrader(nn.Module):
    def __init__(self, num_grades: int = NUM_GRADES, dropout: float = 0.35):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b5", pretrained=True, num_classes=0
        )
        for param in list(self.backbone.parameters())[:-60]:
            param.requires_grad = False

        in_features = self.backbone.num_features
        self.head = OrdinalRegressionHead(in_features, num_grades, dropout)

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        return self.head(features)

    @staticmethod
    def predict_grade(probs: torch.Tensor) -> torch.Tensor:
        return (probs >= 0.5).sum(dim=1).long()


class OrdinalCrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        num_thresholds = logits.shape[1]
        ordinal_labels = torch.stack([
            (labels > k).float() for k in range(num_thresholds)
        ], dim=1)
        return self.bce(logits, ordinal_labels)


def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample()
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam
