import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from .dataset import CurrencyDataset
from .model import CURRENCY_CLASSES, MultiTaskUncertaintyLoss, SalapiMultiTaskNet


def make_synthetic_loader(batch_size: int = 8, num_batches: int = 4, img_size: int = 224) -> DataLoader:
    total = batch_size * num_batches
    x = torch.randn(total, 3, img_size, img_size, dtype=torch.float32)
    boxes = torch.rand(total, 4, dtype=torch.float32)
    cls_targets = torch.randint(0, len(CURRENCY_CLASSES), (total,), dtype=torch.long)
    auth_targets = torch.randint(0, 2, (total,), dtype=torch.long)
    return DataLoader(TensorDataset(x, boxes, cls_targets, auth_targets), batch_size=batch_size, shuffle=True)


def run_epoch(
    model: SalapiMultiTaskNet,
    criterion: MultiTaskUncertaintyLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train_mode: bool = True,
):
    model.train(train_mode)
    criterion.train(train_mode)

    agg = {"loss_total": 0.0, "loss_box": 0.0, "loss_cls": 0.0, "loss_auth": 0.0}
    correct_cls = 0
    correct_auth = 0
    total_items = 0

    for batch in loader:
        imgs, t_boxes, t_cls, t_auth = [t.to(device) for t in batch]

        if train_mode:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train_mode):
            p_boxes, p_cls, p_auth = model(imgs)
            loss, stats = criterion(p_boxes, t_boxes, p_cls, t_cls, p_auth, t_auth)
            if train_mode:
                loss.backward()
                optimizer.step()

        bs = imgs.size(0)
        total_items += bs
        for k in agg:
            agg[k] += stats[k] * bs

        pred_cls = p_cls.argmax(dim=-1)
        pred_auth = (torch.sigmoid(p_auth) >= 0.5).long()
        correct_cls += int((pred_cls == t_cls).sum().item())
        correct_auth += int((pred_auth == t_auth).sum().item())

    denom = max(total_items, 1)
    out = {k: v / denom for k, v in agg.items()}
    out["cls_acc"] = correct_cls / denom
    out["auth_acc"] = correct_auth / denom
    return out


def main():
    parser = argparse.ArgumentParser(description="Train SALAPI Multi-Task Network")
    parser.add_argument("--data-dir", type=Path, default=Path("salapi/data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("salapi/models"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    full_ds = CurrencyDataset(args.data_dir, img_size=args.img_size, augment=False)
    if len(full_ds) >= 10:
        val_size = max(1, int(0.2 * len(full_ds)))
        train_size = len(full_ds) - val_size
        train_ds, val_ds = random_split(full_ds, [train_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        print(f"Using real dataset ({len(full_ds)} images) on {device}.")
    else:
        print(f"Found {len(full_ds)} real images; running synthetic smoke-test loop on {device}.")
        train_loader = make_synthetic_loader(batch_size=args.batch_size, num_batches=4, img_size=args.img_size)
        val_loader = make_synthetic_loader(batch_size=args.batch_size, num_batches=2, img_size=args.img_size)

    model = SalapiMultiTaskNet(num_classes=len(CURRENCY_CLASSES)).to(device)
    criterion = MultiTaskUncertaintyLoss().to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    ckpt_path = args.out_dir / "salapi_multitask_fp32.pt"

    for epoch in range(1, args.epochs + 1):
        tr_stats = run_epoch(model, criterion, train_loader, optimizer, device, train_mode=True)
        va_stats = run_epoch(model, criterion, val_loader, optimizer, device, train_mode=False)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {tr_stats['loss_total']:.4f} (cls={tr_stats['cls_acc']:.2f}, auth={tr_stats['auth_acc']:.2f}) | "
            f"Val Loss: {va_stats['loss_total']:.4f} (cls={va_stats['cls_acc']:.2f}, auth={va_stats['auth_acc']:.2f})"
        )

        if va_stats["loss_total"] < best_val_loss:
            best_val_loss = va_stats["loss_total"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "criterion_state_dict": criterion.state_dict(),
                    "classes": CURRENCY_CLASSES,
                    "img_size": args.img_size,
                },
                ckpt_path,
            )

    print(f"Saved best checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()