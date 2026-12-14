"""Training loop for the colorizer (Task 2.1).

Same shape as Task 1's Trainer (epoch loop, early stopping, best checkpoint, resume, tracker) but with
a regression loss and image metrics. The checkpoint is chosen on validation PSNR (higher is better).
It reuses Task 1's scheduler builder and Tracker interface; the classification Trainer is untouched.
"""
from pathlib import Path

import torch

from src.evaluation.colorization_metrics import mae, psnr, ssim
from src.training.tracker import Tracker


def build_loss(train_cfg: dict):
    """'l1' (default) or 'l1_ssim' = L1 + ssim_weight * (1 - SSIM)."""
    kind = train_cfg.get("loss", "l1")
    if kind == "l1":
        return lambda pred, target: (pred - target).abs().mean()
    if kind == "l1_ssim":
        w = train_cfg.get("ssim_weight", 0.2)
        return lambda pred, target: (pred - target).abs().mean() + w * (1 - ssim(pred, target).mean())
    raise ValueError(f"Unknown loss '{kind}'; valid: 'l1', 'l1_ssim'")


def build_color_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    """AdamW: one group for the encoder (if not frozen), one for the decoder."""
    t = cfg["train"]
    groups = []
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        groups.append({"params": enc_params, "lr": t["lr_encoder"]})
    dec_params = [p for n, p in model.named_parameters()
                  if not n.startswith("encoder.") and p.requires_grad]
    groups.append({"params": dec_params, "lr": t["lr_decoder"]})  # decoder is always the last group
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


class ColorizationTrainer:
    def __init__(self, model, loaders: dict, optimizer, scheduler, tracker: Tracker, device: str, cfg: dict):
        self.model = model.to(device)
        self.loaders = loaders
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.tracker = tracker
        self.device = device
        self.cfg = cfg
        self.loss_fn = build_loss(cfg["train"])
        self.use_amp = device == "cuda"  # mixed precision only on GPU
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.best_psnr = float("-inf")
        run = cfg.get("tracker", {}).get("run_name") or "colorizer"
        folder = Path(cfg.get("checkpoint_dir", "outputs/checkpoints"))
        folder.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = str(folder / f"{run}.pt")
        self.last_path = str(folder / f"{run}.last.pt")  # full state, for --resume

    def fit(self) -> dict:
        t = self.cfg["train"]
        self.tracker.log_params({"train": t, "encoder": self.cfg.get("encoder", {}),
                                 "decoder": self.cfg.get("decoder", {})})
        history, bad_epochs, start = [], 0, 1
        if self.cfg.get("resume") and Path(self.last_path).exists():
            history, bad_epochs, start = self._load_last()
        for epoch in range(start, t["epochs"] + 1):
            train_loss, train_psnr = self.train_epoch()
            val = self.validate()
            metrics = {"train_loss": train_loss, "val_loss": val["loss"], "train_psnr": train_psnr,
                       "val_psnr": val["psnr"], "val_mae": val["mae"], "val_ssim": val["ssim"],
                       "lr": self.optimizer.param_groups[-1]["lr"]}
            self.tracker.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch}/{t['epochs']}: train_loss {train_loss:.4f}  val_loss {val['loss']:.4f}  "
                  f"val_psnr {val['psnr']:.2f} dB  val_ssim {val['ssim']:.4f}", flush=True)
            history.append({"epoch": epoch, **metrics})
            if val["psnr"] > self.best_psnr:
                self.best_psnr, bad_epochs = val["psnr"], 0
                self.save_checkpoint(val)
            else:
                bad_epochs += 1
                if bad_epochs >= t["patience"]:
                    break
            self._save_last(history, bad_epochs)  # a runtime reset now loses at most one epoch
        run = self.cfg.get("tracker", {}).get("run_name") or "colorizer"
        self.tracker.log_artifact(self.checkpoint_path, f"{run}-best")
        self.tracker.finish()
        Path(self.last_path).unlink(missing_ok=True)
        return {"best_val_psnr": self.best_psnr, "history": history, "checkpoint": self.checkpoint_path}

    def train_epoch(self) -> tuple:
        self.model.train()
        total_loss, total_psnr, n = 0.0, 0.0, 0
        for x, y in self.loaders["train"]:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.split(":")[0], enabled=self.use_amp):
                pred = self.model(x)
            pred = pred.float()  # loss and metrics in fp32
            loss = self.loss_fn(pred, y)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()  # per step, matching build_scheduler
            total_loss += loss.item() * len(y)
            total_psnr += psnr(pred.detach(), y).sum().item()
            n += len(y)
        return total_loss / n, total_psnr / n

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        tot = {"loss": 0.0, "psnr": 0.0, "mae": 0.0, "ssim": 0.0}
        n = 0
        for x, y in self.loaders["val"]:
            x, y = x.to(self.device), y.to(self.device)
            with torch.autocast(device_type=self.device.split(":")[0], enabled=self.use_amp):
                pred = self.model(x)
            pred = pred.float()
            tot["loss"] += self.loss_fn(pred, y).item() * len(y)
            tot["psnr"] += psnr(pred, y).sum().item()
            tot["mae"] += mae(pred, y).sum().item()
            tot["ssim"] += ssim(pred, y).sum().item()
            n += len(y)
        return {k: v / n for k, v in tot.items()}

    def save_checkpoint(self, val: dict) -> None:
        torch.save({"model_state": self.model.state_dict(), "config": self.cfg,
                    "val_psnr": val["psnr"], "val_ssim": val["ssim"], "val_mae": val["mae"]},
                   self.checkpoint_path)

    def _save_last(self, history: list, bad_epochs: int) -> None:
        torch.save({"model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "scheduler_state": self.scheduler.state_dict(),
                    "scaler_state": self.scaler.state_dict(), "history": history,
                    "bad_epochs": bad_epochs, "best_psnr": self.best_psnr}, self.last_path)

    def _load_last(self) -> tuple:
        ckpt = torch.load(self.last_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.best_psnr = ckpt["best_psnr"]
        return ckpt["history"], ckpt["bad_epochs"], len(ckpt["history"]) + 1
