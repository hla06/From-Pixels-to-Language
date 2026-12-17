"""Task 2.1 colorization: dataset pairs, U-Net, metrics, trainer, CLI and the benchmark wrapper.

Everything runs on CPU with tiny synthetic data; nothing downloads CUB or pretrained weights.
"""
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.cli import main
from src.data.colorization_dataset import build_pair_transform, input_to_gray
from src.evaluation import colorization_metrics as cm
from src.evaluation.colorization_benchmark import (
    ZhangPredictor,
    gray_to_lightness,
    lab_to_rgb,
    rgb_to_lab,
)
from src.models.colorizer import Colorizer, build_colorizer, load_colorizer
from src.models.registry import build_encoder


def _cfg(tmp_path, encoder="scratch_cnn", **train):
    t = {"epochs": 1, "patience": 1, "lr_encoder": 1e-3, "lr_decoder": 1e-3,
         "weight_decay": 1e-4, "batch_size": 2, "loss": "l1", **train}
    return {"seed": 0, "checkpoint_dir": str(tmp_path / "ck"), "history_dir": str(tmp_path / "hist"),
            "encoder": {"name": encoder, "pretrained": False, "checkpoint": None, "freeze": False},
            "data": {"image_size": 64, "num_workers": 0}, "train": t,
            "tracker": {"name": "null", "run_name": "color_tiny"}}


class _Pairs(Dataset):
    def __init__(self, n, size=64):
        g = torch.Generator().manual_seed(0)
        self.y = torch.rand(n, 3, size, size, generator=g)
        self.t = build_pair_transform(False, size)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.fromarray((self.y[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        return self.t(img)


# ---------------------------------------------------------------- data


def test_pair_transform_input_is_gray_of_target():
    img = Image.fromarray(np.random.RandomState(0).randint(0, 255, (80, 100, 3), dtype=np.uint8))
    x, y = build_pair_transform(True, 64)(img)
    assert x.shape == y.shape == (3, 64, 64)
    assert 0 <= y.min() and y.max() <= 1
    gray = input_to_gray(x)[0]
    # ITU-R 601 luma of the (cropped, flipped) target: input and target show the same pixels
    luma = 0.299 * y[0] + 0.587 * y[1] + 0.114 * y[2]
    assert torch.allclose(gray, luma, atol=2 / 255)


# ---------------------------------------------------------------- model


@pytest.mark.parametrize("name", ["scratch_cnn", "resnet18", "resnet50"])
def test_colorizer_output_shape_and_range(name):
    model = Colorizer(build_encoder(name, pretrained=False)).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 3, 64, 64)
    assert 0 <= out.min() and out.max() <= 1


def test_frozen_encoder_gets_no_gradient():
    model = Colorizer(build_encoder("scratch_cnn", pretrained=False, freeze=True))
    model.train()
    model(torch.randn(2, 3, 32, 32)).mean().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None for p in model.out.parameters())


def test_encoder_without_feature_maps_is_rejected():
    with pytest.raises((ValueError, NotImplementedError)):
        Colorizer(build_encoder("efficientnet_b0", pretrained=False))


def test_task1_encoder_weights_are_loaded(tmp_path):
    from src.models.classifier import Classifier
    from src.models.colorizer import load_encoder_weights
    clf = Classifier(build_encoder("scratch_cnn", pretrained=False), num_classes=3)
    path = tmp_path / "cls.pt"
    torch.save({"model_state": clf.state_dict()}, path)
    enc = build_encoder("scratch_cnn", pretrained=False)
    load_encoder_weights(enc, str(path))
    for (k, a), b in zip(enc.state_dict().items(), clf.encoder.state_dict().values()):
        assert torch.equal(a, b), k


# ---------------------------------------------------------------- metrics


def test_metrics_perfect_and_gray_baseline():
    y = torch.rand(2, 3, 32, 32)
    assert torch.all(cm.psnr(y, y) > 90)
    assert torch.allclose(cm.mae(y, y), torch.zeros(2))
    assert torch.allclose(cm.ssim(y, y), torch.ones(2), atol=1e-4)
    gray = torch.rand(2, 1, 8, 8).expand(-1, 3, -1, -1)
    assert torch.allclose(cm.colorfulness(gray), torch.zeros(2), atol=1e-3)


def test_psnr_matches_definition():
    y = torch.zeros(1, 3, 4, 4)
    assert cm.psnr(y + 0.1, y).item() == pytest.approx(20.0, abs=1e-4)  # MSE 0.01 -> 20 dB


# ---------------------------------------------------------------- training + CLI


def test_train_evaluate_predict_roundtrip(tmp_path, monkeypatch, capsys):
    import src.colorization_cli as ccli
    from src.colorization_cli import run_train_colorization
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    loaders = {k: DataLoader(_Pairs(4), batch_size=2) for k in ("train", "val", "test")}
    out = run_train_colorization(cfg, loaders=loaders)
    assert out["history"][0]["epoch"] == 1 and "val_psnr" in out["history"][0]
    hist = json.loads((tmp_path / "hist" / "color_tiny.json").read_text())
    assert hist and "val_ssim" in hist[0]

    model, stored = load_colorizer(out["checkpoint"])
    assert isinstance(model, Colorizer) and stored["encoder"]["name"] == "scratch_cnn"

    monkeypatch.setattr(ccli, "EVAL_DIR_COLOR", tmp_path / "eval")
    monkeypatch.setattr(ccli, "FIGURES_DIR", tmp_path / "fig")
    monkeypatch.setattr("src.data.colorization_dataset.load_colorization_data",
                        lambda cfg: (None, None, _Pairs(6)))
    assert main(["evaluate", "--task", "colorization", "--checkpoint", out["checkpoint"]]) == 0
    res = json.loads((tmp_path / "eval" / "color_tiny.json").read_text())
    assert res["metrics"]["n_images"] == 6 and "gray_baseline" in res
    # figure names are not prefixed twice (was color_color_<run>_samples.png)
    assert (tmp_path / "fig" / "color_tiny_samples.png").exists()
    assert not list((tmp_path / "fig").glob("color_color_*"))

    img = tmp_path / "bird.png"
    Image.new("RGB", (90, 70), "red").save(img)
    panel = tmp_path / "panel.png"
    assert main(["predict", "--task", "colorization", "--image", str(img),
                 "--checkpoint", out["checkpoint"], "--out", str(panel)]) == 0
    assert Image.open(panel).size == (64 * 3, 64)  # gray | colorized | original


def test_ssim_loss_option(tmp_path):
    from src.training.colorization_trainer import build_loss
    loss = build_loss({"loss": "l1_ssim", "ssim_weight": 0.2})
    y = torch.rand(2, 3, 32, 32)
    assert loss(y, y).item() == pytest.approx(0.0, abs=1e-4)
    with pytest.raises(ValueError):
        build_loss({"loss": "nope"})


def test_colorization_configs_build(tmp_path):
    import glob
    from src.config import load_config
    paths = sorted(glob.glob("configs/colorization/*.yaml"))
    assert len(paths) == 5
    for p in paths:
        cfg = load_config(p)
        assert cfg["tracker"]["run_name"] == p.replace("\\", "/").split("/")[-1][:-5]
        cfg["encoder"]["checkpoint"] = None  # Task 1 weights are not in the repo
        build_colorizer(cfg)


# ---------------------------------------------------------------- benchmark


def test_lab_roundtrip_and_reference_values():
    rgb = torch.rand(2, 3, 16, 16)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-4)
    white = rgb_to_lab(torch.ones(1, 3, 1, 1)).flatten()
    assert torch.allclose(white, torch.tensor([100.0, 0.0, 0.0]), atol=0.05)
    red = rgb_to_lab(torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1)).flatten()
    assert torch.allclose(red, torch.tensor([53.24, 80.09, 67.20]), atol=0.1)  # standard sRGB red


def test_gray_lightness_matches_lab_of_gray_rgb():
    g = torch.rand(1, 1, 8, 8)
    assert torch.allclose(gray_to_lightness(g), rgb_to_lab(g.expand(-1, 3, -1, -1))[:, :1], atol=1e-3)


@pytest.mark.parametrize("name", ["eccv16", "siggraph17"])
def test_zhang_wrapper_shapes_and_keeps_lightness(name):
    from src.models.zhang_colorizers import ZHANG_MODELS
    pred = ZhangPredictor(ZHANG_MODELS[name](pretrained=False))
    x, _ = build_pair_transform(False, 64)(Image.new("RGB", (64, 64), (120, 60, 30)))
    out = pred(x.unsqueeze(0))
    assert out.shape == (1, 3, 64, 64) and 0 <= out.min() and out.max() <= 1
    # ab-only models keep the input lightness (up to gamut clipping)
    L_in = gray_to_lightness(input_to_gray(x.unsqueeze(0)))
    assert (rgb_to_lab(out)[:, :1] - L_in).abs().median() < 1.0


def test_color_benchmark_command(tmp_path, monkeypatch):
    import src.colorization_cli as ccli
    import src.evaluation.colorization_benchmark as cb
    from src.models.zhang_colorizers import eccv16
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ccli, "EVAL_DIR_COLOR", tmp_path / "eval")
    monkeypatch.setattr(ccli, "FIGURES_DIR", tmp_path / "fig")
    monkeypatch.setattr("src.data.colorization_dataset.load_colorization_data",
                        lambda cfg: (None, None, _Pairs(6)))
    monkeypatch.setattr(cb, "build_benchmark_model",
                        lambda name, pretrained=True: ZhangPredictor(eccv16(pretrained=False)))
    cfg_path = tmp_path / "c.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path)))
    assert main(["color-benchmark", "--config", str(cfg_path), "--models", "eccv16"]) == 0
    res = json.loads((tmp_path / "eval" / "zhang_eccv16.json").read_text())
    assert res["metrics"]["n_images"] == 6
    assert (tmp_path / "fig" / "color_benchmark_comparison.png").exists()


def test_resume_skips_finished_run_and_never_deletes(tmp_path, monkeypatch):
    from src.colorization_cli import run_train_colorization
    monkeypatch.chdir(tmp_path)
    loaders = {k: DataLoader(_Pairs(4), batch_size=2) for k in ("train", "val", "test")}
    cfg = _cfg(tmp_path)
    out = run_train_colorization(cfg, loaders=loaders)
    ckpt = out["checkpoint"]

    moved = {**cfg, "resume": True, "checkpoint_dir": cfg["checkpoint_dir"]}
    again = run_train_colorization(moved, loaders=loaders)  # same run: skipped
    assert again["checkpoint"] == ckpt

    changed = {**moved, "train": {**cfg["train"], "lr_decoder": 5e-4}}
    with pytest.raises(FileExistsError):
        run_train_colorization(changed, loaders=loaders)
    assert torch.load(ckpt, map_location="cpu")  # still there
