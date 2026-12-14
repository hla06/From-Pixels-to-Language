"""Task 2.1 handlers behind `python -m src.cli ... --task colorization` (and `color-figures`).

Kept out of src/cli.py so that file only dispatches; the heavy imports happen inside the functions.
Colorization results go to their own folders (history_color, eval_color) because Task 1's `figures`
command reads every JSON in outputs/history and outputs/eval and expects classification fields.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

DEFAULT_COLOR_CHECKPOINT = "outputs/checkpoints/color_resnet50_finetune.pt"
HISTORY_DIR_COLOR = Path("outputs/history_color")
EVAL_DIR_COLOR = Path("outputs/eval_color")
FIGURES_DIR = Path("outputs/figures")
N_EXAMPLES = 6


def _figure_stem(name: str) -> str:
    """'color_<run>' without doubling the prefix when the run name already starts with it."""
    return name if name.startswith("color_") else f"color_{name}"


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _history_path(cfg: dict) -> Path:
    run = cfg.get("tracker", {}).get("run_name") or "colorizer"
    return Path(cfg.get("history_dir", str(HISTORY_DIR_COLOR))) / f"{run}.json"


def run_train_colorization(cfg: dict, loaders: dict | None = None) -> dict:
    """Build every piece from the config and run ColorizationTrainer.fit(); `loaders` can be injected (tests)."""
    from src.data.colorization_dataset import build_colorization_loaders
    from src.models.colorizer import build_colorizer
    from src.training.colorization_trainer import (
        ColorizationTrainer,
        build_color_optimizer,
    )
    from src.training.seed import set_seed
    from src.training.tracker import build_tracker
    from src.training.trainer import build_scheduler

    run = cfg.get("tracker", {}).get("run_name") or "colorizer"
    ckpt = Path(cfg.get("checkpoint_dir", "outputs/checkpoints")) / f"{run}.pt"
    hist_path = _history_path(cfg)
    last_ckpt = ckpt.with_name(f"{run}.last.pt")
    completion_path = ckpt.with_name(f"{run}.completed.json")

    # Identify the configuration of this run. Output folders are left out on purpose: moving the
    # results (e.g. to a Drive folder) must not make a finished run look like a different one.
    signature_cfg = {k: v for k, v in cfg.items()
                     if k not in ("resume", "checkpoint_dir", "history_dir")}
    signature = hashlib.sha256(
        json.dumps(signature_cfg, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    if cfg.get("resume"):
        # --resume never deletes results: a mismatch is reported and the user decides.
        if completion_path.exists():
            try:
                completed = json.loads(completion_path.read_text(encoding="utf-8"))
                history = json.loads(hist_path.read_text(encoding="utf-8"))
                valid = (ckpt.is_file() and isinstance(history, list) and history
                         and all(isinstance(h, dict) and "val_psnr" in h for h in history))
            except (OSError, ValueError, TypeError):
                completed, history, valid = {}, [], False
            if valid and completed.get("signature") == signature:
                print(f"resume: {ckpt} already completed, skipping")
                return {"best_val_psnr": max(h["val_psnr"] for h in history),
                        "history": history, "checkpoint": str(ckpt)}
            raise FileExistsError(
                f"{ckpt} was finished with a different config (or its history is missing). "
                "Nothing was deleted. Run without --resume to retrain and overwrite it, or "
                "change tracker.run_name to keep both.")
        if ckpt.is_file() and not last_ckpt.is_file():
            raise FileExistsError(
                f"{ckpt} exists but has no completion marker. Nothing was deleted. Run without "
                "--resume to retrain and overwrite it, or change tracker.run_name.")
        # otherwise: continue from <run>.last.pt if it exists, else start fresh
    else:
        # A deliberate fresh run must not reuse old results.
        for path in (completion_path, last_ckpt, ckpt, hist_path):
            path.unlink(missing_ok=True)

    set_seed(cfg["seed"])
    tracker = build_tracker(cfg)

    if loaders is None:
        loaders = build_colorization_loaders(cfg)

    model = build_colorizer(cfg)
    optimizer = build_color_optimizer(model, cfg)
    scheduler = build_scheduler(
        optimizer,
        cfg,
        steps_per_epoch=len(loaders["train"]),
    )
    device = "cpu" if cfg.get("smoke") else _device()

    trainer = ColorizationTrainer(
        model,
        loaders,
        optimizer,
        scheduler,
        tracker,
        device,
        cfg,
    )

    try:
        result = trainer.fit()
    finally:
        tracker.finish()

    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(
        json.dumps(result["history"], indent=2),
        encoding="utf-8",
    )

    completion_path.parent.mkdir(parents=True, exist_ok=True)
    completion_path.write_text(
        json.dumps(
            {
                "signature": signature,
                "checkpoint": str(ckpt),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return result


def _example_items(model, ds, idxs, device: str) -> list:
    from src.data.colorization_dataset import input_to_gray
    from src.evaluation.colorization_metrics import psnr

    xs, ys = zip(*[ds[int(i)] for i in idxs])
    x, y = torch.stack(xs), torch.stack(ys)

    with torch.no_grad():
        pred = model(x.to(device)).float().clamp(0, 1).cpu()

    p = psnr(pred, y)

    return [
        {
            "gray": input_to_gray(x[k])[0].numpy(),
            "pred": pred[k].permute(1, 2, 0).numpy(),
            "target": y[k].permute(1, 2, 0).numpy(),
            "psnr": float(p[k]),
        }
        for k in range(len(idxs))
    ]


def evaluate(args) -> int:
    """Test-set metrics of a colorizer checkpoint next to the gray baseline, plus example grids."""
    from src.config import load_config
    from src.data.colorization_dataset import load_colorization_data
    from src.evaluation.colorization_metrics import (
        evaluate_predictors,
        gray_baseline,
    )
    from src.models.colorizer import load_colorizer
    from src.visualization.colorization_plots import save_colorization_grid

    device = _device()
    model, ckpt_cfg = load_colorizer(args.checkpoint, device)

    cfg = (
        load_config(args.config) if args.config else ckpt_cfg
    )  # config only for data settings

    _, _, test_ds = load_colorization_data(cfg)

    loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["data"].get("num_workers", 0),
    )

    name = args.name or Path(args.checkpoint).stem

    res = evaluate_predictors(
        {name: model, "gray_baseline": gray_baseline},
        loader,
        device,
    )

    for key, val in res[name]["metrics"].items():
        base = res["gray_baseline"]["metrics"].get(key)
        print(
            f"{key}: {val:.4f}"
            + (f"   (gray baseline {base:.4f})" if base is not None else "")
        )

    EVAL_DIR_COLOR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR_COLOR / f"{name}.json"

    out.write_text(
        json.dumps(
            {
                "name": name,
                "metrics": res[name]["metrics"],
                "gray_baseline": res["gray_baseline"]["metrics"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"-> {out}")

    per_image = res[name]["psnr"]
    order = np.argsort(per_image)

    picks = {
        "samples": np.linspace(0, len(per_image) - 1, N_EXAMPLES).astype(int),
        "best": order[::-1][:N_EXAMPLES],
        "worst": order[:N_EXAMPLES],
    }

    for tag, idxs in picks.items():
        path = FIGURES_DIR / f"{_figure_stem(name)}_{tag}.png"

        save_colorization_grid(
            _example_items(model, test_ds, idxs, device),
            f"{name}: {tag}",
            str(path),
        )

        print(f"{tag}: {len(idxs)} examples -> {path}")

    return 0


BENCHMARK_MODELS = ("eccv16", "siggraph17")


def benchmark(args) -> int:
    """Run Zhang et al.'s pretrained colorizers on our test split with our metrics.

    Each model gets outputs/eval_color/zhang_<model>.json in the same format as `evaluate`, so
    `color-figures` puts them in the comparison table and bar chart next to our runs. With
    --checkpoint, a side-by-side grid (gray | ours | each benchmark | ground truth) on the same
    evenly spread test images is saved too.
    """
    from src.config import load_config
    from src.data.colorization_dataset import input_to_gray, load_colorization_data
    from src.evaluation.colorization_benchmark import build_benchmark_model
    from src.evaluation.colorization_metrics import evaluate_predictors, gray_baseline
    from src.visualization.colorization_plots import (
        save_colorization_grid,
        save_method_comparison_grid,
    )

    device = _device()
    ours, cfg = None, None
    if args.checkpoint:
        from src.models.colorizer import load_colorizer
        ours, cfg = load_colorizer(args.checkpoint, device)
    if args.config:
        cfg = load_config(args.config)  # data settings only
    if cfg is None:
        print("error: color-benchmark needs --config or --checkpoint (for the data settings)",
              file=sys.stderr)
        return 2

    _, _, test_ds = load_colorization_data(cfg)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=cfg["train"]["batch_size"],
                                         num_workers=cfg["data"].get("num_workers", 0))
    predictors = {f"zhang_{m}": build_benchmark_model(m).to(device) for m in args.models}
    res = evaluate_predictors({**predictors, "gray_baseline": gray_baseline}, loader, device)

    EVAL_DIR_COLOR.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(test_ds) - 1, N_EXAMPLES).astype(int)
    for name, model in predictors.items():
        metrics = res[name]["metrics"]
        print(f"{name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        out = EVAL_DIR_COLOR / f"{name}.json"
        out.write_text(json.dumps({"name": name, "metrics": metrics,
                                   "gray_baseline": res["gray_baseline"]["metrics"]}, indent=2),
                       encoding="utf-8")
        print(f"-> {out}")
        save_colorization_grid(_example_items(model, test_ds, idxs, device), f"{name}: samples",
                               str(FIGURES_DIR / f"color_{name}_samples.png"))

    xs, ys = zip(*[test_ds[int(i)] for i in idxs])
    x, y = torch.stack(xs), torch.stack(ys)

    def run(model):
        with torch.no_grad():
            return model(x.to(device)).float().clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()

    rows = {"grayscale input": list(input_to_gray(x)[:, 0].numpy())}
    if ours is not None:
        rows["ours (" + Path(args.checkpoint).stem + ")"] = list(run(ours))
    for name, model in predictors.items():
        rows[name] = list(run(model))
    rows["ground truth"] = list(y.permute(0, 2, 3, 1).numpy())
    path = FIGURES_DIR / "color_benchmark_comparison.png"
    save_method_comparison_grid(rows, str(path), "same test images, every method")
    print(f"comparison grid -> {path}")
    return 0


def predict(args) -> int:
    """Colorize one image file (colour photos are converted to gray first; gray photos work too)."""
    from PIL import Image

    from src.data.colorization_dataset import (
        build_pair_transform,
        input_to_gray,
    )
    from src.models.colorizer import load_colorizer

    image, ckpt = Path(args.image), Path(args.checkpoint)

    for what, p in (("image", image), ("checkpoint", ckpt)):
        if not p.is_file():
            print(
                f"error: {what} not found: {p}. Check --image / --checkpoint "
                f"(default checkpoint: {DEFAULT_COLOR_CHECKPOINT}).",
                file=sys.stderr,
            )
            return 2

    device = _device()
    model, cfg = load_colorizer(str(ckpt), device)
    size = cfg.get("data", {}).get("image_size", 224)

    with Image.open(image) as im:
        was_color = im.mode not in ("L", "LA", "1")
        inp, crop = build_pair_transform(False, size)(im)

    with torch.no_grad():
        pred = model(inp.unsqueeze(0).to(device)).squeeze(0).float().clamp(0, 1).cpu()

    def to_img(t):
        """Convert a [3,H,W] tensor in [0,1] to HxWx3 uint8."""
        return (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    gray = input_to_gray(inp).expand(3, -1, -1)
    panels = [to_img(gray), to_img(pred)] + ([to_img(crop)] if was_color else [])

    out = (
        Path(args.out)
        if args.out
        else Path("outputs/predictions") / f"{image.stem}_colorized_panel.png"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(out)

    alone = out.with_name(out.stem + "_only" + out.suffix)
    Image.fromarray(to_img(pred)).save(alone)

    print(
        f"{'gray | colorized | original' if was_color else 'gray | colorized'} -> {out}"
    )
    print(f"colorized image only -> {alone}")

    return 0


def make_figures(args) -> int:
    """Training curves and the run comparison from whatever history_color / eval_color files exist."""
    from src.visualization.colorization_plots import (
        plot_color_comparison,
        plot_color_curves,
    )

    def load(directory: Path) -> dict:
        return {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(directory.glob("*.json"))
        }

    histories = load(HISTORY_DIR_COLOR)
    evals = load(EVAL_DIR_COLOR)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if histories:
        plot_color_curves(
            histories,
            FIGURES_DIR / "color_training_curves.png",
        )
    else:
        print("skip color_training_curves: no files in", HISTORY_DIR_COLOR)

    if evals:
        results = {
            n: {
                **e["metrics"],
                "colorfulness_target": e["metrics"]["colorfulness_target"],
            }
            for n, e in evals.items()
        }

        first = next(iter(evals.values()))
        results["gray_baseline"] = first["gray_baseline"]

        plot_color_comparison(
            results,
            FIGURES_DIR / "color_comparison.png",
        )

        lines = [
            "| run | PSNR (dB) | MAE (0-255) | SSIM | colorfulness |",
            "|---|---|---|---|---|",
        ]

        lines += [
            f"| {n} | {m['psnr']:.2f} | {m['mae_255']:.2f} | "
            f"{m['ssim']:.4f} | {m['colorfulness']:.1f} |"
            for n, m in results.items()
        ]

        lines.append(
            f"| ground truth | - | - | - | "
            f"{first['metrics']['colorfulness_target']:.1f} |"
        )

        (FIGURES_DIR / "color_results.md").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

    else:
        print("skip color_comparison: no files in", EVAL_DIR_COLOR)

    print(f"figures -> {FIGURES_DIR}")
    return 0
