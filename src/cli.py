"""Command line entry point: `python -m src.cli <command> ...`.

One handler per subcommand, looked up in HANDLERS, so a later task only replaces one function.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

from src.config import load_config
from src.data.cub_dataset import build_loaders, load_cub
from src.models.classifier import Classifier
from src.models.registry import build_encoder
from src.training.seed import set_seed
from src.training.tracker import build_tracker
from src.training.trainer import Trainer, build_optimizer, build_scheduler

TASKS = ["classification", "colorization", "caption"]
DEFAULT_EDA_CONFIG = "configs/scratch_cnn.yaml"  # eda only needs seed and data settings
SMOKE_SUBSET, SMOKE_BATCH = 32, 8
DEFAULT_TUNE_CONFIG = "configs/tune_resnet18.yaml"
TUNING_DIR = Path("outputs/tuning")
HISTORY_DIR = Path("outputs/history")
EVAL_DIR = Path("outputs/eval")
FIGURES_DIR = Path("outputs/figures")
DEFAULT_CHECKPOINT = "outputs/checkpoints/resnet50_finetune.pt"  # the final model (report, Section 14)
BENCHMARK_CONFIG = Path("configs/benchmark.yaml")


def _history_path(cfg: dict) -> Path:
    run_name = cfg.get("tracker", {}).get("run_name") or "run"
    return Path(cfg.get("history_dir", str(HISTORY_DIR))) / f"{run_name}.json"


def _finished_result(cfg: dict) -> dict | None:
    """With cfg['resume'], a run whose history file and best checkpoint exist counts as done."""
    if not cfg.get("resume"):
        return None
    run_name = cfg.get("tracker", {}).get("run_name")
    ckpt = Path(cfg.get("checkpoint_dir", "outputs/checkpoints")) / (
        f"{run_name}.pt" if run_name else "best.pt")
    hist = _history_path(cfg)
    if not (ckpt.exists() and hist.exists()):
        return None
    history = json.loads(hist.read_text(encoding="utf-8"))
    return {"best_val_acc": max(h["val_acc"] for h in history), "history": history,
            "checkpoint": str(ckpt)}


def run_train(cfg: dict, loaders: dict | None = None) -> dict:
    """Build every piece from the config and run Trainer.fit(); `loaders` can be injected (tests)."""
    done = _finished_result(cfg)
    if done is not None:
        print(f"resume: {done['checkpoint']} already trained, skipping")
        return done
    set_seed(cfg["seed"])
    tracker = build_tracker(cfg)
    class_names = None
    if loaders is None:
        cfg["data"].setdefault("batch_size", cfg["train"]["batch_size"])
        _, _, _, class_names = load_cub(cfg)  # only for names; loaders are built next
        loaders = build_loaders(cfg)
    num_classes = cfg["data"].get("num_classes", 200)
    enc = cfg["encoder"]
    encoder = build_encoder(enc["name"], pretrained=enc["pretrained"], freeze=enc["freeze"])
    model = Classifier(encoder, num_classes=num_classes, dropout=cfg["train"]["dropout"])
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(loaders["train"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.get("smoke"):
        device = "cpu"
    trainer = Trainer(model, loaders, optimizer, scheduler, tracker, device, cfg,
                      class_names=class_names)
    try:
        result = trainer.fit()
    finally:
        tracker.finish()  # no-op if fit() already finished; closes the W&B run after a crash
    hist = _history_path(cfg)
    hist.parent.mkdir(parents=True, exist_ok=True)
    hist.write_text(json.dumps(result["history"], indent=2),
                                                  encoding="utf-8")
    return result


def apply_smoke(cfg: dict) -> dict:
    """Shrink a config to a CPU-friendly pipeline check: 32 images, 1 epoch, no tracking."""
    cfg["smoke"] = True
    cfg["data"].update(subset=SMOKE_SUBSET, batch_size=SMOKE_BATCH, num_workers=0)
    cfg["train"].update(epochs=1, patience=1, batch_size=SMOKE_BATCH)
    cfg["tracker"] = {"name": "null", "run_name": "smoke"}
    cfg["checkpoint_dir"] = "outputs/smoke"
    cfg["history_dir"] = "outputs/smoke"  # smoke runs must not show up in the training curves
    return cfg


def cmd_eda(args) -> int:
    from src.visualization.eda_plots import run_eda
    run_eda(load_config(args.config))
    return 0


def cmd_train(args) -> int:
    if args.task == "caption":
        from src.train_transformer import main as train_caption_main

        config_path = args.config or "configs/transformer_captioning.yaml"
        train_caption_main(["--config", config_path])
        return 0

    cfg = load_config(args.config)
    cfg["resume"] = args.resume

    if args.smoke:
        apply_smoke(cfg)

    if args.task == "colorization":
        from src.colorization_cli import run_train_colorization
        try:
            result = run_train_colorization(cfg)
        except FileExistsError as e:  # --resume found results it must not delete
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"best_val_psnr={result['best_val_psnr']:.2f} checkpoint={result['checkpoint']}")
        return 0

    result = run_train(cfg)
    print(
        f"best_val_acc={result['best_val_acc']:.4f} "
        f"checkpoint={result['checkpoint']}"
    )
    return 0


def cmd_tune(args) -> int:
    from src.training.samplers import GridSampler, RandomSampler
    from src.training.tuner import Tuner
    cfg = load_config(args.config)
    cfg["resume"] = args.resume
    tuning = cfg.pop("tuning")  # search spaces are not part of a training run's config
    if args.method == "grid":
        sampler = GridSampler(tuning["grid"])
    else:
        sampler = RandomSampler(tuning["random"], tuning["n_trials"], cfg["seed"])
    done_trials, done_scores = [], []

    def remember(params, score):
        done_trials.append(params)
        done_scores.append(score)

    tuner = Tuner(cfg, sampler, args.method, lambda c: run_train(c)["best_val_acc"],
                  epochs_per_trial=tuning["epochs_per_trial"], on_trial=remember)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    try:
        result = tuner.run()
    except Exception:
        # keep the finished trials: a crash on trial N must not lose trials 1..N-1
        partial = TUNING_DIR / f"{args.method}.partial.json"
        partial.write_text(json.dumps({"method": args.method, "scores": done_scores,
                                       "trials": done_trials}, indent=2), encoding="utf-8")
        print(f"tuning failed; {len(done_scores)} finished trials saved to {partial}",
              file=sys.stderr)
        raise
    path = TUNING_DIR / f"{args.method}.json"
    path.write_text(json.dumps(dataclasses.asdict(result), indent=2), encoding="utf-8")
    print(f"{args.method}: best_score={result.best_score:.4f} params={result.best_params} "
          f"trials={result.n_trials} seconds={result.seconds:.0f} -> {path}")
    return 0

def _predict_caption(args) -> int:
    import yaml
    from PIL import Image

    from src.data.transforms import build_transforms
    from src.data.vocabulary import Vocabulary
    from src.models.spatial_caption_encoder import load_spatial_caption_encoder
    from src.models.transformer_captioner import TransformerCaptioner

    # Load Transformer configuration.
    config_path = args.config or "configs/transformer_captioning.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    # Select device.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Resolve checkpoint paths.
    checkpoint_path = args.checkpoint

    if checkpoint_path is None or checkpoint_path == DEFAULT_CHECKPOINT:
        checkpoint_path = "outputs/checkpoints/best_transformer_captioner.pt"

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    encoder_path = Path(cfg["encoder"]["checkpoint_path"])

    if not encoder_path.exists():
        raise FileNotFoundError(encoder_path)

    # Load trained Transformer checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    # Use the positional embedding length stored in the checkpoint.
    checkpoint_max_length = checkpoint["model_state"][
          "position_embedding.weight"
    ].shape[0]

    print(f"Checkpoint max length: {checkpoint_max_length}")
    

    # Restore vocabulary from the checkpoint.
    vocabulary = Vocabulary(
        min_freq=cfg["vocabulary"]["min_freq"]
    )

    vocabulary.word_to_idx = checkpoint["vocabulary"]
    vocabulary.idx_to_word = {
        int(idx): word
        for word, idx in vocabulary.word_to_idx.items()
    }

    # Load frozen spatial encoder.
    spatial_encoder = load_spatial_caption_encoder(
        checkpoint_path=str(encoder_path),
        device=device,
    )

    # Recreate the Transformer architecture.
    model_cfg = cfg["transformer"]

    model = TransformerCaptioner(
        spatial_encoder=spatial_encoder,
        vocab_size=len(vocabulary),
        feature_dim=cfg["encoder"]["feature_dim"],
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        max_length=checkpoint_max_length,
        pad_idx=model_cfg["pad_idx"],
    )

    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()

    # Preprocess the input image.
    transform = build_transforms(
        train=False,
        image_size=cfg["data"]["image_size"],
    )

    with Image.open(args.image) as image:
        image_tensor = transform(image).unsqueeze(0).to(device)

    # Generate caption.
    generated_tokens = model.generate(
        image_tensor,
        start_token_id=vocabulary.word_to_idx[Vocabulary.START_TOKEN],
        end_token_id=vocabulary.word_to_idx[Vocabulary.END_TOKEN],
        max_length=checkpoint_max_length,
    )

    caption = vocabulary.decode(
        generated_tokens[0].cpu().tolist()
    )

    print(f"Generated caption: {caption}")

    return 0


def cmd_predict(args) -> int:
    try:
        if args.task == "caption":
            return _predict_caption(args)

        return _predict(args)

    except FileNotFoundError as e:
        print(
            f"error: {e.filename or e}. Check --image / --checkpoint.",
            file=sys.stderr,
        )
        return 2


def _predict(args) -> int:
    if args.task == "colorization":
        from src.colorization_cli import DEFAULT_COLOR_CHECKPOINT, predict
        if args.checkpoint == DEFAULT_CHECKPOINT:  # the classification default does not apply here
            args.checkpoint = DEFAULT_COLOR_CHECKPOINT
        return predict(args)
    from src.evaluation.evaluate import predict_image
    for name, prob in predict_image(args.image, args.checkpoint, topk=args.topk):
        print(f"{prob:.4f}  {name}")
    if args.gradcam_out:
        from PIL import Image
        from src.data.transforms import build_transforms
        from src.training.trainer import load_checkpoint
        from src.visualization.gradcam import GradCAM, denormalize, overlay
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        size = ckpt["config"].get("data", {}).get("image_size", 224)
        model = load_checkpoint(args.checkpoint)
        with Image.open(args.image) as im:
            x = build_transforms(False, size)(im.convert("RGB")).unsqueeze(0)
        cam = GradCAM(model, model.encoder.gradcam_layer())
        try:
            heat = cam(x)
        finally:
            cam.close()
        Path(args.gradcam_out).parent.mkdir(parents=True, exist_ok=True)
        overlay(denormalize(x[0]), heat).save(args.gradcam_out)
        print(f"Grad-CAM overlay -> {args.gradcam_out}")
    return 0


def _test_run(args):
    """Run a checkpoint over the test split. Returns (model, test_ds, class_names, result)."""
    from src.evaluation.evaluate import evaluate
    from src.training.trainer import load_checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = load_config(args.config) if args.config else ckpt["config"]  # config only for data settings
    batch_size = cfg["data"].get("batch_size", cfg["train"]["batch_size"])
    _, _, test_ds, _ = load_cub(cfg)
    model = load_checkpoint(args.checkpoint, device=device)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size,
                                         num_workers=cfg["data"].get("num_workers", 0))
    return model, test_ds, ckpt["class_names"], evaluate(model, loader, device)


def cmd_evaluate(args) -> int:
    if getattr(args, "task", "classification") == "colorization":
        from src.colorization_cli import evaluate as evaluate_colorization
        return evaluate_colorization(args)
    from src.evaluation.metrics import compute_metrics, confusion, most_confused_pairs
    _, _, names, res = _test_run(args)
    metrics = compute_metrics(res["y_true"], res["y_pred"], res["logits"], len(names))
    pairs = most_confused_pairs(confusion(res["y_true"], res["y_pred"], len(names)))
    named = [{"true": names[t], "pred": names[p], "count": c} for t, p, c in pairs]
    name = args.name or Path(args.checkpoint).stem
    for key, val in metrics.items():
        print(f"{key}: {val:.4f}")
    print("most confused pairs (true -> predicted, count):")
    for p in named:
        print(f"  {p['true']} -> {p['pred']}: {p['count']}")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"{name}.json"
    out.write_text(json.dumps({"name": name, "metrics": metrics, "class_names": list(names),
                               "y_true": res["y_true"].tolist(), "y_pred": res["y_pred"].tolist(),
                               "most_confused_pairs": named}, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


def cmd_gradcam(args) -> int:
    from src.evaluation.evaluate import select_gradcam_examples
    from src.visualization.gradcam import GradCAM, denormalize, save_example_grid
    model, test_ds, names, res = _test_run(args)
    probs = torch.softmax(torch.from_numpy(res["logits"]), dim=1).numpy()
    picks = select_gradcam_examples(res["y_true"], res["y_pred"], probs)
    stem = Path(args.checkpoint).stem
    device = next(model.parameters()).device
    cam = GradCAM(model, model.encoder.gradcam_layer())
    try:
        for category, idxs in picks.items():
            items = []
            for i in idxs:
                x, _ = test_ds[i]
                pred = int(res["y_pred"][i])
                items.append({"image": denormalize(x), "cam": cam(x.unsqueeze(0).to(device)),
                              "true": names[res["y_true"][i]], "pred": names[pred],
                              "conf": float(probs[i, pred])})
            path = Path(args.out) / f"gradcam_{stem}_{category}.png"
            save_example_grid(items, f"{stem}: {category}", str(path))
            print(f"{category}: {len(items)} examples -> {path}")
    finally:
        cam.close()
    return 0


def _load_jsons(directory: Path) -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(Path(directory).glob("*.json"))
            if not p.stem.endswith(".partial")}  # partial tuning dumps are not full results


def cmd_fetch_checkpoints(args) -> int:
    from src.training.fetch import FINAL_RUNS, fetch_checkpoints
    failed = fetch_checkpoints(args.names or FINAL_RUNS, args.dest, project=args.project)
    if failed:
        print(f"missing: {', '.join(failed)} (retrain these with --resume)", file=sys.stderr)
    return 1 if failed else 0


def cmd_fetch_history(args) -> int:
    from src.training.fetch import FINAL_RUNS, fetch_histories
    failed = fetch_histories(args.names or FINAL_RUNS, args.dest, project=args.project)
    if failed:
        print(f"missing: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def cmd_figures(args) -> int:
    """Build every comparison figure from whatever result files exist; skip the rest."""
    import yaml
    from src.evaluation.benchmark import benchmark_table
    from src.evaluation.metrics import confusion
    from src.training.tuner import TuneResult
    from src.visualization import comparison as cmp
    out = Path(FIGURES_DIR)
    out.mkdir(parents=True, exist_ok=True)
    histories, evals, tuning = (_load_jsons(d) for d in (HISTORY_DIR, EVAL_DIR, TUNING_DIR))

    def skip(what):
        print(f"skip {what}: no input files")

    if evals:
        cmp.plot_model_comparison({n: e["metrics"] for n, e in evals.items()},
                                  out / "model_comparison.png")
    else:
        skip("model_comparison")
    if histories:
        cmp.plot_training_curves(histories, out / "training_curves.png")
        cmp.plot_curves_grid(histories, out / "training_curves_grid.png")
        if evals:
            cmp.write_selection_table(histories, evals, out / "selection")
    else:
        skip("training_curves")
    if tuning:
        cmp.plot_tuning_comparison({m: TuneResult(**r) for m, r in tuning.items()},
                                   out / "tuning_comparison.png")
    else:
        skip("tuning_comparison")
    for name, e in evals.items():
        names = e.get("class_names")
        if not names:
            print(f"skip confused_pairs/per_class_f1 for {name}: eval json has no class_names")
            continue
        cm = confusion(e["y_true"], e["y_pred"], len(names))
        cmp.plot_confused_pairs(cm, names, out / f"confused_pairs_{name}.png")
        cmp.plot_per_class_f1(e["y_true"], e["y_pred"], names, out / f"per_class_f1_{name}.png")
    published = []
    if Path(BENCHMARK_CONFIG).exists():
        cfg = yaml.safe_load(Path(BENCHMARK_CONFIG).read_text(encoding="utf-8")) or {}
        published = cfg.get("published") or []
    ours = {n: 100 * e["metrics"]["accuracy"] for n, e in evals.items()}  # percent, like published
    if ours or published:
        df = benchmark_table(ours, published)
        df.to_csv(out / "benchmark.csv", index=False)
        lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
        (out / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        skip("benchmark")
    print(f"figures -> {out}")
    return 0


def cmd_caption_figures(args) -> int:
    """Recompute caption metrics from the saved predictions and draw the captioning figures."""
    from src.evaluation.caption_metrics import evaluate_captions
    from src.visualization import caption_plots as cp
    out = Path(args.out)
    eval_path, history_path = Path(args.eval), Path(args.history)
    if not eval_path.exists():
        print(f"missing: {eval_path}", file=sys.stderr)
        return 2
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    preds, refs = data["predictions"], data["references"]
    # Older eval files hold raw references (punctuation, capitals); clean them like the training captions.
    from src.data.captions import clean_caption
    refs = [[clean_caption(r) for r in image_refs] for image_refs in refs]
    fresh = evaluate_captions(preds, refs)
    print(f"{'metric':<24}{'stored':>10}{'cleaned refs':>14}")
    for name, value in fresh.items():
        stored = data.get("metrics", {}).get(name)
        print(f"{name:<24}{'-' if stored is None else format(stored, '.4f'):>10}{value:>14.4f}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "caption_metrics_recomputed.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
    if history_path.exists():
        cp.plot_caption_loss_curves(json.loads(history_path.read_text(encoding="utf-8")),
                                    out / "caption_loss_curves.png")
    else:
        print(f"skip loss curves: {history_path} not found")
    from src.data.cub_dataset import _load_hf
    _, test_hf, _ = _load_hf()
    if len(test_hf) != len(preds):
        print(f"test split has {len(test_hf)} images but {len(preds)} predictions", file=sys.stderr)
        return 2
    idx = cp.pick_example_indices(len(preds), args.n, args.seed)
    cp.plot_caption_examples([test_hf[i]["image"] for i in idx], [preds[i] for i in idx],
                             [refs[i] for i in idx], out / "caption_examples.png")
    print(f"caption figures -> {out}")
    return 0


def cmd_color_benchmark(args) -> int:
    from src.colorization_cli import benchmark
    return benchmark(args)


def cmd_color_figures(args) -> int:
    from src.colorization_cli import make_figures
    return make_figures(args)


HANDLERS = {
    "eda": cmd_eda,
    "train": cmd_train,
    "tune": cmd_tune,
    "predict": cmd_predict,
    "evaluate": cmd_evaluate,
    "gradcam": cmd_gradcam,
    "figures": cmd_figures,
    "caption-figures": cmd_caption_figures,
    "fetch-checkpoints": cmd_fetch_checkpoints,
    "fetch-history": cmd_fetch_history,
    "color-figures": cmd_color_figures,
    "color-benchmark": cmd_color_benchmark,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in HANDLERS:
        p = sub.add_parser(name)
        p.add_argument("--config", default=DEFAULT_EDA_CONFIG if name == "eda" else None)
        if name in ("train", "predict", "evaluate"):
            p.add_argument("--task", choices=TASKS, default="classification")
        if name == "color-benchmark":
            from src.colorization_cli import BENCHMARK_MODELS
            p.add_argument("--checkpoint", help="our colorizer, for the side-by-side grid")
            p.add_argument("--models", nargs="+", choices=BENCHMARK_MODELS,
                           default=list(BENCHMARK_MODELS))
        if name in ("predict", "evaluate", "gradcam"):
            p.add_argument("--checkpoint", required=name != "predict",
                           default=DEFAULT_CHECKPOINT if name == "predict" else None)
        if name == "tune":
            p.set_defaults(config=DEFAULT_TUNE_CONFIG)
            p.add_argument("--method", choices=["grid", "random"], default="grid")
        if name == "train":
            p.add_argument("--smoke", action="store_true")
        if name in ("train", "tune"):
            p.add_argument("--resume", action="store_true",
                           help="skip finished runs and continue an interrupted one")
        if name == "predict":
            p.add_argument("--image", required=True)
            p.add_argument("--topk", type=int, default=5)
            p.add_argument("--gradcam-out")
            p.add_argument("--out", help="colorization: where to save the gray | colorized panel")
        if name == "evaluate":
            p.add_argument("--name")
        if name in ("fetch-checkpoints", "fetch-history"):
            p.add_argument("--names", nargs="*", help="run names (default: all nine final runs)")
            p.add_argument("--dest", default="outputs/checkpoints" if name == "fetch-checkpoints"
                           else str(HISTORY_DIR))
            p.add_argument("--project", default="pixels-to-language")
        if name == "gradcam":
            p.add_argument("--out", default=str(FIGURES_DIR))
        if name == "caption-figures":
            p.add_argument("--out", default=str(FIGURES_DIR))
            p.add_argument("--eval", default=str(EVAL_DIR / "transformer_captioning.json"))
            p.add_argument("--history", default=str(HISTORY_DIR / "transformer_captioning.json"))
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:  # argparse exits on bad input; return its code instead
        return e.code if isinstance(e.code, int) else 2
    return HANDLERS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
