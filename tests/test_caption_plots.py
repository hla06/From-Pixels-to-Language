from PIL import Image

from src.visualization.caption_plots import (
    pick_example_indices,
    plot_caption_examples,
    plot_caption_loss_curves,
)


def test_loss_curves_written(tmp_path):
    out = tmp_path / "curves.png"
    plot_caption_loss_curves({"train_loss": [2.0, 1.5, 1.2], "val_loss": [2.2, 2.0, 2.1]}, out)
    assert out.exists()


def test_example_indices_are_seeded_and_bounded():
    a = pick_example_indices(100, 8, seed=42)
    assert a == pick_example_indices(100, 8, seed=42)
    assert len(set(a)) == 8 and all(0 <= i < 100 for i in a)
    assert len(pick_example_indices(3, 8, seed=1)) == 3


def test_examples_figure_written(tmp_path):
    out = tmp_path / "examples.png"
    imgs = [Image.new("RGB", (32, 32), "blue") for _ in range(2)]
    plot_caption_examples(imgs, ["a blue bird", "a red bird"],
                          [["a bird", "blue wings"], ["red bird"]], out)
    assert out.exists()
