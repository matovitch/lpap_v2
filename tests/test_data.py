import pytest
import torch

from lpap.data import (
    ImageSet,
    hilbert_flatten,
    hilbert_order,
    hilbert_unflatten,
    load_images,
    split_indices,
    to_model_input,
)
from lpap.gallery import image_tiles


def test_hilbert_order_is_a_continuous_curve():
    order = hilbert_order(32)
    assert torch.equal(order.sort().values, torch.arange(1024))
    rows, cols = order // 32, order % 32
    steps = (rows.diff().abs() + cols.diff().abs()).tolist()
    assert set(steps) == {1}


def test_hilbert_round_trip():
    images = torch.rand(2, 1, 32, 32)
    assert torch.equal(hilbert_unflatten(hilbert_flatten(images)), images)


def test_split_is_deterministic_disjoint_and_complete():
    train, validation = split_indices(1000)
    again_train, again_validation = split_indices(1000)
    assert torch.equal(train, again_train) and torch.equal(validation, again_validation)
    assert validation.numel() == 50
    assert torch.equal(torch.cat((train, validation)).sort().values, torch.arange(1000))


def test_model_input_range_and_shape():
    images = torch.randint(0, 256, (3, 1, 32, 32), dtype=torch.uint8)
    values = to_model_input(images)
    assert values.shape == (3, 1, 1024)
    assert float(values.min()) >= 0.0 and float(values.max()) <= 1.0


def test_load_images_round_trip(tmp_path):
    images = torch.randint(0, 256, (4, 1, 32, 32), dtype=torch.uint8)
    path = tmp_path / "images.pt"
    torch.save({"images": images}, path)
    assert torch.equal(load_images(path), images)


def test_image_set_train_split_normalization_and_gallery_round_trip():
    raw = torch.randint(20, 220, (40, 1, 32, 32), dtype=torch.uint8)
    base = ImageSet(raw, "cpu")
    assert not base.normalize and base.stats_dict() == {"mean": 0.0, "std": 1.0}

    norm = base.with_normalization(True)
    assert norm.images is base.images  # zero-copy view
    train_values = norm.batch(norm.train)
    assert abs(float(train_values.mean())) < 1e-5
    assert abs(float(train_values.std(unbiased=False)) - 1.0) < 1e-5

    # Denormalize and image_tiles recover the exact [0, 1] pixels.
    sample_idx = norm.validation[:2]
    assert torch.allclose(norm.denormalize(norm.batch(sample_idx)), base.batch(sample_idx), atol=1e-5)
    tiles_norm = image_tiles(norm.batch(sample_idx), mean=norm.mean, std=norm.std)
    tiles_raw = image_tiles(base.batch(sample_idx))
    assert torch.allclose(tiles_norm, tiles_raw, atol=1e-5)

    # Disabling returns back to raw [0, 1].
    unnorm = norm.with_normalization(False)
    assert torch.equal(unnorm.batch(sample_idx), base.batch(sample_idx))

    # Constant training images reject normalization cleanly.
    with pytest.raises(ValueError, match="zero variance"):
        ImageSet(torch.full((20, 1, 32, 32), 128, dtype=torch.uint8), "cpu", normalize=True)
