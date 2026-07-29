"""Model construction: shapes, per-architecture defaults, and guard rails."""
import pytest
import torch

from sibyl.models import ARCHITECTURES, build_model, sinusoidal_encoding


@pytest.mark.parametrize("arch", sorted(ARCHITECTURES))
@pytest.mark.parametrize("lookback", [5, 20, 60])
def test_forward_maps_window_batch_to_one_value_each(arch, lookback):
    model = build_model(arch, n_features=4)
    out = model(torch.zeros(7, lookback, 4))
    assert out.shape == (7,)


def test_build_model_applies_arch_defaults_and_ignores_none():
    # None means "keep the architecture's own default" rather than overriding it.
    model = build_model("transformer", n_features=3, hidden=None, num_layers=None)
    assert len(model.encoder.layers) == 2


def test_build_model_overrides_are_used():
    model = build_model("lstm", n_features=3, hidden=8, num_layers=2)
    assert model.lstm.hidden_size == 8 and model.lstm.num_layers == 2


def test_build_model_rejects_unknown_arch():
    with pytest.raises(ValueError):
        build_model("wavenet", n_features=3)


def test_transformer_rejects_head_count_that_does_not_divide_hidden():
    with pytest.raises(ValueError):
        build_model("transformer", n_features=3, hidden=30, n_heads=4)


def test_positional_encoding_is_bounded_and_position_dependent():
    pe = sinusoidal_encoding(16, 8)
    assert pe.shape == (16, 8)
    assert torch.all(pe.abs() <= 1.0)
    assert not torch.allclose(pe[0], pe[1])


def test_positional_encoding_handles_odd_width():
    assert sinusoidal_encoding(5, 7).shape == (5, 7)


def test_transformer_rejects_a_window_longer_than_its_position_table():
    model = build_model("transformer", n_features=3, max_len=16)
    with pytest.raises(ValueError, match="exceeds max_len"):
        model(torch.zeros(2, 32, 3))
