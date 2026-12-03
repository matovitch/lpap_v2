import pytest
import torch

from lpap.decoder import Decoder, DecoderConfig
from lpap.geometry import PairGeometry, PairSpec

CONFIG = DecoderConfig(hidden_dim=16, layer_count=2, head_count=2, rms_eps=1e-6)


def test_shapes_and_source_lanes():
    geometry = PairGeometry(PairSpec("t", 16, 4, 1), 64)
    decoder = Decoder(geometry, CONFIG)
    weights = torch.nn.functional.one_hot(torch.randint(0, 4, (3, 16)), 4).float()
    assert decoder(torch.randn(3, 16), weights).shape == (3, 16, 4)
    assert torch.equal(decoder.source_lanes, geometry.source_lanes())


def test_amplitudes_are_scale_normalised():
    torch.manual_seed(0)
    geometry = PairGeometry(PairSpec("t", 16, 4, 1), 64)
    decoder = Decoder(geometry, CONFIG)
    amplitudes = torch.randn(2, 16)
    weights = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 16)), 4).float()
    assert torch.allclose(decoder(amplitudes, weights), decoder(7.0 * amplitudes, weights), atol=1e-4)

    zeros = torch.zeros(2, 16, requires_grad=True)
    decoder(zeros, weights).square().sum().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()


def test_rms_eps_none_disables_scale_normalisation():
    torch.manual_seed(0)
    geometry = PairGeometry(PairSpec("t", 16, 4, 1), 64)
    raw = Decoder(geometry, DecoderConfig(hidden_dim=16, layer_count=2, head_count=2, rms_eps=None))
    amplitudes = torch.randn(2, 16)
    weights = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 16)), 4).float()
    assert not torch.allclose(raw(amplitudes, weights), raw(7.0 * amplitudes, weights), atol=1e-4)


def test_dib_weights_select_the_source_lane_embedding():
    torch.manual_seed(0)
    geometry = PairGeometry(PairSpec("t", 16, 4, 1), 64)
    decoder = Decoder(geometry, CONFIG)
    weights = torch.zeros(1, 16, 4, requires_grad=True)
    decoder(torch.randn(1, 16), weights).square().sum().backward()
    assert weights.grad is not None and bool((weights.grad != 0).all())


def test_position_false_removes_position_parameter():
    torch.manual_seed(0)
    geometry = PairGeometry(PairSpec("t", 16, 4, 1), 64)
    nopos = Decoder(geometry, DecoderConfig(hidden_dim=16, layer_count=2, head_count=2, rms_eps=None, position=False))
    assert nopos.position is None
    assert "position" not in nopos.state_dict()
    weights = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 16)), 4).float()
    assert nopos(torch.randn(2, 16), weights).shape == (2, 16, 4)


def test_lossless_pair_has_no_decoder():
    with pytest.raises(ValueError):
        Decoder(PairGeometry(PairSpec("lossless", 64, 1), 64), CONFIG)
