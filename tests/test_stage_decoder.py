import pytest
import torch

from lpap.data import EnergyBank
from lpap.geometry import PairGeometry
from lpap.runtime.config import load, load_model
from lpap.runtime.hub import ArtifactStore
from lpap.stages.decoder import DecoderStageConfig, load_decoder, run_name, train


def test_decoder_stage_trains_resumes_and_exports(tmp_path):
    model = load_model({"decoder.hidden_dim": 16, "decoder.layer_count": 1, "decoder.head_count": 2})
    geometry = PairGeometry(model.pair("c128_k16"), model.value_count)
    bank = EnergyBank(torch.randn(120, model.value_count), "cpu")
    store = ArtifactStore(tmp_path, None)
    overrides = {
        "batch_size": 8,
        "warmup_steps": 2,
        "compile": False,
        "bf16": False,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "run.steps": 4,
        "run.log_every": 1,
        "run.validate_every": 2,
        "run.checkpoint_every": 2,
        "run.upload_every": 100,
    }

    result = train(model, load(DecoderStageConfig, "decoder", overrides), geometry, bank, store)
    assert (result.step, result.reason) == (4, "target")
    assert {"probe_ce", "accuracy", "weighted_accuracy"} <= set(result.last_validation)
    assert (tmp_path / "runs" / run_name("c128_k16") / "best.pt").exists()

    longer = load(DecoderStageConfig, "decoder", {**overrides, "run.steps": 6})
    assert train(model, longer, geometry, bank, store).step == 6
    decoder = load_decoder(model, geometry, store, "cpu")
    assert decoder(
        torch.ones(2, 128), torch.nn.functional.one_hot(torch.zeros(2, 128, dtype=torch.long), 16).float()
    ).shape == (
        2,
        128,
        8,
    )

    mismatched = load_model(
        {"decoder.hidden_dim": 16, "decoder.layer_count": 1, "decoder.head_count": 2, "decoder.rms_eps": 1e-4}
    )
    with pytest.raises(ValueError, match="decoder config"):
        load_decoder(mismatched, geometry, store, "cpu")


def test_decoder_stage_raw_run_name_and_roundtrip(tmp_path):
    assert run_name("c128_k16") == "decoder-c128_k16"
    assert run_name("c128_k16", rms_eps=None) == "decoder-raw-c128_k16"

    raw_model = load_model(
        {"decoder.hidden_dim": 16, "decoder.layer_count": 1, "decoder.head_count": 2, "decoder.rms_eps": None}
    )
    geometry = PairGeometry(raw_model.pair("c128_k16"), raw_model.value_count)
    bank = EnergyBank(torch.randn(120, raw_model.value_count), "cpu")
    store = ArtifactStore(tmp_path, None)
    overrides = {
        "batch_size": 8,
        "warmup_steps": 1,
        "compile": False,
        "bf16": False,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "run.steps": 2,
        "run.log_every": 1,
        "run.validate_every": 2,
        "run.checkpoint_every": 2,
        "run.upload_every": 100,
    }
    assert train(raw_model, load(DecoderStageConfig, "decoder", overrides), geometry, bank, store).step == 2
    assert (tmp_path / "runs" / "decoder-raw-c128_k16" / "best.pt").exists()
    decoder = load_decoder(raw_model, geometry, store, "cpu")
    assert decoder.rms_eps is None


def test_decoder_stage_nopos_ce2_and_legacy_checkpoint(tmp_path):
    from lpap.runtime import checkpoint

    assert run_name("c128_k16", rms_eps=None, position=False) == "decoder-raw-nopos-c128_k16"
    assert run_name("c128_k16", rms_eps=None, ce_weight_power=2.0) == "decoder-raw-ce2-c128_k16"
    assert run_name("c128_k16", rms_eps=None, position=False, ce_weight_power=2.0) == "decoder-raw-nopos-ce2-c128_k16"

    nopos_model = load_model(
        {
            "decoder.hidden_dim": 16,
            "decoder.layer_count": 1,
            "decoder.head_count": 2,
            "decoder.rms_eps": None,
            "decoder.position": False,
        }
    )
    geometry = PairGeometry(nopos_model.pair("c128_k16"), nopos_model.value_count)
    bank = EnergyBank(torch.randn(120, nopos_model.value_count), "cpu")
    store = ArtifactStore(tmp_path, None)
    base = {
        "batch_size": 8,
        "warmup_steps": 1,
        "compile": False,
        "bf16": False,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "run.steps": 2,
        "run.log_every": 1,
        "run.validate_every": 2,
        "run.checkpoint_every": 2,
        "run.upload_every": 100,
    }
    train(nopos_model, load(DecoderStageConfig, "decoder", {**base, "ce_weight_power": 2.0}), geometry, bank, store)
    assert (tmp_path / "runs" / "decoder-raw-nopos-ce2-c128_k16" / "best.pt").exists()
    loaded = load_decoder(nopos_model, geometry, store, "cpu", ce_weight_power=2.0)
    assert loaded.position is None

    # Legacy checkpoint saved before DecoderConfig.position existed must still load with position=True.
    raw_model = load_model(
        {"decoder.hidden_dim": 16, "decoder.layer_count": 1, "decoder.head_count": 2, "decoder.rms_eps": None}
    )
    train(raw_model, load(DecoderStageConfig, "decoder", base), geometry, bank, store)
    best = tmp_path / "runs" / "decoder-raw-c128_k16" / "best.pt"
    payload = checkpoint.load(best)
    del payload["config"]["model"]["decoder"]["position"]
    del payload["config"]["stage"]["ce_weight_power"]
    checkpoint.save(payload, best)
    assert load_decoder(raw_model, geometry, store, "cpu").position is not None
