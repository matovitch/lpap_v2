import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairGeometry
from lpap.runtime.config import load, load_model
from lpap.runtime.hub import ArtifactStore
from lpap.stages import ae, decoder, flow, surrogate

TINY = {
    "flow.width": 8,
    "flow.time_dim": 8,
    "flow.dilation_cycles": 1,
    "flow.dilations": [1, 2],
    "surrogate.hidden_dim": 16,
    "surrogate.layer_count": 1,
    "surrogate.head_count": 2,
    "decoder.hidden_dim": 16,
    "decoder.layer_count": 1,
    "decoder.head_count": 2,
}
FAST = {"compile": False, "bf16": False, "run.upload_every": 100}


def _teachers(model, geometries, images, store):
    flow.train(
        model,
        load(
            flow.FlowStageConfig,
            "flow",
            {
                **FAST,
                "batch_size": 4,
                "warmup_steps": 1,
                "round_trip_batch": 2,
                "validation_batch_size": 4,
                "validation_batch_count": 1,
                "gallery_count": 2,
                "round_trip_steps": [2],
                "round_trip_train_steps": 2,
                "gallery_sample_steps": [2],
                "run.steps": 1,
                "run.log_every": 1,
                "run.validate_every": 1,
                "run.checkpoint_every": 1,
            },
        ),
        images,
        store,
    )
    bank = torch.randn(40, model.value_count)
    from lpap.data import EnergyBank

    energies = EnergyBank(bank, "cpu")
    common = {
        **FAST,
        "batch_size": 4,
        "warmup_steps": 1,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "run.steps": 1,
        "run.log_every": 1,
        "run.validate_every": 1,
        "run.checkpoint_every": 1,
    }
    for name in ("c512_k32",):
        surrogate.train(
            model, load(surrogate.SurrogateStageConfig, "surrogate", common), geometries[name], energies, store
        )
        decoder.train(model, load(decoder.DecoderStageConfig, "decoder", common), geometries[name], energies, store)


def test_ae_stage_trains_with_routed_gradients(tmp_path):
    model = load_model(TINY)
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    images = ImageSet(torch.randint(0, 256, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)
    _teachers(model, geometries, images, store)
    overrides = {
        **FAST,
        "batch_size": 4,
        "warmup_steps": 1,
        "integration_steps": 2,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "gallery_count": 2,
        "run.steps": 2,
        "run.log_every": 1,
        "run.validate_every": 2,
        "run.checkpoint_every": 2,
    }
    config = load(ae.AEStageConfig, "ae", overrides)

    task = ae.AETask(model, config, geometries, images, store)
    _, metrics, _, _ = task._forward(images.sample_train(4, torch.Generator().manual_seed(0)), train=True)
    metrics["loss"].backward()
    grads = {
        name: any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
        for name, module in task.modules.items()
    }
    assert grads == {"encoder": True, "renderer": True, "surrogates": True, "decoders": True}

    # Surrogates and decoders are trained by their CEs only: the image loss alone leaves their params untouched.
    task.optimizer.zero_grad(set_to_none=True)
    _, metrics, _, _ = task._forward(images.sample_train(4, torch.Generator().manual_seed(0)), train=True)
    metrics["image_l2"].backward()
    assert all(p.grad is None for p in task.surrogates.parameters())
    assert all(p.grad is None for p in task.decoders.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.encoder.parameters())

    # Measured routing matches §3.6; side terms reach the encoder and nothing they must not.
    norms = task.gradient_norms(images.sample_train(4, torch.Generator().manual_seed(0)))
    reached = {
        term: {key.rsplit("_", 1)[1] for key in norms if key.rsplit("_", 1)[0] == f"grad_{term}"}
        for term in (
            "image_l2",
            "surrogate_ce",
            "probe_ce",
            "signed_mass",
            "residual_share",
            "usage_kl",
            "probe_ce_live",
        )
    }
    assert reached == {
        "image_l2": {"encoder", "renderer"},
        "surrogate_ce": {"surrogates"},
        "probe_ce": {"decoders"},
        "signed_mass": {"encoder"},
        "residual_share": {"encoder"},
        "usage_kl": {"encoder"},
        "probe_ce_live": {"encoder"},
    }

    # Fresh encoder = stage-1 flow, so the exploration metric starts at 1.
    validation = task.validate()
    assert abs(validation["stage1_corr"] - 1.0) < 1e-4
    assert abs(validation["gather_area"] - validation["gather_area_stage1"]) < 1e-3

    result = ae.train(model, config, geometries, images, store)
    assert (result.step, result.reason) == (2, "target")
    assert {"image_l2", "image_l2_lossless", "kept_share_c512_k32", "probe_accuracy_c512_k32"} <= set(
        result.last_validation
    )
    assert (tmp_path / "runs" / ae.RUN / "best.pt").exists()


def test_enabled_side_terms_train_the_encoder_only(tmp_path):
    model = load_model(TINY)
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    images = ImageSet(torch.randint(0, 256, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)
    _teachers(model, geometries, images, store)
    side = {"side.residual_share": 1.0, "side.probe_ce_live": 1.0, "side.usage_kl": 1.0}
    config = load(ae.AEStageConfig, "ae", {**FAST, "integration_steps": 2, **side})
    task = ae.AETask(model, config, geometries, images, store)
    _, _, _, terms = task._forward(images.sample_train(4, torch.Generator().manual_seed(0)), train=True)
    task._side_loss(terms).backward()
    touched = {name for name, module in task.modules.items() if any(p.grad is not None for p in module.parameters())}
    assert touched == {"encoder"}


def test_gather_footprint_of_known_encoders():
    image = torch.rand(2, 1, 64)
    area, span = ae.gather_footprint(lambda x: 2.0 * x.squeeze(1), image, sites=4)
    assert torch.allclose(area, torch.tensor(1.0)) and torch.allclose(span, torch.tensor(0.0))
    box = torch.ones(1, 1, 3)
    area, span = ae.gather_footprint(lambda x: torch.nn.functional.conv1d(x, box, padding=1).squeeze(1), image, sites=4)
    assert torch.allclose(area, torch.tensor(3.0)) and torch.allclose(span, torch.tensor((2 / 3) ** 0.5))


def test_schedulefree_train_eval_and_resume(tmp_path):
    model = load_model(TINY)
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    images = ImageSet(torch.randint(0, 256, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)
    _teachers(model, geometries, images, store)
    overrides = {
        **FAST,
        "optimizer": "schedulefree",
        "batch_size": 4,
        "warmup_steps": 4,
        "integration_steps": 2,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "gallery_count": 2,
    }
    config = load(ae.AEStageConfig, "ae", overrides)

    # Run 0..2, snapshot state_dict, then continue 2..4 alongside a resumed task.
    task = ae.AETask(model, config, geometries, images, store)
    assert task.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    torch.manual_seed(11)
    step0 = task.train_step()
    assert task.optimizer.param_groups[0]["train_mode"] is True
    assert step0["lr"] == pytest.approx(config.learning_rate / config.warmup_steps)

    task.train_step()
    snap_path = tmp_path / "snap.pt"
    ae.checkpoint.save(task.state_dict(), snap_path)
    assert task.optimizer.param_groups[0]["train_mode"] is False
    # Continuing from step 2 after state_dict() must switch back to train_mode and match a fresh resumed task.
    torch.manual_seed(99)
    task.train_step()
    task.train_step()
    expected_weights = {k: v.clone() for k, v in task.weights()["modules"].items()}
    assert task.optimizer.param_groups[0]["train_mode"] is False

    resumed = ae.AETask(model, config, geometries, images, store)
    resumed.load_state_dict(ae.checkpoint.load(snap_path))
    torch.manual_seed(99)
    resumed.train_step()
    resumed.train_step()
    actual_weights = resumed.weights()["modules"]
    for key in expected_weights:
        assert torch.allclose(expected_weights[key], actual_weights[key], atol=1e-6)


def test_adamw_constant_lr_after_warmup():
    from lpap.stages.flow import learning_rate

    cfg = load(
        ae.AEStageConfig,
        "ae",
        {"optimizer": "adamw", "learning_rate": 1.68e-4, "warmup_steps": 500, "min_lr_ratio": 1.0, "run.steps": 15000},
    )
    assert learning_rate(cfg, 0) == pytest.approx(1.68e-4 / 500)
    assert learning_rate(cfg, 499) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 500) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 10000) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 15000) == pytest.approx(1.68e-4)


def test_adamw_wsd_cosine_cooldown():
    from lpap.stages.flow import learning_rate

    cfg = load(
        ae.AEStageConfig,
        "ae",
        {
            "optimizer": "adamw",
            "learning_rate": 1.68e-4,
            "warmup_steps": 500,
            "decay_start_step": 65000,
            "min_lr_ratio": 0.1,
            "run.steps": 85000,
        },
    )
    assert learning_rate(cfg, 0) == pytest.approx(1.68e-4 / 500)
    assert learning_rate(cfg, 500) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 64999) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 65000) == pytest.approx(1.68e-4)
    assert learning_rate(cfg, 75000) == pytest.approx(1.68e-4 * 0.55)
    assert learning_rate(cfg, 85000) == pytest.approx(1.68e-4 * 0.1)
    assert learning_rate(cfg, 90000) == pytest.approx(1.68e-4 * 0.1)


def test_registered_studies_load_cleanly():
    from lpap import experiments

    for arms in experiments.STUDIES.values():
        for arm in arms:
            model = load_model(arm.model_overrides)
            assert model.decoder.rms_eps is None or model.decoder.rms_eps > 0
            cfg = load(ae.AEStageConfig, "ae", arm.overrides)
            assert cfg.optimizer in ae.OPTIMIZERS


def test_per_pair_restorer_identity_routing_and_resume(tmp_path):
    model = load_model(TINY)
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    images = ImageSet(torch.randint(0, 256, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)
    _teachers(model, geometries, images, store)
    base_overrides = {
        **FAST,
        "batch_size": 4,
        "warmup_steps": 1,
        "integration_steps": 2,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "gallery_count": 2,
        "run.steps": 2,
        "run.log_every": 1,
        "run.validate_every": 2,
        "run.checkpoint_every": 2,
    }

    with pytest.raises(ValueError, match="restorer_steps"):
        ae.AETask(
            model, load(ae.AEStageConfig, "ae", {**base_overrides, "restorer_steps": -1}), geometries, images, store
        )

    # restorer_steps=0 behaves identically to disabled (no restorer module registered).
    disabled = ae.AETask(
        model, load(ae.AEStageConfig, "ae", {**base_overrides, "restorer_steps": 0}), geometries, images, store
    )
    assert "restorers" not in disabled.modules

    # Fresh FlowField restorer is zero-initialized on output, so step-0 renders match disabled exactly.
    cfg = load(ae.AEStageConfig, "ae", {**base_overrides, "restorer_steps": 2})
    task = ae.AETask(model, cfg, geometries, images, store)
    assert set(task.restorers) == {"c512_k32"}
    assert "lossless" not in task.restorers
    batch = images.sample_train(4, torch.Generator().manual_seed(0))
    _, base_metrics, base_renders, _ = disabled._forward(batch, train=False)
    _, metrics, renders, _ = task._forward(batch, train=False)
    for base_render, render in zip(base_renders, renders, strict=True):
        assert torch.allclose(base_render, render, atol=1e-6)
    assert "restorer_energy_l2" in metrics and "restorer_energy_l2_c512_k32" in metrics
    assert not metrics["restorer_energy_l2"].requires_grad

    # Lossless bypasses restorers completely (shared _render cat/chunk yields exact-zero grads on other slices).
    task.optimizer.zero_grad(set_to_none=True)
    _, train_metrics, _, _ = task._forward(batch, train=True)
    train_metrics["image_l2_lossless"].backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in task.restorers.parameters())

    # Pure end-to-end image_l2 gradient routing with per-pair restorers.
    norms = task.gradient_norms(batch)
    reached = {
        term: {key.rsplit("_", 1)[1] for key in norms if key.rsplit("_", 1)[0] == f"grad_{term}"}
        for term in (
            "image_l2",
            "surrogate_ce",
            "probe_ce",
            "signed_mass",
            "residual_share",
            "usage_kl",
            "probe_ce_live",
        )
    }
    assert reached == {
        "image_l2": {"encoder", "renderer", "restorers"},
        "surrogate_ce": {"surrogates"},
        "probe_ce": {"decoders"},
        "signed_mass": {"encoder"},
        "residual_share": {"encoder"},
        "usage_kl": {"encoder"},
        "probe_ce_live": {"encoder"},
    }
    assert all(not key.startswith("grad_restorer_energy_l2_") for key in norms)

    # Full train + checkpoint reload round-trip.
    result = ae.train(model, cfg, geometries, images, store, name="ae-restorer")
    assert (result.step, result.reason) == (2, "target")
    assert "restorer_energy_l2" in result.last_validation
    resumed = ae.AETask(model, cfg, geometries, images, store)
    resumed.load_state_dict(ae.checkpoint.load(tmp_path / "runs" / "ae-restorer" / "last.pt")["task"])
    assert resumed.step == 2


def test_normalized_normal_prior_pipeline_names_and_ae(tmp_path):
    from lpap.stages import bank

    model = load_model(
        {
            **TINY,
            "normalize": True,
            "prior.kind": "normal",
            "decoder.rms_eps": None,
            "decoder.position": False,
        }
    )
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    images = ImageSet(torch.randint(40, 200, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)

    flow.train(
        model,
        load(
            flow.FlowStageConfig,
            "flow",
            {
                **FAST,
                "batch_size": 4,
                "warmup_steps": 1,
                "round_trip_batch": 2,
                "validation_batch_size": 4,
                "validation_batch_count": 1,
                "gallery_count": 2,
                "round_trip_steps": [2],
                "round_trip_train_steps": 2,
                "gallery_sample_steps": [2],
                "run.steps": 1,
                "run.log_every": 1,
                "run.validate_every": 1,
                "run.checkpoint_every": 1,
            },
        ),
        images,
        store,
    )
    assert (tmp_path / "runs" / "flow-norm-normal" / "best.pt").exists()

    energies, _ = bank.build(
        model,
        load(bank.BankStageConfig, "bank", {"steps": 2, "batch_size": 8, "compile": False, "check_count": 4}),
        images,
        store,
    )
    common = {
        **FAST,
        "batch_size": 4,
        "warmup_steps": 1,
        "ce_weight_power": 2.0,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "run.steps": 1,
        "run.log_every": 1,
        "run.validate_every": 1,
        "run.checkpoint_every": 1,
    }
    surrogate.train(
        model, load(surrogate.SurrogateStageConfig, "surrogate", common), geometries["c512_k32"], energies, store
    )
    decoder.train(model, load(decoder.DecoderStageConfig, "decoder", common), geometries["c512_k32"], energies, store)
    assert (tmp_path / "runs" / "surrogate-norm-normal-ce2-c512_k32" / "best.pt").exists()
    assert (tmp_path / "runs" / "decoder-norm-normal-raw-nopos-ce2-c512_k32" / "best.pt").exists()

    ae_cfg = load(
        ae.AEStageConfig,
        "ae",
        {
            **FAST,
            "optimizer": "adamw",
            "min_lr_ratio": 1.0,
            "ce_weight_power": 2.0,
            "restorer_steps": 2,
            "batch_size": 4,
            "warmup_steps": 1,
            "integration_steps": 2,
            "validation_batch_size": 4,
            "validation_batch_count": 1,
            "gallery_count": 2,
            "run.steps": 2,
            "run.log_every": 1,
            "run.validate_every": 2,
            "run.checkpoint_every": 2,
        },
    )
    result = ae.train(model, ae_cfg, geometries, images, store, name="s6-smoke")
    assert (result.step, result.reason) == (2, "target")
    assert (tmp_path / "runs" / "s6-smoke" / "gallery.png").read_bytes().startswith(b"\x89PNG")
    saved = ae.checkpoint.load(tmp_path / "runs" / "s6-smoke" / "best.pt")
    assert saved["config"]["model"]["normalize"] is True
    assert saved["config"]["model"]["prior"]["kind"] == "normal"
    assert saved["config"]["stage"]["restorer_steps"] == 2
    assert saved["config"]["input_stats"]["std"] == pytest.approx(images.train_stats()[1])


def test_energy_mean_modes_enforce_per_image_mean_and_route_gradients(tmp_path):
    model = load_model(TINY)
    geometries = {name: PairGeometry(model.pair(name), model.value_count) for name in ("c512_k32", "lossless")}
    # Bright-shifted images guarantee non-zero per-image energy and image means under energy_mean="free".
    images = ImageSet(torch.randint(180, 255, (40, 1, 32, 32), dtype=torch.uint8), "cpu")
    store = ArtifactStore(tmp_path, None)
    _teachers(model, geometries, images, store)
    base_overrides = {
        **FAST,
        "batch_size": 4,
        "warmup_steps": 1,
        "integration_steps": 2,
        "restorer_steps": 2,
        "validation_batch_size": 4,
        "validation_batch_count": 1,
        "gallery_count": 2,
        "run.steps": 1,
        "run.log_every": 1,
        "run.validate_every": 1,
        "run.checkpoint_every": 1,
    }
    batch = images.sample_train(4, torch.Generator().manual_seed(0))

    with pytest.raises(ValueError, match="unknown energy_mean"):
        ae.AETask(
            model, load(ae.AEStageConfig, "ae", {**base_overrides, "energy_mean": "bogus"}), geometries, images, store
        )

    free = ae.AETask(model, load(ae.AEStageConfig, "ae", base_overrides), geometries, images, store)
    zero = ae.AETask(
        model, load(ae.AEStageConfig, "ae", {**base_overrides, "energy_mean": "zero"}), geometries, images, store
    )
    anchored = ae.AETask(
        model, load(ae.AEStageConfig, "ae", {**base_overrides, "energy_mean": "image"}), geometries, images, store
    )
    raw_energy, _, _, _ = free._forward(batch, train=False)
    zero_energy, zero_metrics, _, _ = zero._forward(batch, train=True)
    anchored_energy, anchored_metrics, _, _ = anchored._forward(batch, train=True)
    image_means = batch.squeeze(1).float().mean(dim=-1, keepdim=True)

    assert raw_energy.mean(dim=-1).abs().min() > 0.1
    assert zero_energy.mean(dim=-1).abs().max() < 1e-6
    assert torch.allclose(zero_energy, raw_energy - raw_energy.mean(dim=-1, keepdim=True), atol=1e-6)
    assert zero_metrics["positive_mass"].item() == pytest.approx(zero_metrics["negative_mass"].item(), abs=1e-6)

    assert torch.allclose(anchored_energy.mean(dim=-1, keepdim=True), image_means, atol=1e-6)
    assert torch.allclose(anchored_energy, raw_energy - raw_energy.mean(dim=-1, keepdim=True) + image_means, atol=1e-6)

    for task, metrics in ((zero, zero_metrics), (anchored, anchored_metrics)):
        task.optimizer.zero_grad(set_to_none=True)
        metrics["image_l2"].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.encoder.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.renderer.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.restorers.parameters())
        assert all(p.grad is None for p in task.surrogates.parameters())
        assert all(p.grad is None for p in task.decoders.parameters())
