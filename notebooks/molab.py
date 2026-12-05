import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # LPAP v2

    One notebook, one section per stage (FOUNDATION §5, §7). Cells only pick a
    config, call the package and display progress. Training cells run in the
    foreground until their step target or wall-clock budget; interrupting the
    kernel saves and uploads, and re-running the cell resumes.

    ## Setup
    """)
    return


@app.cell
def install():
    # On molab: install the package from a git ref when missing (or LPAP_FORCE_REINSTALL=1).
    # Locally pixi already provides it as an editable install.
    import importlib.util
    import os
    import subprocess
    import sys

    LPAP_GIT_REF = "s8-anchor-extend"
    _source = f"git+https://github.com/matovitch/lpap_v2@{LPAP_GIT_REF}"
    if importlib.util.find_spec("lpap") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _source], check=True)
    elif os.environ.get("LPAP_FORCE_REINSTALL") == "1":
        if importlib.util.find_spec("schedulefree") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "schedulefree"], check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", _source], check=True
        )
        for _module in [name for name in sys.modules if name == "lpap" or name.startswith("lpap.")]:
            del sys.modules[_module]
    return (os,)


@app.cell
def session(os):
    from pathlib import Path

    import torch

    from lpap.geometry import PairGeometry
    from lpap.runtime.config import load, load_model, load_storage
    from lpap.runtime.hub import ArtifactStore
    from lpap.runtime.notify import enabled as notify_enabled

    # molab persists only small source files in /marimo: data and runs live in /tmp, HF keeps the runs.
    root = Path(os.environ.get("LPAP_ROOT", "/tmp/lpap" if Path("/marimo").is_dir() else "lpap_root"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = load_model()
    storage = load_storage()
    store = ArtifactStore(root, storage.artifacts_repo if os.environ.get("HF_TOKEN") else None)
    geometries = {spec.name: PairGeometry(spec, model_config.value_count).to(device) for spec in model_config.pairs}
    environment = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "root": str(root),
        "artifacts": storage.artifacts_repo if store.remote else "local only (no HF_TOKEN)",
        "pushover": notify_enabled(),
        "pairs": list(geometries),
    }
    environment
    return device, geometries, load, load_model, model_config, root, storage, store, torch


@app.cell
def smoke(device, geometries, torch):
    # Exact code and §3 forward on random energies, for every pair.
    from lpap.codec import decoded_energy, frontend
    from lpap.lpap import exact_code

    smoke_results = {}
    _energy = torch.randn(4, 1024, device=device)
    for _name, _geometry in geometries.items():
        _code = exact_code(_energy, _geometry)
        if _geometry.is_lossless:
            smoke_results[_name] = bool(torch.equal(_code.amplitudes, _energy))
            continue
        _inputs = frontend(_geometry.fold(_energy), _code, _geometry)
        _oracle = torch.nn.functional.one_hot(_code.probes, _geometry.probe_count).float()
        _decoded = decoded_energy(_inputs, _oracle, _geometry)
        smoke_results[_name] = bool(torch.equal(_decoded.gather(1, _code.sources), _code.amplitudes))
    smoke_results
    return


@app.cell
def _(mo):
    images_button = mo.ui.run_button(label="Load images")
    images_button
    return (images_button,)


@app.cell
def images(device, images_button, mo, root, storage):
    mo.stop(not images_button.value, mo.md("_Press **Load images** (downloads 1.2 GB on first use)._"))
    from lpap.data import ImageSet, ensure_images, load_images

    image_set = ImageSet(
        load_images(ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)), device
    )
    {"images": image_set.images.shape[0], "train": image_set.train.numel(), "validation": image_set.validation.numel()}
    return (image_set,)


@app.cell
def _(mo):
    import struct as _struct
    import time as _time

    def progress_view(title):
        """Progress callback for ``runtime.run``: loss curve + cached best gallery."""
        from lpap.runtime.log import read_series
        from lpap.runtime.plot import loss_curve_svg

        last = {
            "time": 0.0,
            "train": {},
            "validation": {},
            "gallery": None,
            "gallery_mtime": 0.0,
            "gallery_view": None,
        }

        def update(event):
            last.update({key: value for key, value in event.items() if key in ("train", "validation", "gallery")})
            now = _time.monotonic()
            force = "validation" in event or event["step"] == event["target"]
            if not force and now - last["time"] < 20.0:
                return
            last["time"] = now
            metric = event.get("best_metric", "loss")
            best = event["best"]
            best_step = event.get("best_step")
            best_note = f"{best:.5g} @ {best_step:,}" if best_step is not None else f"{best:.5g}"
            views = [
                mo.md(f"**{title}**: step {event['step']:,} / {event['target']:,} — best `{metric}` = {best_note}")
            ]
            log_path = event.get("log")
            if log_path is not None and log_path.is_file():
                train_series = read_series(log_path, "train", metric)
                val_series = read_series(log_path, "validation", metric)
                views.append(
                    mo.Html(
                        loss_curve_svg(
                            train_series,
                            val_series,
                            metric=metric,
                            best_step=best_step,
                            best_value=best,
                        )
                    )
                )
            gallery = last["gallery"]
            if gallery is not None and gallery.is_file():
                mtime = gallery.stat().st_mtime
                if mtime != last["gallery_mtime"]:
                    data = gallery.read_bytes()
                    style = {"max-width": "100%", "height": "auto"}
                    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
                        w, h = _struct.unpack(">II", data[16:24])
                        style["width"] = f"{w}px"
                        style["aspect-ratio"] = f"{w} / {h}"
                    # Cache the mo.image Html widget so marimo reuses one stable /@file URL.
                    last["gallery_view"] = mo.image(data, style=style)
                    last["gallery_mtime"] = mtime
                if last["gallery_view"] is not None:
                    caption = (
                        f"_Best gallery (step {best_step:,}, `{metric}` = {best:.5g})_"
                        if best_step is not None
                        else "_Best gallery_"
                    )
                    views.append(mo.md(caption))
                    views.append(last["gallery_view"])
            rows = [
                f"| {split} | {name} | {value:.5g} |"
                for split in ("train", "validation")
                for name, value in last[split].items()
            ]
            if rows:
                views.append(
                    mo.accordion(
                        {"Latest metrics": mo.md("| split | metric | value |\n| --- | --- | --- |\n" + "\n".join(rows))}
                    )
                )
            mo.output.replace(mo.vstack(views))

        return update

    return (progress_view,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. Flow

    Bidirectional field on images and prior draws, plus a 4-step round-trip
    loss. Best checkpoint = lowest validation `objective`
    (`fm_euler + w · round_trip_l2_4`).
    """)
    return


@app.cell
def stage_variant_ui(mo):
    stage_normalize = mo.ui.checkbox(value=False, label="Normalize images (auto train mean/std)")
    stage_prior_kind = mo.ui.dropdown(
        options={"lognormal": "lognormal", "normal": "normal"}, value="lognormal", label="Stage-1 prior"
    )
    mo.vstack([stage_normalize, stage_prior_kind])
    return stage_normalize, stage_prior_kind


@app.cell
def stage_variant(load_model, mo, stage_normalize, stage_prior_kind):
    from lpap.stages import flow as _flow_stage

    stage_model = load_model({"normalize": stage_normalize.value, "prior.kind": stage_prior_kind.value})
    mo.md(f"**Active Stage 1–4 run namespace:** `{_flow_stage.run_name(stage_model)}`")
    return (stage_model,)


@app.cell
def flow_config(load, mo):
    from lpap.runtime.config import to_dict
    from lpap.stages import flow as flow_stage

    flow_overrides = {}
    flow_cfg = load(flow_stage.FlowStageConfig, "flow", flow_overrides)
    flow_button = mo.ui.run_button(label="Train flow")
    mo.vstack([mo.tree(to_dict(flow_cfg)), flow_button])
    return flow_button, flow_cfg, flow_stage, to_dict


@app.cell
def flow_train(flow_button, flow_cfg, flow_stage, image_set, mo, progress_view, stage_model, store):
    mo.stop(not flow_button.value, mo.md("_Press **Train flow**. Interrupt the kernel to save and stop._"))
    _run_name = flow_stage.run_name(stage_model)
    flow_result = flow_stage.train(stage_model, flow_cfg, image_set, store, progress_view(_run_name))
    flow_result
    return


@app.cell
def flow_sweep_config(mo):
    # Experiments: each variant trains its own run ``flow-sweep-<name>`` (stage 1 keeps ``flow``).
    flow_sweep_steps = 5000
    flow_sweep = {
        "rtbf16": ({}, {"round_trip_bf16": True}),
        "rtbf16_e2": ({}, {"round_trip_bf16": True, "round_trip_every": 2}),
        "rtbf16_e4": ({}, {"round_trip_bf16": True, "round_trip_every": 4}),
    }
    flow_sweep_button = mo.ui.run_button(label="Run flow sweep")
    mo.vstack(
        [mo.md(f"**Flow sweep**: {flow_sweep_steps} steps per variant: {', '.join(flow_sweep)}"), flow_sweep_button]
    )
    return flow_sweep, flow_sweep_button, flow_sweep_steps


@app.cell
def flow_sweep_run(
    flow_stage, flow_sweep, flow_sweep_button, flow_sweep_steps, image_set, load, load_model, mo, progress_view, store
):
    mo.stop(not flow_sweep_button.value, mo.md("_Press **Run flow sweep**. Interrupt the kernel to stop it._"))
    flow_sweep_results = {}
    for _name, (_model_overrides, _stage_overrides) in flow_sweep.items():
        _config = load(flow_stage.FlowStageConfig, "flow", {**_stage_overrides, "run.steps": flow_sweep_steps})
        _result = flow_stage.train(
            load_model(_model_overrides),
            _config,
            image_set,
            store,
            progress_view(f"sweep {_name}"),
            name=f"flow-sweep-{_name}",
        )
        flow_sweep_results[_name] = _result.last_validation
        if _result.reason == "interrupt":
            break
    _metrics = list(next(iter(flow_sweep_results.values())))
    mo.md(
        "| variant | "
        + " | ".join(_metrics)
        + " |\n|"
        + " --- |" * (len(_metrics) + 1)
        + "\n"
        + "\n".join(
            f"| {_name} | " + " | ".join(f"{_values.get(_m, float('nan')):.4g}" for _m in _metrics) + " |"
            for _name, _values in flow_sweep_results.items()
        )
    )
    return (flow_sweep_results,)


@app.cell
def bank_config(load, mo):
    from lpap.stages import bank as bank_stage

    bank_cfg = load(bank_stage.BankStageConfig, "bank", {})
    bank_button = mo.ui.run_button(label="Build energy bank")
    mo.vstack(
        [
            mo.md("""
    ## 2. Energy bank

    4-step i2e encode of every image with `flow/best.pt`, kept in GPU memory as
    float16 and never written to disk (recomputed each session).
    """),
            bank_cfg,
            bank_button,
        ]
    )
    return bank_button, bank_cfg, bank_stage


@app.cell
def bank(bank_button, bank_cfg, bank_stage, image_set, mo, stage_model, store):
    mo.stop(not bank_button.value, mo.md("_Press **Build energy bank** (a few minutes)._"))
    with mo.status.progress_bar(total=image_set.images.shape[0], title="Encoding images") as _bar:
        _done = [0]

        def _progress(done, total):
            _bar.update(increment=done - _done[0])
            _done[0] = done

        energy_bank, bank_stats = bank_stage.build(stage_model, bank_cfg, image_set, store, _progress)
    bank_stats
    return (energy_bank,)


@app.cell
def surrogate_config(geometries, load, mo, to_dict):
    from lpap.stages import surrogate as surrogate_stage

    surrogate_pairs = [_name for _name, _geometry in geometries.items() if not _geometry.is_lossless]
    surrogate_ce_power = mo.ui.dropdown(
        options={"|a| (1.0)": 1.0, "a² (2.0)": 2.0}, value="|a| (1.0)", label="CE weight"
    )
    surrogate_cfg = load(surrogate_stage.SurrogateStageConfig, "surrogate", {})
    surrogate_button = mo.ui.run_button(label="Train surrogates")
    mo.vstack(
        [
            mo.md(f"""
    ## 3. Surrogates

    One run `surrogate[-ce<p>]-<pair>` per lossy pair ({", ".join(surrogate_pairs)}): bank rows,
    exact LPAP local classes as targets, `|a*|^p`-weighted CE. Best checkpoint =
    lowest validation `surrogate_ce`.
    """),
            mo.tree(to_dict(surrogate_cfg)),
            surrogate_ce_power,
            surrogate_button,
        ]
    )
    return surrogate_button, surrogate_ce_power, surrogate_cfg, surrogate_pairs, surrogate_stage


@app.cell
def surrogate_train(
    energy_bank,
    flow_stage,
    geometries,
    load,
    mo,
    progress_view,
    stage_model,
    store,
    surrogate_button,
    surrogate_ce_power,
    surrogate_pairs,
    surrogate_stage,
):
    mo.stop(not surrogate_button.value, mo.md("_Press **Train surrogates**. Interrupt the kernel to save and stop._"))
    _cfg = load(surrogate_stage.SurrogateStageConfig, "surrogate", {"ce_weight_power": surrogate_ce_power.value})
    _tag = flow_stage.variant_tag(stage_model)
    surrogate_results = {}
    for _pair in surrogate_pairs:
        _label = surrogate_stage.run_name(_pair, ce_weight_power=_cfg.ce_weight_power, flow_tag=_tag)
        _result = surrogate_stage.train(stage_model, _cfg, geometries[_pair], energy_bank, store, progress_view(_label))
        surrogate_results[_label] = _result.last_validation
        if _result.reason == "interrupt":
            break
    surrogate_results
    return (surrogate_results,)


@app.cell
def decoder_config(geometries, load, mo, to_dict):
    from lpap.stages import decoder as decoder_stage

    decoder_pairs = [_name for _name, _geometry in geometries.items() if not _geometry.is_lossless]
    decoder_pair_settings = {
        "c128_k16": {"batch_size": 1024, "learning_rate": 2.8e-3, "run.steps": 938},
        "c256_k24": {"batch_size": 512, "learning_rate": 2.0e-3, "run.steps": 1875},
        "c512_k32": {"batch_size": 256, "learning_rate": 1.4e-3, "run.steps": 3750},
    }
    decoder_cfg = load(decoder_stage.DecoderStageConfig, "decoder", {})
    decoder_rms_norm = mo.ui.checkbox(value=False, label="Decoder RMS norm (unchecked = decoder-raw-*)")
    decoder_position = mo.ui.checkbox(value=True, label="Decoder position embedding (unchecked = *-nopos-*)")
    decoder_ce_power = mo.ui.dropdown(options={"|a| (1.0)": 1.0, "a² (2.0)": 2.0}, value="|a| (1.0)", label="CE weight")
    decoder_button = mo.ui.run_button(label="Train decoders")
    mo.vstack(
        [
            mo.md(f"""
    ## 4. Decoders

    One run `decoder[-raw][-nopos][-ce<p>]-<pair>` per lossy pair ({", ".join(decoder_pairs)}). Exact LPAP
    codes provide inputs and probe targets; `|a*|^p`-weighted probe CE trains only
    the decoder. Per-pair batch/LR/step settings match v3's ~960k-sample budget.
    """),
            mo.tree(to_dict(decoder_cfg)),
            mo.md(
                "| pair | batch | lr | steps |\n| --- | ---: | ---: | ---: |\n"
                + "\n".join(
                    f"| {name} | {settings['batch_size']} | {settings['learning_rate']:.2g} | {settings['run.steps']} |"
                    for name, settings in decoder_pair_settings.items()
                )
            ),
            decoder_rms_norm,
            decoder_position,
            decoder_ce_power,
            decoder_button,
        ]
    )
    return (
        decoder_button,
        decoder_ce_power,
        decoder_cfg,
        decoder_pair_settings,
        decoder_pairs,
        decoder_position,
        decoder_rms_norm,
        decoder_stage,
    )


@app.cell
def decoder_train(
    decoder_button,
    decoder_ce_power,
    decoder_pair_settings,
    decoder_pairs,
    decoder_position,
    decoder_rms_norm,
    decoder_stage,
    energy_bank,
    flow_stage,
    geometries,
    load,
    load_model,
    mo,
    progress_view,
    stage_model,
    store,
):
    mo.stop(not decoder_button.value, mo.md("_Press **Train decoders**. Interrupt the kernel to save and stop._"))
    _model_overrides = {
        "normalize": stage_model.normalize,
        "prior.kind": stage_model.prior.kind,
        "decoder.position": decoder_position.value,
    }
    if not decoder_rms_norm.value:
        _model_overrides["decoder.rms_eps"] = None
    _model = load_model(_model_overrides)
    _tag = flow_stage.variant_tag(_model)
    decoder_results = {}
    for _pair in decoder_pairs:
        _config = load(
            decoder_stage.DecoderStageConfig,
            "decoder",
            {
                **decoder_pair_settings[_pair],
                "ce_weight_power": decoder_ce_power.value,
                "seed": 456 + decoder_pairs.index(_pair),
            },
        )
        _label = decoder_stage.run_name(
            _pair,
            rms_eps=_model.decoder.rms_eps,
            position=_model.decoder.position,
            ce_weight_power=_config.ce_weight_power,
            flow_tag=_tag,
        )
        _result = decoder_stage.train(_model, _config, geometries[_pair], energy_bank, store, progress_view(_label))
        decoder_results[_label] = _result.last_validation
        if _result.reason == "interrupt":
            break
    decoder_results
    return (decoder_results,)


@app.cell
def ae_config(load, mo, to_dict):
    from lpap.stages import ae as ae_stage

    ae_overrides = {}
    ae_cfg = load(ae_stage.AEStageConfig, "ae", ae_overrides)
    ae_button = mo.ui.run_button(label="Train autoencoder")
    mo.vstack(
        [
            mo.md("""
    ## 5. Autoencoder

    Run `ae`: encoder and renderer start from the stage-1 flow, surrogates and
    decoders from stages 3 and 4. Forward = inference (exact LPAP per pair).
    Best checkpoint = lowest validation mean `image_l2` over all pairs.
    `kept_share_<pair>` = share of `‖x‖²` the exact code keeps (compressibility).
    """),
            mo.tree(to_dict(ae_cfg)),
            ae_button,
        ]
    )
    return ae_button, ae_cfg, ae_stage


@app.cell
def ae_train(ae_button, ae_cfg, ae_stage, geometries, image_set, mo, progress_view, stage_model, store):
    mo.stop(not ae_button.value, mo.md("_Press **Train autoencoder**. Interrupt the kernel to save and stop._"))
    ae_result = ae_stage.train(stage_model, ae_cfg, geometries, image_set, store, progress_view("autoencoder"))
    ae_result
    return (ae_result,)


@app.cell
def study_config(mo):
    from lpap import experiments

    study_name = "s8-anchor-long"
    study_arms = experiments.STUDIES[study_name]
    study_shutdown = mo.ui.checkbox(value=False, label="Shut down marimo session when study finishes")
    study_button = mo.ui.run_button(label=f"Run study {study_name}")
    mo.vstack(
        [
            mo.md(f"""
    ## Experiments (EXPERIMENTS.md)

    Study `{study_name}`: {len(study_arms)} fresh AE runs in sequence, each to its rung (`run.stop_at`).
    Finished arms are skipped (resume at target). Interrupt = save the current arm and stop the queue.
    """),
            mo.ui.table(
                [{"run": arm.run, **arm.model_overrides, **arm.overrides} for arm in study_arms], selection=None
            ),
            study_shutdown,
            study_button,
        ]
    )
    return study_arms, study_button, study_shutdown


@app.cell
def study_train(
    ae_stage,
    geometries,
    image_set,
    mo,
    model_config,
    progress_view,
    store,
    study_arms,
    study_button,
    study_shutdown,
    torch,
):
    import gc as _gc
    from time import sleep as _sleep
    from urllib import request as _urllib_request

    from lpap.runtime.config import load as _load  # fresh after --hot (the session cell keeps the old one)
    from lpap.runtime.config import load_model as _load_model

    mo.stop(not study_button.value, mo.md("_Press **Run study**. Interrupt the kernel to save and stop._"))
    study_results = {}
    _interrupted = False
    try:
        for _arm in study_arms:
            _model = _load_model(_arm.model_overrides) if _arm.model_overrides else model_config
            _config = _load(ae_stage.AEStageConfig, "ae", _arm.overrides)
            _result = ae_stage.train(
                _model, _config, geometries, image_set, store, progress_view(_arm.run), name=_arm.run
            )
            study_results[_arm.run] = (_result.step, _result.reason, _result.best)
            torch._dynamo.reset()
            _gc.collect()
            torch.cuda.empty_cache()
            if _result.reason == "interrupt":
                _interrupted = True
                break
            if _result.reason == "budget":
                break
    finally:
        if study_shutdown.value and not _interrupted:
            _sleep(2.0)
            try:
                _args = open("/proc/1/cmdline").read().split("\x00")
                _port = _args[_args.index("--port") + 1] if "--port" in _args else "8080"
                _headers = {}
                if "--token-password" in _args:
                    _headers["Authorization"] = f"Bearer {_args[_args.index('--token-password') + 1]}"
                _req = _urllib_request.Request(
                    f"http://127.0.0.1:{_port}/api/kernel/shutdown", data=b"", headers=_headers, method="POST"
                )
                _urllib_request.urlopen(_req, timeout=10).read()
            except Exception as _err:
                print(f"auto-shutdown failed: {_err}")
    study_results
    return (study_results,)


if __name__ == "__main__":
    app.run()
