import json

import pytest
import torch

from lpap.runtime import checkpoint
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.log import read_series
from lpap.runtime.plot import loss_curve_svg
from lpap.runtime.run import BEST, GALLERY, LAST, LOG, STATUS, RunConfig, run


class CountingTask:
    """Loss = 1 / (1 + weight); each step adds 1 to the weight."""

    best_metric = "loss"

    def __init__(self, interrupt_at=None, fail_at=None):
        self.weight = torch.zeros(())
        self.interrupt_at = interrupt_at
        self.fail_at = fail_at
        self.steps = 0

    def train_step(self):
        self.steps += 1
        if self.steps == self.interrupt_at:
            raise KeyboardInterrupt
        if self.steps == self.fail_at:
            return {"loss": torch.tensor(float("nan"))}
        self.weight += 1
        sparse = {"even": float(self.weight)} if self.steps % 2 == 0 else {}
        return {"loss": 1.0 / (1.0 + self.weight), **sparse}

    def validate(self):
        return {"loss": float(1.0 / (1.0 + self.weight))}

    def state_dict(self):
        return {"weight": self.weight.clone()}

    def load_state_dict(self, state):
        self.weight = state["weight"].clone()

    def weights(self):
        return {"weight": self.weight.clone()}


def config(steps=20, **changes):
    values = dict(steps=steps, budget_minutes=60.0, log_every=1, validate_every=5, checkpoint_every=5, upload_every=10)
    return RunConfig(**{**values, **changes})


def test_runs_to_target_and_writes_artifacts(tmp_path):
    store = ArtifactStore(tmp_path, None)
    seen = []
    result = run(CountingTask(), run="r", config={"a": 1}, run_config=config(), store=store, progress=seen.append)
    assert (result.step, result.reason) == (20, "target")
    last = checkpoint.load(store.local("r", LAST))
    assert last["step"] == 20 and float(last["task"]["weight"]) == 20.0
    assert checkpoint.load(store.local("r", BEST))["step"] == 20
    assert [step for step, _ in read_series(store.local("r", LOG), "validation", "loss")] == [5, 10, 15, 20]
    assert json.loads((tmp_path / STATUS).read_text())["state"] == "target"
    assert seen[-1]["step"] == 20


def test_interrupt_saves_and_resume_continues(tmp_path):
    store = ArtifactStore(tmp_path, None)
    first = run(CountingTask(interrupt_at=8), run="r", config={}, run_config=config(), store=store)
    assert (first.step, first.reason) == (7, "interrupt")
    assert checkpoint.load(store.local("r", LAST))["step"] == 7

    task = CountingTask()
    second = run(task, run="r", config={}, run_config=config(), store=store)
    assert (second.step, second.reason) == (20, "target")
    assert float(task.weight) == 20.0 and task.steps == 13
    steps = [step for step, _ in read_series(store.local("r", LOG), "train", "loss")]
    assert steps == list(range(1, 21))


def test_resume_drops_log_rows_after_the_checkpoint(tmp_path):
    store = ArtifactStore(tmp_path, None)
    run(CountingTask(), run="r", config={}, run_config=config(steps=7, checkpoint_every=100), store=store)
    # Simulate a lost final save: roll the checkpoint back to step 5.
    state = checkpoint.load(store.local("r", LAST))
    state["step"], state["task"]["weight"] = 5, torch.tensor(5.0)
    checkpoint.save(state, store.local("r", LAST))
    run(CountingTask(), run="r", config={}, run_config=config(steps=7), store=store)
    steps = [step for step, _ in read_series(store.local("r", LOG), "train", "loss")]
    assert steps == list(range(1, 8))


def test_stop_at_pauses_and_a_later_rung_resumes(tmp_path):
    store = ArtifactStore(tmp_path, None)
    first = run(CountingTask(), run="r", config={}, run_config=config(stop_at=12), store=store)
    assert (first.step, first.reason) == (12, "stop_at")
    validated = [step for step, _ in read_series(store.local("r", LOG), "validation", "loss")]
    assert validated == [5, 10, 12]
    second = run(CountingTask(), run="r", config={}, run_config=config(), store=store)
    assert (second.step, second.reason) == (20, "target")


def test_budget_stops_the_run(tmp_path):
    result = run(
        CountingTask(), run="r", config={}, run_config=config(budget_minutes=0.0), store=ArtifactStore(tmp_path, None)
    )
    assert (result.step, result.reason) == (0, "budget")


def test_non_finite_metrics_fail_without_overwriting_last(tmp_path):
    store = ArtifactStore(tmp_path, None)
    with pytest.raises(FloatingPointError):
        run(CountingTask(fail_at=7), run="r", config={}, run_config=config(), store=store)
    assert checkpoint.load(store.local("r", LAST))["step"] == 5
    assert json.loads((tmp_path / STATUS).read_text())["state"] == "failed"


def test_train_metrics_are_averaged_over_the_log_window(tmp_path):
    store = ArtifactStore(tmp_path, None)
    run(CountingTask(), run="r", config={}, run_config=config(steps=4, log_every=2), store=store)
    logged = [value for _, value in read_series(store.local("r", LOG), "train", "loss")]
    assert logged == pytest.approx([(1 / 2 + 1 / 3) / 2, (1 / 4 + 1 / 5) / 2])
    # Metrics reported on some steps only are averaged over those steps.
    assert [value for _, value in read_series(store.local("r", LOG), "train", "even")] == [2.0, 4.0]


def test_gallery_only_written_on_best_and_preserved_across_resume(tmp_path):
    class SpikeTask(CountingTask):
        def __init__(self, val_losses):
            super().__init__()
            self.val_losses = iter(val_losses)
            self.gallery_steps = []

        def validate(self):
            return {"loss": next(self.val_losses)}

        def gallery(self, path):
            step = int(self.weight.item())
            self.gallery_steps.append(step)
            path.write_bytes(f"step-{step}".encode())

    store = ArtifactStore(tmp_path, None)
    seen = []
    first_task = SpikeTask([0.5, 0.2, 0.35])
    run(first_task, run="r", config={}, run_config=config(steps=20, stop_at=15), store=store, progress=seen.append)
    assert first_task.gallery_steps == [5, 10]
    assert store.local("r", GALLERY).read_bytes() == b"step-10"
    val_events = [e for e in seen if "validation" in e]
    assert [(e["step"], e["best_step"]) for e in val_events] == [(5, 5), (10, 10), (15, 10)]

    # Resume: existing best_step and gallery appear immediately; worse val keeps step-10 gallery.
    resumed_events = []
    second_task = SpikeTask([0.3])
    run(second_task, run="r", config={}, run_config=config(steps=20), store=store, progress=resumed_events.append)
    assert second_task.gallery_steps == []
    assert store.local("r", GALLERY).read_bytes() == b"step-10"
    assert resumed_events[0]["best_step"] == 10
    assert resumed_events[0]["gallery"] == store.local("r", GALLERY)


def test_loss_curve_svg_handles_empty_single_log_and_linear():
    empty = loss_curve_svg([], [], metric="image_l2")
    assert "<svg" in empty and "Waiting for image_l2" in empty

    single = loss_curve_svg([(25, 0.4)], [], metric="image_l2", best_step=None, best_value=float("inf"))
    assert "<svg" in single and "<circle" in single

    log_svg = loss_curve_svg(
        [(i * 25, 0.5 / (1 + 0.01 * i)) for i in range(1, 600)],
        [(500, 0.2), (1000, 0.08), (1500, 0.09)],
        metric="image_l2",
        best_step=1000,
        best_value=0.08,
    )
    assert "(log)" in log_svg and "best 0.08 @ 1,000" in log_svg and "<polyline" in log_svg

    linear_svg = loss_curve_svg([(1, -0.5), (2, 0.2)], [(2, 0.1)], metric="obj", best_step=2, best_value=0.1)
    assert "(log)" not in linear_svg and "best 0.1 @ 2" in linear_svg


def test_parent_forks_a_child_run_from_its_checkpoint(tmp_path):
    store = ArtifactStore(tmp_path, None)
    run(CountingTask(), run="p", config={}, run_config=config(steps=10), store=store)
    task = CountingTask()
    child = run(task, run="c", config={}, run_config=config(steps=15, parent="p@ignored"), store=store)
    assert (child.step, child.reason) == (15, "target")
    assert float(task.weight) == 15.0 and task.steps == 5
    assert checkpoint.load(store.local("p", LAST))["step"] == 10
    steps = [step for step, _ in read_series(store.local("c", LOG), "train", "loss")]
    assert steps == list(range(1, 16))


def test_missing_parent_fails(tmp_path):
    store = ArtifactStore(tmp_path, None)
    with pytest.raises(FileNotFoundError):
        run(CountingTask(), run="c", config={}, run_config=config(parent="nope"), store=store)
