"""Stage 3: one surrogate per lossy pair, trained by CE on energy-bank rows (FOUNDATION §4.2, §5).

Inputs are fixed bank energies, so the CE trains the surrogate only (there is
no encoder in this stage). Targets are exact LPAP local classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from lpap.data import EnergyBank
from lpap.geometry import PairGeometry
from lpap.losses import accuracies, power_tag, surrogate_ce
from lpap.lpap import exact_code
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig, to_dict
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.run import BEST, ProgressFn, RunConfig, RunResult, run
from lpap.stages.flow import learning_rate, variant_tag
from lpap.surrogate import Surrogate


def run_name(pair: str, *, ce_weight_power: float = 1.0, flow_tag: str = "") -> str:
    tags = []
    if flow_tag:
        tags.append(flow_tag)
    if ce_weight_power != 1.0:
        tags.append(f"ce{power_tag(ce_weight_power)}")
    return f"surrogate-{'-'.join(tags)}-{pair}" if tags else f"surrogate-{pair}"


@dataclass(frozen=True)
class SurrogateStageConfig:
    seed: int
    batch_size: int
    learning_rate: float
    warmup_steps: int
    min_lr_ratio: float
    max_grad_norm: float
    ce_weight_power: float
    compile: bool
    bf16: bool
    validation_batch_size: int
    validation_batch_count: int
    run: RunConfig


class SurrogateTask:
    best_metric = "surrogate_ce"

    def __init__(
        self, model: ModelConfig, config: SurrogateStageConfig, geometry: PairGeometry, bank: EnergyBank
    ) -> None:
        self.config = config
        self.geometry = geometry
        self.bank = bank
        self.device = bank.device
        torch.manual_seed(config.seed)
        self.surrogate = Surrogate(geometry, model.surrogate).to(self.device)
        self.train_surrogate = torch.compile(self.surrogate) if config.compile else self.surrogate
        self.optimizer = torch.optim.AdamW(self.surrogate.parameters(), lr=config.learning_rate)
        self.generator = torch.Generator().manual_seed(config.seed)
        self.step = 0
        self.validation_energies = bank.validation_batches(config.validation_batch_size, config.validation_batch_count)

    def train_step(self) -> dict[str, torch.Tensor]:
        self.surrogate.train()
        rate = learning_rate(self.config, self.step)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        energy = self.bank.sample_train(self.config.batch_size, self.generator)
        code = exact_code(energy, self.geometry)
        tokens = self.geometry.fold(energy)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.config.bf16):
            logits = self.train_surrogate(tokens)
        loss = surrogate_ce(logits, code, power=self.config.ce_weight_power)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.surrogate.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        self.step += 1
        accuracy, weighted = accuracies(logits, code.local_classes, code.amplitudes.abs())
        return {
            "surrogate_ce": loss.detach(),
            "accuracy": accuracy,
            "weighted_accuracy": weighted,
            "grad_norm": grad_norm,
            "lr": rate,
        }

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Fixed validation bank rows, fp32 eager forward."""
        self.surrogate.eval()
        totals: dict[str, float] = {}
        for energy in self.validation_energies:
            code = exact_code(energy, self.geometry)
            logits = self.surrogate(self.geometry.fold(energy))
            accuracy, weighted = accuracies(logits, code.local_classes, code.amplitudes.abs())
            metrics = {
                "surrogate_ce": surrogate_ce(logits, code, power=self.config.ce_weight_power),
                "accuracy": accuracy,
                "weighted_accuracy": weighted,
            }
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + float(value) / len(self.validation_energies)
        return totals

    def state_dict(self) -> dict[str, Any]:
        return {
            "surrogate": self.surrogate.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "generator": self.generator.get_state(),
            "step": self.step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.surrogate.load_state_dict(state["surrogate"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"])
        self.step = state["step"]

    def weights(self) -> dict[str, Any]:
        return {"surrogate": self.surrogate.state_dict()}


def train(
    model: ModelConfig,
    config: SurrogateStageConfig,
    geometry: PairGeometry,
    bank: EnergyBank,
    store: ArtifactStore,
    progress: ProgressFn | None = None,
) -> RunResult:
    """Train the surrogate of one lossy pair into run ``surrogate[-<flow_tag>][-ce<p>]-<pair>``."""
    task = SurrogateTask(model, config, geometry, bank)
    resolved = {"model": to_dict(model), "stage": to_dict(config), "pair": geometry.name}
    name = run_name(geometry.name, ce_weight_power=config.ce_weight_power, flow_tag=variant_tag(model))
    return run(task, run=name, config=resolved, run_config=config.run, store=store, progress=progress)


def load_surrogate(
    model: ModelConfig,
    geometry: PairGeometry,
    store: ArtifactStore,
    device: torch.device | str,
    *,
    ce_weight_power: float = 1.0,
) -> Surrogate:
    """Best surrogate of one pair, for stage 5."""
    name = run_name(geometry.name, ce_weight_power=ce_weight_power, flow_tag=variant_tag(model))
    path = store.fetch(name, BEST)
    if path is None:
        raise FileNotFoundError(f"no surrogate best checkpoint for {name}; run stage 3 first")
    payload = checkpoint.load(path)
    saved_model = payload["config"]["model"]
    saved_normalize = saved_model.get("normalize", False)
    if saved_normalize != model.normalize:
        raise ValueError(f"{name} was trained with normalize={saved_normalize}, not {model.normalize}")
    saved_prior_kind = saved_model.get("prior", {}).get("kind", "lognormal")
    if saved_prior_kind != model.prior.kind:
        raise ValueError(f"{name} was trained with prior.kind={saved_prior_kind!r}, not {model.prior.kind!r}")
    saved_power = payload["config"]["stage"].get("ce_weight_power", 1.0)
    if saved_power != ce_weight_power:
        raise ValueError(f"{name} was trained with ce_weight_power={saved_power}, not {ce_weight_power}")
    surrogate = Surrogate(geometry, model.surrogate)
    surrogate.load_state_dict(payload["weights"]["surrogate"])
    return surrogate.to(device)
