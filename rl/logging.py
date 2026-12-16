"""Per-seed TensorBoard events, evaluation records and policy artifacts."""

import csv
import json
import os
import re
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import get_ident
from types import TracebackType
from typing import Literal, Self

import jax
import numpy as np
from jax import Array, monitoring
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
from tensorboard.compat.proto.tensor_pb2 import TensorProto
from tensorboard.compat.proto.types_pb2 import DT_STRING
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from rl.checkpoint import save_checkpoint
from rl.config import ConfigValue, to_toml
from rl.eval import EvaluationResult
from rl.jax_utils import ObsNormState


class EventWriter:
    def __init__(self, directory: str | Path) -> None:
        self.writer = EventFileWriter(str(directory))

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        summary = Summary(value=[Summary.Value(tag=tag, simple_value=float(value))])
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))

    def add_text(self, tag: str, value: str, step: int = 0) -> None:
        summary = Summary(
            value=[
                Summary.Value(
                    tag=tag,
                    tensor=TensorProto(dtype=DT_STRING, string_val=[value.encode("utf-8")]),
                    metadata=SummaryMetadata(plugin_data=SummaryMetadata.PluginData(plugin_name="text")),
                )
            ]
        )
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


class RunLogger:
    def __init__[Config](
        self,
        config: Config,
        *,
        seed: int,
        run_name: str,
        output_dir: str | Path = "runs",
        directory: str | Path | None = None,
    ) -> None:
        self.seed = seed
        self.config: dict[str, ConfigValue] = asdict(config)
        if directory is not None:
            self.directory = Path(directory)
            self.directory.mkdir(parents=True, exist_ok=True)
        else:
            output_root = Path(output_dir)
            output_root.mkdir(parents=True, exist_ok=True)
            sanitized_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_name)[:100]
            self.directory = Path(mkdtemp(prefix=f"{sanitized_name}__s{seed}__", dir=output_root))
        self.best_path = self.directory / "best.npz"
        self.final_path = self.directory / "final.npz"
        self.eval_path = self.directory / "eval.csv"
        self.eval_path.write_text("step,mean,std\n", encoding="utf-8")
        config_text = to_toml(config)
        (self.directory / "config.toml").write_text(config_text, encoding="utf-8")
        self.events = EventWriter(self.directory)
        self.events.add_text("hyperparameters", f"```toml\n{config_text}```")
        self.final_validation: tuple[int, EvaluationResult] | None = None
        self.best_validation: tuple[int, EvaluationResult] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def scalar(self, tag: str, value: float, step: int) -> None:
        self.events.add_scalar(tag, value, step)

    def validation(
        self,
        step: int,
        result: EvaluationResult,
        actor: dict[str, Array | np.ndarray],
        *,
        obs_norm_state: ObsNormState | None = None,
    ) -> None:
        self.scalar("eval/return_mean", result.mean, step)
        self.scalar("eval/return_std", result.std, step)
        with self.eval_path.open("a", newline="", encoding="utf-8") as eval_file:
            csv.writer(eval_file).writerow((step, result.mean, result.std))
        self.final_validation = step, result
        if self.best_validation is None or result.mean > self.best_validation[1].mean:
            save_checkpoint(self.best_path, self.config, actor, obs_norm_state=obs_norm_state)
            self.best_validation = step, result
        self.events.flush()

    def finish(
        self,
        final_test: EvaluationResult,
        best_test: EvaluationResult,
        actor: dict[str, Array | np.ndarray],
        *,
        obs_norm_state: ObsNormState | None = None,
    ) -> None:
        assert self.final_validation is not None and self.best_validation is not None
        final_step, final_result = self.final_validation
        best_step, best_result = self.best_validation
        save_checkpoint(self.final_path, self.config, actor, obs_norm_state=obs_norm_state)
        self.scalar("test/return_mean", final_test.mean, final_step)
        self.scalar("test/return_std", final_test.std, final_step)
        results = {
            "final": {"step": final_step, "validation": asdict(final_result), "test": asdict(final_test)},
            "best": {"step": best_step, "validation": asdict(best_result), "test": asdict(best_test)},
        }
        (self.directory / "eval.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def close(self) -> None:
        self.events.close()


type TrainingPhase = Literal["action", "env_step", "collection", "replay", "rnd", "update"]


class TrainingTimer:
    """Group throughput and optional mean phase latency per reporting window."""

    def __init__(self, loggers: list[RunLogger], *, profile: bool, steady_interval: int = 1) -> None:
        self.loggers = loggers
        self.profile = profile
        self.elapsed: dict[TrainingPhase, float] = {}
        self.calls: dict[TrainingPhase, int] = {}
        self.compile_seconds = 0.0
        self.steady_interval = steady_interval
        self.steady_start: tuple[int, float] | None = None

    def __enter__(self) -> Self:
        self.owner = get_ident()
        monitoring.register_event_duration_secs_listener(self._on_duration)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        monitoring.unregister_event_duration_listener(self._on_duration)

    def _on_duration(self, event: str, duration_secs: float, **kwargs: str | int) -> None:
        # JAX listeners are process-wide. Exclude evaluation workers and other trainers.
        if event == "/jax/core/compile/backend_compile_duration" and get_ident() == self.owner:
            self.compile_seconds += duration_secs

    def start[Tree](self, initial_state: Tree) -> None:
        if self.profile:
            jax.block_until_ready(initial_state)
            for logger in self.loggers:
                logger.scalar("perf/setup_compile_ms", self.compile_seconds * 1000, 0)
        self.compile_seconds = 0.0
        self.started = time.perf_counter()

    def begin(self) -> None:
        if self.profile:
            self.phase_start = time.perf_counter()

    def lap[Tree](self, phase: TrainingPhase, ready: Tree | None = None) -> None:
        if not self.profile:
            return
        if ready is not None:
            jax.block_until_ready(ready)
        now = time.perf_counter()
        self.elapsed[phase] = self.elapsed.get(phase, 0.0) + (now - self.phase_start)
        self.calls[phase] = self.calls.get(phase, 0) + 1
        self.phase_start = now

    def report(self, step: int, *, learning: bool) -> None:
        now = time.perf_counter()
        rate = step / (now - self.started)
        metrics = {"steps_per_second": rate, "aggregate_steps_per_second": rate * len(self.loggers)}
        # Validation can split one steady window into several shorter reports.
        if not learning:
            self.steady_start = None
        elif self.steady_start is None or self.compile_seconds:
            self.steady_start = step, now
        else:
            start_step, start_time = self.steady_start
            if step - start_step >= self.steady_interval:
                metrics["steady_steps_per_second"] = (step - start_step) / (now - start_time)
                self.steady_start = step, now
        if self.profile:
            metrics["compile_ms"] = self.compile_seconds * 1000
            for phase, elapsed in self.elapsed.items():
                metrics[f"{phase}_ms"] = 1000 * elapsed / self.calls[phase]
            self.elapsed.clear()
            self.calls.clear()
        for logger in self.loggers:
            for name, value in metrics.items():
                logger.scalar(f"perf/{name}", value, step)
        self.compile_seconds = 0.0

    def report_eval(self, step: int, wait_seconds: float) -> None:
        if self.profile:
            for logger in self.loggers:
                logger.scalar("perf/eval_wait_ms", wait_seconds * 1000, step)


def create_run_loggers[Config](
    resources: ExitStack,
    config: Config,
    seeds: Sequence[int],
    *,
    run_name: str,
    output_dir: str | Path = "runs",
) -> list[RunLogger]:
    """Create per-seed loggers; multi-seed groups get a unique directory and manifest."""
    if getattr(config, "seeds", ""):
        config = replace(config, seeds="")
    if len(seeds) == 1:
        seed = seeds[0]
        return [
            resources.enter_context(
                RunLogger(replace(config, seed=seed), seed=seed, run_name=run_name, output_dir=output_dir)
            )
        ]
    output_root = Path(output_dir)
    expctl_run_directory = os.environ.get("EXP_RUN_DIR")
    expctl_output_root = None
    if expctl_run_directory and os.environ.get("EXP_SEEDS"):
        expctl_output_root = Path(expctl_run_directory)
        # expctl sets EXP_RUN_DIR to the Pod output mount or the local run parent.
        if "EXP_OUTPUTS" not in os.environ:
            expctl_output_root /= "out"
        output_root = expctl_output_root
    output_root.mkdir(parents=True, exist_ok=True)
    sanitized_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_name)[:100]
    group_directory = Path(mkdtemp(prefix=f"{sanitized_name}__", dir=output_root))
    loggers = [
        resources.enter_context(
            RunLogger(
                replace(config, seed=seed),
                seed=seed,
                run_name=run_name,
                directory=group_directory / f"s{seed}",
            )
        )
        for seed in seeds
    ]
    write_exp_seeds_manifest(expctl_output_root or group_directory, loggers)
    return loggers


def write_exp_seeds_manifest(manifest_dir: str | Path, loggers: list[RunLogger]) -> Path | None:
    if len(loggers) < 2:
        return None
    manifest_root = Path(manifest_dir).resolve()
    manifest = {
        "schema": 1,
        "seeds": [
            {"seed": logger.seed, "dir": logger.directory.resolve().relative_to(manifest_root).as_posix()}
            for logger in loggers
        ],
    }
    manifest_path = manifest_root / "exp_seeds.json"
    with TemporaryDirectory(dir=manifest_root) as temporary_directory:
        pending_path = Path(temporary_directory) / "exp_seeds.json"
        pending_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending_path.replace(manifest_path)
    return manifest_path
