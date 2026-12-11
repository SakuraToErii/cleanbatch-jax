"""Per-seed TensorBoard events, evaluation records and policy artifacts."""

import csv
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from types import TracebackType

import numpy as np
from jax import Array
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
    ) -> None:
        self.seed = seed
        self.config: dict[str, ConfigValue] = asdict(config)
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

    def __enter__(self) -> "RunLogger":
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


def write_exp_seeds_manifest(output_dir: str | Path, loggers: list[RunLogger]) -> None:
    if len(loggers) < 2:
        return
    output_root = Path(output_dir).resolve()
    manifest = {
        "schema": 1,
        "seeds": [
            {"seed": logger.seed, "dir": logger.directory.resolve().relative_to(output_root).as_posix()}
            for logger in loggers
        ],
    }
    with TemporaryDirectory(dir=output_root) as temporary_directory:
        pending_path = Path(temporary_directory) / "exp_seeds.json"
        pending_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending_path.replace(output_root / "exp_seeds.json")
