"""Flat dataclass configuration with TOML inheritance and CLI overrides."""

import argparse
import json
import math
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import fields
from difflib import get_close_matches
from pathlib import Path
from types import UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints

type ConfigValue = bool | int | float | str | None


class ConfigError(ValueError):
    """Invalid configuration input."""


def parse_seed_spec(raw: str) -> tuple[int, ...]:
    seeds: list[int] = []
    for segment in raw.split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", segment.strip())
        if match is None:
            raise ConfigError(f"Invalid seed specification {raw!r}")
        start = int(match[1])
        stop = start if match[2] is None else int(match[2])
        if start > stop or stop >= 2**32:
            raise ConfigError(f"Invalid seed range {segment!r}; seeds must be in [0, 2**32)")
        seeds.extend(range(start, stop + 1))
    return tuple(dict.fromkeys(seeds))


def load_toml_file(path: str | Path) -> dict[str, object]:
    def read(config_path: Path, lineage: tuple[Path, ...]) -> dict[str, object]:
        config_path = config_path.resolve()
        if config_path in lineage:
            cycle = " -> ".join(str(source) for source in (*lineage, config_path))
            raise ConfigError(f"TOML inheritance cycle: {cycle}")
        try:
            with config_path.open("rb") as config_file:
                contents = tomllib.load(config_file)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ConfigError(f"Could not read {config_path}: {error}") from error
        bases = contents.pop("base", [])
        if isinstance(bases, str):
            bases = [bases]
        if not isinstance(bases, list) or not all(isinstance(base, str) and base for base in bases):
            raise ConfigError(f"{config_path}: base must be a path or a list of paths")
        merged: dict[str, object] = {}
        for base in bases:
            merged.update(read(config_path.parent / base, (*lineage, config_path)))
        return merged | contents

    return read(Path(path), ())


def coerce_config_value(field_name: str, value: object, annotation: type[ConfigValue]) -> ConfigValue:
    origin = get_origin(annotation)
    choices = get_args(annotation)
    if origin is UnionType or origin is Union:
        if type(None) in choices:
            if value is None:
                return None
            for choice in choices:
                if choice is not type(None):
                    try:
                        return coerce_config_value(field_name, value, choice)
                    except ConfigError:
                        continue
            if isinstance(value, str) and value.lower() in ("none", "null"):
                return None
    elif origin is Literal:
        for choice in choices:
            try:
                converted = coerce_config_value(field_name, value, type(choice))
            except ConfigError:
                continue
            if converted == choice:
                return converted
    elif annotation is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            if value.lower() in ("true", "yes", "on", "1"):
                return True
            if value.lower() in ("false", "no", "off", "0"):
                return False
    elif annotation is int:
        if type(value) is int:
            return value
        if isinstance(value, str):
            text = value.replace("_", "")
            if re.fullmatch(r"[+-]?[0-9]+", text):
                return int(text)
            try:
                converted = float(text)
            except (OverflowError, ValueError):
                pass
            else:
                if math.isfinite(converted) and converted.is_integer():
                    return int(converted)
    elif annotation is float:
        if type(value) in (int, float) or isinstance(value, str):
            try:
                converted = float(value)
            except (OverflowError, ValueError):
                pass
            else:
                if math.isfinite(converted):
                    return converted
    elif annotation is str and isinstance(value, str):
        return value
    raise ConfigError(f"{field_name}: expected {annotation}, got {value!r}")


def load_config[Config](
    cls: type[Config],
    config_paths: Sequence[str | Path] = (),
    overrides: Mapping[str, object] | None = None,
) -> Config:
    annotations = get_type_hints(cls)
    field_names = {field.name for field in fields(cls) if field.init}
    values: dict[str, ConfigValue] = {}
    for source in [*(load_toml_file(path) for path in config_paths), overrides or {}]:
        for field_name, value in source.items():
            if field_name not in field_names:
                suggestions = get_close_matches(field_name, sorted(field_names), n=1)
                hint = f"; did you mean {suggestions[0]!r}?" if suggestions else ""
                raise ConfigError(f"Unknown configuration key {field_name!r}{hint}")
            values[field_name] = coerce_config_value(field_name, value, annotations[field_name])
    try:
        return cls(**values)
    except TypeError as error:
        raise ConfigError(str(error)) from error


def to_toml(config: object) -> str:
    lines: list[str] = []
    for field in fields(config):
        value = getattr(config, field.name)
        if value is None:
            continue
        if isinstance(value, bool):
            encoded = "true" if value else "false"
        elif isinstance(value, str):
            encoded = json.dumps(value, ensure_ascii=False).replace("\x7f", r"\u007f")
        elif type(value) in (int, float):
            encoded = repr(value)
        else:
            raise ConfigError(f"{field.name}: cannot serialize {value!r} to flat TOML")
        lines.append(f"{field.name} = {encoded}\n")
    return "".join(lines)


def parse_cli[Config](cls: type[Config], argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", action="extend", nargs="+", default=[], metavar="FILE")
    parser.add_argument("--overlay", action="extend", nargs="+", default=[], metavar="FILE")
    parser.add_argument("--print-config", action="store_true")
    for field in fields(cls):
        if field.init:
            parser.add_argument(
                "--" + field.name.replace("_", "-"), dest=field.name, default=argparse.SUPPRESS
            )
    arguments = sys.argv[1:] if argv is None else argv
    # Normalize option spellings without changing values like file paths or experiment names.
    normalized = []
    for argument in arguments:
        option, separator, value = argument.partition("=")
        normalized.append(option.replace("_", "-") + separator + value if option.startswith("--") else argument)
    options = vars(parser.parse_args(normalized))
    config_paths = options.pop("config") + options.pop("overlay")
    print_config = options.pop("print_config")
    try:
        config = load_config(cls, config_paths, options)
    except ConfigError as error:
        parser.error(str(error))
    if print_config:
        print(to_toml(config), end="")
        parser.exit()
    return config
