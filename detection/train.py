import argparse
from pathlib import Path

import yaml


def model_stem(model_name: str) -> str:
    return Path(model_name).stem


def resolve_path(path: str, root: Path) -> str:
    value = Path(path)
    if value.is_absolute():
        return str(value)
    return str((root / value).resolve())


def load_config(config_path: str) -> tuple[dict, Path]:
    config_file = Path(config_path).resolve()
    with config_file.open(encoding="utf-8") as f:
        return yaml.safe_load(f), config_file.parent.parent


def build_train_args(config: dict, repo_root: Path, model_name: str, run_prefix: str) -> dict:
    train_args = dict(config["train"])
    augment_args = train_args.pop("augment", {})
    train_args["data"] = resolve_path(train_args["data"], repo_root)
    train_args.setdefault("project", str(repo_root / "runs" / "detect"))
    train_args.setdefault("name", f"{run_prefix}_{model_stem(model_name)}")
    return {**train_args, **augment_args}


def train_model(model_name: str, train_args: dict):
    from ultralytics import YOLO

    return YOLO(model_name).train(**train_args)


def train_experiment(config_path: str, models: list[str] | None = None, run_prefix: str = "ycbv"):
    config, repo_root = load_config(config_path)
    model_names = models or [config["model"]["name"]]
    results = {}

    for model_name in model_names:
        train_args = build_train_args(config, repo_root, model_name, run_prefix)
        results[model_name] = train_model(model_name, train_args)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run repeatable YOLO training experiments for model comparison"
    )
    parser.add_argument("--config", default="configs/yolo_train.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--run-prefix", default="ycbv")
    args = parser.parse_args()

    train_experiment(args.config, models=args.models, run_prefix=args.run_prefix)


if __name__ == "__main__":
    main()
