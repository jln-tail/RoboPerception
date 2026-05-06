import argparse
import shutil
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def build_tensorrt_engine(config_path: str, onnx_path: str | None = None, engine_path: str | None = None) -> Path:
    config = load_config(config_path).get("tensorrt", {})
    onnx = resolve_path(onnx_path or config.get("onnx_path", "models/yolo/ycbv_yolo11s_pbr.onnx"))
    engine = resolve_path(engine_path or config.get("engine_path", "models/yolo/ycbv_yolo11s_pbr.engine"))
    engine.parent.mkdir(parents=True, exist_ok=True)

    trtexec = config.get("trtexec", "trtexec")
    if shutil.which(trtexec) is None and not Path(trtexec).is_file():
        return build_tensorrt_engine_python(onnx, engine, config)

    cmd = [
        trtexec,
        f"--onnx={onnx}",
        f"--saveEngine={engine}",
        f"--memPoolSize=workspace:{int(config.get('workspace_size_gb', 4)) * 1024}",
    ]
    cmd.extend(precision_args(config.get("precision", "fp16")))
    cmd.extend(shape_args(config))

    subprocess.run(cmd, check=True)
    return engine


def build_tensorrt_engine_python(onnx: Path, engine: Path, config: dict) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

    builder = trt.Builder(logger)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not onnx.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx}")

    if not parser.parse(onnx.read_bytes()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"failed to parse ONNX file:\n{errors}")

    builder_config = builder.create_builder_config()
    workspace_bytes = int(config.get("workspace_size_gb", 4)) * 1024**3
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    set_python_precision(builder, builder_config, config.get("precision", "fp16"))

    if config.get("dynamic", True):
        profile = create_optimization_profile(builder, config)
        builder_config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, builder_config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")

    engine.write_bytes(serialized)
    return engine


def set_python_precision(builder, builder_config, precision: str) -> None:
    import tensorrt as trt

    precision = precision.lower()
    if precision == "fp32":
        return
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("FP16 is not supported efficiently on this TensorRT platform")
        builder_config.set_flag(trt.BuilderFlag.FP16)
        return
    if precision == "int8":
        raise ValueError("INT8 engine build requires calibration and is not supported by this script")
    raise ValueError(f"unsupported TensorRT precision: {precision}")


def create_optimization_profile(builder, config: dict):
    input_name = config.get("input_name", "images")
    channels = int(config.get("channels", 3))
    imgsz = int(config.get("imgsz", 640))
    min_batch = int(config.get("min_batch", 1))
    opt_batch = int(config.get("opt_batch", 1))
    max_batch = int(config.get("max_batch", 1))

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        (min_batch, channels, imgsz, imgsz),
        (opt_batch, channels, imgsz, imgsz),
        (max_batch, channels, imgsz, imgsz),
    )
    return profile


def precision_args(precision: str) -> list[str]:
    precision = precision.lower()
    if precision == "fp16":
        return ["--fp16"]
    if precision == "int8":
        return ["--int8"]
    if precision == "fp32":
        return []
    raise ValueError(f"unsupported TensorRT precision: {precision}")


def shape_args(config: dict) -> list[str]:
    if not config.get("dynamic", True):
        return []

    input_name = config.get("input_name", "images")
    channels = int(config.get("channels", 3))
    imgsz = int(config.get("imgsz", 640))
    min_batch = int(config.get("min_batch", 1))
    opt_batch = int(config.get("opt_batch", 1))
    max_batch = int(config.get("max_batch", 1))
    return [
        f"--minShapes={input_name}:{min_batch}x{channels}x{imgsz}x{imgsz}",
        f"--optShapes={input_name}:{opt_batch}x{channels}x{imgsz}x{imgsz}",
        f"--maxShapes={input_name}:{max_batch}x{channels}x{imgsz}x{imgsz}",
    ]


def load_config(path: str) -> dict:
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a TensorRT engine from ONNX")
    parser.add_argument("--config", default="configs/deploy.yaml")
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--engine", default=None)
    args = parser.parse_args()

    print(build_tensorrt_engine(args.config, onnx_path=args.onnx, engine_path=args.engine))
