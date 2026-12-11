"""Known spatial and temporal model combinations for the workbench."""
from pathlib import Path

BUNDLES = {
    "V16": ("checkpoints/v16-vision-fixed-01/model.onnx", None),
    "V16.1": ("checkpoints/v16.1-vision-20261203/model.onnx", None),
    "V16.1 + GRU": ("checkpoints/v16.1-vision-20261203/model.onnx", "checkpoints/v16.1-gru-20261203/gru.onnx"),
    "V16.2": ("checkpoints/v16.2-space-e8072fda/model.onnx", "checkpoints/v16.2-gru-paired-471fed00/gru.onnx"),
    "V17": ("checkpoints/v16.2-space-e8072fda/model.onnx", "checkpoints/v16.2-gru-paired-471fed00/gru.onnx"),
    "V17.2": ("checkpoints/v16.2-space-e8072fda/model.onnx", "checkpoints/v16.2-gru-paired-471fed00/gru.onnx"),
}


def model_args(name):
    spatial, temporal = BUNDLES[name]
    args = ["--model", spatial]
    if temporal:
        args.extend(("--sequence-model", temporal))
    for path in args[1::2]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name} 权重文件不存在：{path}")
    if name in ("V17","V17.2"):
        from ..sources import read_json
        config = read_json(Path("configs/video-v17.json"))
        args.append("--v17")
        if name == "V17.2":
            path = Path("configs/video-v17.2.json")
            candidate = read_json(path)
            if not Path(candidate["model"]).is_file():
                raise FileNotFoundError(candidate["model"])
            return args + ["--zombie-candidate", str(path), "--scene-model", config["scene"]]
        for key, option in (("detector", "--zombie-model"), ("state", "--zombie-state-model"),
                            ("scene", "--scene-model")):
            if path := config.get(key):
                if not Path(path).is_file():
                    raise FileNotFoundError(f"{name} 权重文件不存在：{path}")
                args.extend((option, path))
        args.extend(("--zombie-size", str(config.get("size", 640))))
    return args


def preferred_bundle():
    try:
        model_args("V17")
    except (OSError, ValueError):
        return "V16.2"
    return "V17"
