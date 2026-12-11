"""Resource, environment, native pilot, and verified archive utilities."""
import argparse
import io
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
from time import time

from ..sources import atomic_json, digest


def resources(path):
    root = path.resolve(strict=True)
    pak = root/"main.pak"
    properties = root/"properties"
    if not pak.is_file() or not properties.is_dir():
        raise ValueError("Expected main.pak and properties/")
    return {"location": str(root), "main_pak_sha256": digest(pak),
            "properties": {entry.relative_to(root).as_posix(): digest(entry)
                           for entry in sorted(properties.rglob("*")) if entry.is_file()}}


def environment():
    import onnxruntime as ort
    import torch
    import torchvision

    smi = shutil.which("nvidia-smi")
    devices = subprocess.run([smi, "-L"], capture_output=True, text=True, errors="replace") if smi else None
    return {"system": platform.platform(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "torch_cuda": torch.version.cuda,
            "onnxruntime": ort.__version__, "onnx_providers": ort.get_available_providers(),
            "cuda_usable": torch.cuda.is_available(), "gpus": [torch.cuda.get_device_name(i)
                                                               for i in range(torch.cuda.device_count())],
            "nvidia_smi": devices.stdout.strip() if devices and devices.returncode == 0 else None,
            "tools": {name: shutil.which(name) for name in ("cmake", "ninja", "xvfb-run", "glxinfo")}}


def package(output, entries):
    root = Path.cwd().resolve(strict=True)
    found = {}
    for request in entries:
        resolved = request.resolve(strict=True)
        if not resolved.is_relative_to(root) or request.is_symlink() or request.is_junction():
            raise ValueError(f"Archive input outside the checkout or a link: {request}")
        if not request.is_file():
            raise ValueError(f"Pass explicit files to archive: {request}")
        relative = resolved.relative_to(root)
        if relative.parts[0] in (".git", ".codex", ".agents") or resolved.suffix.lower() in (".pak", ".exe"):
            raise ValueError(f"Archive only source and requested research artifacts: {request}")
        found[relative.as_posix()] = resolved
    manifest = {name: digest(path) for name, path in found.items()}
    sidecar = output.with_suffix(output.suffix + ".json")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    with tarfile.open(output, "x:gz", compresslevel=3) as archive:
        for name, path in sorted(found.items()):
            archive.add(path, arcname=name, recursive=False)
        info = tarfile.TarInfo("bundle-sha256.json")
        encoded = json.dumps(manifest, sort_keys=True).encode()
        info.size = len(encoded)
        archive.addfile(info, io.BytesIO(encoded))
    atomic_json(sidecar, {"sha256": digest(output), "files": manifest})


def verify(archive_path):
    import hashlib
    with tarfile.open(archive_path, "r:gz") as archive:
        manifest = json.load(archive.extractfile("bundle-sha256.json"))
        members = archive.getmembers()
        if len({m.name for m in members}) != len(members) or set(manifest) != {m.name for m in members} - {"bundle-sha256.json"}:
            raise ValueError("Archive member list mismatch")
        for name, expected in manifest.items():
            member = archive.getmember(name)
            if not member.isfile() or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unsafe archive member: {name}")
            with archive.extractfile(member) as content:
                if hashlib.file_digest(content, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archive member hash mismatch: {name}")
    sidecar = archive_path.with_suffix(archive_path.suffix + ".json")
    actual = digest(archive_path)
    if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf8"))["sha256"] != actual:
        raise ValueError("Outer archive hash mismatch")
    return {"archive_sha256": actual, "verified_files": len(manifest)}


def pilot(args):
    import tempfile
    import cv2

    from ..tools import v17_3_capture as source

    args.output.mkdir(parents=True, exist_ok=True)
    started = time()
    resource_id = resources(args.resources)
    manifest = {"engine": str(args.engine), "engine_sha256": digest(args.engine), "seed": args.seed,
                "resources": resource_id, "compiled_cache_sha256": digest(args.compiled_cache) if args.compiled_cache else None,
                "case": args.case, "capture": digest(Path(source.__file__))}
    status = args.output/"linux-pilot-status.json"
    if status.exists():
        previous = json.loads(status.read_text(encoding="utf8"))
        if not args.resume or previous["inputs"] != manifest:
            raise ValueError("Pilot run identity changed")
    atomic_json(status, {"state": "running", "started": started, "inputs": manifest})
    try:
        with tempfile.TemporaryDirectory(prefix="capture-config-", dir=args.output) as directory:
            config = Path(directory)/"resources.json"
            atomic_json(config, {"steam_game_dir": resource_id["location"]})
            source.DEFAULT_CONFIG, source.CACHE = config, args.compiled_cache
            cv2.setNumThreads(1)
            for i, (split, case) in enumerate((("train", "actions"), ("validation", "threats"),
                                              ("test", "negative"), ("train", "gear"))):
                if args.case and args.case != case:
                    continue
                path = args.output/split/case
                path.parent.mkdir(exist_ok=True, parents=True)
                source.record_shard(path, args.engine, split, case, args.seed+i, args.resume)
        atomic_json(status, {"state": "complete", "started": started, "finished": time(), "inputs": manifest,
                             "artifacts": {p.relative_to(args.output).as_posix(): digest(p)
                                           for p in args.output.glob("*/*/manifest.json")}})
    except BaseException as exc:
        atomic_json(status, {"state": "failed", "started": started, "finished": time(), "inputs": manifest, "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("environment").add_argument("--cpu", action="store_true")
    commands.add_parser("resources").add_argument("resources", type=Path)
    commands.add_parser("verify").add_argument("archive", type=Path)
    pack = commands.add_parser("package")
    pack.add_argument("archive", type=Path)
    pack.add_argument("files", nargs="+", type=Path)
    create = commands.add_parser("pilot")
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--resources", required=True, type=Path)
    create.add_argument("--engine", required=True, type=Path)
    create.add_argument("--compiled-cache", type=Path)
    create.add_argument("--seed", type=int, required=True)
    create.add_argument("--case", choices=("actions", "threats", "negative", "gear"))
    create.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "pilot":
        pilot(args)
    elif args.command == "package":
        package(args.archive, args.files)
    else:
        result = (environment() if args.command == "environment" else
                  resources(args.resources) if args.command == "resources" else verify(args.archive))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == "environment" and not args.cpu and not result["cuda_usable"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
