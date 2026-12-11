"""Inspect media with FFprobe, with an explicit PyAV fallback."""
import argparse
import shutil
import subprocess
from pathlib import Path

from .reader import VideoReader, media_info


def ffprobe(input_path):
    local = sorted(Path("build/v16/tools").glob("**/ffprobe.exe"))
    executable = shutil.which("ffprobe") or (str(local[0].resolve()) if local else None)
    if executable:
        import json
        run = subprocess.run([executable, "-v", "error", "-select_streams", "v:0",
                              "-show_format", "-show_streams", "-of", "json", str(input_path)],
                             capture_output=True, text=True, encoding="utf-8", timeout=45)
        if run.returncode:
            raise RuntimeError(run.stderr.strip())
        return {"backend": "ffprobe", **json.loads(run.stdout)}
    with VideoReader(input_path) as reader:
        return {"backend": "pyav", **media_info(reader)}


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    args = p.parse_args()
    print(json.dumps(ffprobe(args.input), indent=2))


if __name__ == "__main__":
    main()
