#!/usr/bin/env python3
"""从 ModelScope 下载 BGE-M3 与 BGE-Reranker-v2-m3 到本地目录。

国内网络访问 HuggingFace（含 hf-mirror 的 Xet CDN）可能很慢；ModelScope
是 BAAI 模型的主镜像之一，Docker 部署时用它预置模型，容器内直接加载本地路径。

用法（宿主机）：
    python scripts/download_models.py --target ./models
用法（容器内，避免 Git Bash 路径转换）：
    docker compose cp scripts/download_models.py api:/tmp/download_models.py
    docker compose exec api python /tmp/download_models.py --target models
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

API = "https://modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Root={root}"
RESOLVE = "https://modelscope.cn/models/{model}/resolve/master/{path}"
DEFAULT_MODELS = ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]
SKIP_DIRS = {"imgs", "onnx", "assets"}
SKIP_FILES = {"README.md", ".gitattributes", "long.jpg"}


def list_files(model: str, root: str = "") -> list[tuple[str, int]]:
    url = API.format(model=model, root=urllib.parse.quote(root))
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.load(resp)
    out: list[tuple[str, int]] = []
    for f in data.get("Data", {}).get("Files", []):
        path = f["Path"]
        if f.get("Type") == "tree":
            if path in SKIP_DIRS:
                continue
            out.extend(list_files(model, path))
        elif path not in SKIP_FILES:
            out.append((path, int(f.get("Size") or 0)))
    return out


def download_model(model: str, target: str) -> None:
    dest_root = os.path.join(target, model.split("/")[-1])
    os.makedirs(dest_root, exist_ok=True)
    files = list_files(model)
    total = sum(size for _, size in files)
    print(f"{model}: {len(files)} files, {total / 1e9:.2f} GB -> {dest_root}", flush=True)

    done = 0
    for path, size in files:
        dest = os.path.join(dest_root, path)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            done += size
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = RESOLVE.format(model=model, path=urllib.parse.quote(path))
        print(f"  downloading {path} ({size / 1e6:.1f} MB)", flush=True)
        t0 = time.time()
        part = dest + ".part"
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
        os.replace(part, dest)
        done += size
        print(f"    done in {time.time() - t0:.1f}s", flush=True)
    print(f"finished {model}: {done / 1e9:.2f} GB", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="从 ModelScope 下载 BGE 模型")
    parser.add_argument("--target", default="/app/models", help="模型根目录")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    for model in args.models:
        download_model(model, args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
