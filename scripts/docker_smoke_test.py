#!/usr/bin/env python3
"""Docker Compose 部署冒烟测试。

流程：健康检查 → 上传 Markdown → 轮询解析/索引 → 检索 → 问答 → 统计/指标。
首次上传/检索会触发 BGE 模型下载（通过 HF_ENDPOINT 镜像），因此超时设得较长。
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid

import httpx

# Windows 控制台默认 GBK，打印中文/符号会崩，强制 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Docker 部署冒烟测试")
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--timeout", type=int, default=900, help="等待解析/索引完成的秒数")
    args = parser.parse_args()

    # Connection: close 避免复用 uvicorn 5s keep-alive 刚好关闭的连接
    client = httpx.Client(base_url=args.base, timeout=600.0, headers={"Connection": "close"})

    print("1) 健康检查 ...")
    deadline = time.time() + 120
    health = None
    while time.time() < deadline:
        try:
            r = client.get("/api/v1/health")
            if r.status_code == 200:
                health = r.json()
                break
        except Exception as exc:
            health = str(exc)
        time.sleep(3)
    if not health:
        print("✗ API 未就绪")
        return 1
    print("✓ health:", health)

    print("2) 上传文档 ...")
    unique = uuid.uuid4().hex[:8]
    md = (
        f"# Docker 冒烟测试 {unique}\n\n"
        "## 退款政策\n\n退款时效为15天，适用于未使用订单。\n\n"
        "## 差旅报销\n\n住宿上限一线城市500元每晚，其他城市350元每晚。\n"
    )
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": (f"smoke_{unique}.md", md.encode("utf-8"), "text/markdown")},
        data={"version": "v1.0", "department": "测试部"},
    )
    print("  upload:", r.status_code, r.json())
    if r.status_code != 200:
        return 1
    doc_id = r.json()["id"]

    print("3) 等待解析与索引（首次会下载 BGE 模型）...")
    deadline = time.time() + args.timeout
    status = {}
    while time.time() < deadline:
        status = client.get(f"/api/v1/documents/{doc_id}/status").json()
        print(f"  status={status.get('parse_status')} chunks={status.get('chunk_count')}")
        if status.get("parse_status") in ("completed", "failed"):
            break
        time.sleep(2)
    if status.get("parse_status") != "completed":
        print("✗ 解析未完成:", status)
        return 1

    print("4) 检索 ...")
    t0 = time.time()
    r = client.post("/api/v1/search/search", json={"query": "退款时效是多久？", "enable_cache": False})
    print(f"  search: {r.status_code} ({round((time.time()-t0)*1000)}ms)")
    body = r.json()
    print("  intent=%s rounds=%s chunks=%s" % (body.get("intent"), body.get("retrieval_rounds"), len(body.get("chunks", []))))
    print("  trace steps:", [step.get("step") for step in body.get("trace", [])])
    if r.status_code != 200 or not body.get("chunks"):
        print("✗ 检索无结果")
        return 1

    print("5) 问答 ...")
    t0 = time.time()
    r = client.post("/api/v1/search/answer", json={"query": "退款时效是多久？"})
    print(f"  answer: {r.status_code} ({round((time.time()-t0)*1000)}ms)")
    body = r.json()
    print("  answer:", (body.get("answer") or "")[:160].replace("\n", " "))
    print("  citations:", len(body.get("citations", [])), "confidence:", body.get("confidence"))
    if r.status_code != 200:
        return 1

    print("6) 统计与指标 ...")
    print("  stats:", client.get("/api/v1/system/stats").json())
    metrics = client.get("/metrics").text
    print("  metrics contains rag_query_total:", "rag_query_total" in metrics)
    print("  metrics contains rag_index_sync_pending:", "rag_index_sync_pending" in metrics)

    print("✓ 冒烟测试通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
