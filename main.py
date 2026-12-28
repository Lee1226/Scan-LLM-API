from __future__ import annotations

import asyncio
import base64
import mimetypes
import ipaddress
from contextlib import contextmanager
import json
import math
import socket
import sqlite3
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, File, Form, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from pydantic import BaseModel, Field

app = FastAPI(title="Scan LLM API", version="0.1.0", description="可视化网络端口与大模型 API 探测平台")

TASKS: dict[str, dict[str, Any]] = {}
TASK_RUNNERS: dict[str, asyncio.Task[None]] = {}
DB_PATH = Path(__file__).resolve().parent / "data" / "scan_llm_api.sqlite3"
DEFAULT_PATHS = ["/v1/models", "/models"]


MAX_SCAN_ADDRESSES = 65536
MAX_PORT_PROBES = 1000000


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    api_key: str | None = Field(default=None, max_length=4096)


class TTSSpeechRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    input: str = Field(min_length=1, max_length=10000)
    mode: Literal["preset", "design"] = "preset"
    voice: str | None = Field(default="vivian", min_length=1, max_length=128)
    language: str = Field(default="Auto", min_length=1, max_length=64)
    instructions: str | None = Field(default=None, max_length=2000)
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    api_key: str | None = Field(default=None, max_length=4096)


class TTSCloneRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    profile_id: int = Field(ge=1)
    input: str = Field(min_length=1, max_length=10000)
    language: str = Field(default="Auto", min_length=1, max_length=64)
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "wav"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    api_key: str | None = Field(default=None, max_length=4096)


class TTSStreamRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    input: str = Field(min_length=1, max_length=10000)
    voice: str = Field(default="vivian", min_length=1, max_length=128)
    language: str = Field(default="Auto", min_length=1, max_length=64)
    api_key: str | None = Field(default=None, max_length=4096)


TTS_PRESET_VOICES = {
    "aiden", "dylan", "eric", "ono_anna", "ryan",
    "serena", "sohee", "uncle_fu", "vivian",
}


class TTSVoiceFavoriteRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    voice: str = Field(min_length=1, max_length=128)
    name: str | None = Field(default=None, max_length=80)


class EmbeddingTestRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    texts: list[str] = Field(min_length=1, max_length=20)
    api_key: str | None = Field(default=None, max_length=4096)

class EmbeddingEvaluationRequest(BaseModel):
    asset_id: int = Field(ge=1)
    model: str = Field(min_length=1, max_length=512)
    mode: Literal["similarity", "retrieval", "performance"]
    texts: list[str] = Field(default_factory=list, max_length=50)
    query: str = Field(default="", max_length=8000)
    candidates: list[str] = Field(default_factory=list, max_length=49)
    relevant_indices: list[int] = Field(default_factory=list, max_length=49)
    top_k: int = Field(default=5, ge=1, le=20)
    repeats: int = Field(default=3, ge=1, le=5)
    api_key: str | None = Field(default=None, max_length=4096)


class ScanRequest(BaseModel):
    # 每项可为单 IP、CIDR、IPv4 通配符（如 172.27.13.xx）或起止范围。
    hosts: list[str] = Field(min_length=1, max_length=128)
    port_start: int = Field(default=8000, ge=1, le=65535)
    port_end: int = Field(default=9000, ge=1, le=65535)
    port_spec: str | None = Field(default=None, max_length=20000)
    timeout: float = Field(default=0.35, ge=0.1, le=3.0)
    concurrency: int = Field(default=200, ge=1, le=500)


def db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def database():
    conn = db_connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_database() -> None:
    with database() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                host TEXT NOT NULL,
                port INTEGER NOT NULL,
                base_url TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                status_code INTEGER,
                latency_ms REAL,
                models_json TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                UNIQUE(host, port, base_url, endpoint)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_model_assets_host_port ON model_assets(host, port)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tts_voice_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_id INTEGER NOT NULL,
                model TEXT NOT NULL,
                name TEXT NOT NULL,
                ref_text TEXT NOT NULL,
                audio_path TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tts_voice_profiles_asset ON tts_voice_profiles(asset_id)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tts_voice_favorites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asset_id INTEGER NOT NULL,
                model TEXT NOT NULL,
                voice TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(asset_id, model, voice)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tts_voice_favorites_asset ON tts_voice_favorites(asset_id, model)")


def asset_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"], "host": row["host"], "port": row["port"],
        "base_url": row["base_url"], "endpoint": row["endpoint"],
        "status_code": row["status_code"], "latency_ms": row["latency_ms"],
        "models": json.loads(row["models_json"]),
        "first_seen": row["first_seen"], "last_seen": row["last_seen"],
    }


def find_asset_by_host_port(host: str, port: int) -> dict[str, Any] | None:
    with database() as conn:
        row = conn.execute(
            "SELECT * FROM model_assets WHERE host=? AND port=? ORDER BY id LIMIT 1",
            (host, port),
        ).fetchone()
    return asset_from_row(row) if row else None


def save_model_asset(host: str, port: int, api: dict[str, Any]) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    with database() as conn:
        existing = conn.execute(
            "SELECT id FROM model_assets WHERE host=? AND port=?",
            (host, port),
        ).fetchone()
        if existing:
            return False
        conn.execute(
            """INSERT INTO model_assets
               (host, port, base_url, endpoint, status_code, latency_ms, models_json, first_seen, last_seen)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (host, port, api["base_url"], api["endpoint"], api.get("status_code"),
             api.get("latency_ms"), json.dumps(api.get("models", []), ensure_ascii=False), now, now),
        )
    return True


def get_model_asset(asset_id: int) -> dict[str, Any] | None:
    with database() as conn:
        row = conn.execute("SELECT * FROM model_assets WHERE id=?", (asset_id,)).fetchone()
    return asset_from_row(row) if row else None


def validate_ip(value: str) -> str:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(f"无效的 IP 地址：{value}") from exc
    if ip.version != 4:
        raise ValueError("当前网段扫描版本仅支持 IPv4 地址")
    if not (ip.is_private or ip.is_loopback or ip.is_link_local):
        raise ValueError(f"为避免误扫公网目标，仅允许内网、回环或链路本地 IP：{value}")
    return str(ip)


def expand_targets(values: list[str]) -> list[str]:
    targets: set[str] = set()
    for raw in values:
        token = raw.strip()
        if not token:
            continue
        # 支持 172.27.*.*、172.27.xx.xx 等 IPv4 通配符写法。
        if "*" in token or any(part.lower() in {"x", "xx"} for part in token.split(".")):
            parts = token.split(".")
            if len(parts) != 4:
                raise ValueError(f"IPv4 通配符格式应为四段，例如 172.27.13.xx：{token}")
            octets = []
            for part in parts:
                if part == "*" or part.lower() in {"x", "xx"}:
                    octets.append(range(256))
                else:
                    try:
                        number = int(part)
                    except ValueError as exc:
                        raise ValueError(f"无效的通配符 IP：{token}") from exc
                    if not 0 <= number <= 255:
                        raise ValueError(f"IP 地址段必须在 0～255 之间：{token}")
                    octets.append((number,))
            count = 1
            for octet in octets:
                count *= len(octet)
            if len(targets) + count > MAX_SCAN_ADDRESSES:
                raise ValueError(f"目标地址超过单次扫描上限 {MAX_SCAN_ADDRESSES} 个，请缩小网段，例如将 172.27.xx.xx 改为 172.27.13.xx")
            for a in octets[0]:
                for b in octets[1]:
                    for c in octets[2]:
                        for d in octets[3]:
                            targets.add(validate_ip(f"{a}.{b}.{c}.{d}"))
        elif "/" in token:
            try:
                network = ipaddress.ip_network(token, strict=False)
            except ValueError as exc:
                raise ValueError(f"无效的 CIDR 网段：{token}") from exc
            if network.version != 4:
                raise ValueError("目前网段扫描仅支持 IPv4")
            if network.num_addresses > MAX_SCAN_ADDRESSES:
                raise ValueError(f"网段地址数超过单次扫描上限 {MAX_SCAN_ADDRESSES}：{token}")
            for ip in network.hosts():
                targets.add(validate_ip(str(ip)))
        elif "-" in token:
            left, sep, right = token.partition("-")
            try:
                start_ip = ipaddress.IPv4Address(left.strip())
                end_ip = ipaddress.IPv4Address(right.strip())
            except ValueError as exc:
                raise ValueError(f"IP 范围格式错误，请使用 172.27.13.1-172.27.13.254：{token}") from exc
            if int(end_ip) < int(start_ip):
                raise ValueError(f"IP 范围结束地址不能小于起始地址：{token}")
            count = int(end_ip) - int(start_ip) + 1
            if len(targets) + count > MAX_SCAN_ADDRESSES:
                raise ValueError(f"目标地址超过单次扫描上限 {MAX_SCAN_ADDRESSES} 个")
            for number in range(int(start_ip), int(end_ip) + 1):
                targets.add(validate_ip(str(ipaddress.IPv4Address(number))))
        else:
            targets.add(validate_ip(token))
        if len(targets) > MAX_SCAN_ADDRESSES:
            raise ValueError(f"目标地址超过单次扫描上限 {MAX_SCAN_ADDRESSES} 个")
    if not targets:
        raise ValueError("请填写有效的目标 IP、IP 范围或网段")
    return sorted(targets, key=lambda item: tuple(int(x) for x in item.split(".")))


def expand_ports(spec: str | None, port_start: int, port_end: int) -> list[int]:
    """解析端口表达式，支持单端口、逗号分隔、多段范围和混合写法。"""
    if spec is None or not spec.strip():
        if port_start > port_end:
            raise ValueError("起始端口不能大于结束端口")
        return list(range(port_start, port_end + 1))

    ports: set[int] = set()
    tokens = [part.strip() for part in spec.replace("，", ",").replace(";", ",").replace("；", ",").split(",")]
    for token in tokens:
        if not token:
            continue
        if "-" in token:
            left, _, right = token.partition("-")
            try:
                start, end = int(left.strip()), int(right.strip())
            except ValueError as exc:
                raise ValueError(f"端口范围格式错误：{token}，例如 8000-8100") from exc
            if start > end:
                raise ValueError(f"端口范围起始值不能大于结束值：{token}")
            if not (1 <= start <= 65535 and 1 <= end <= 65535):
                raise ValueError(f"端口必须在 1～65535 之间：{token}")
            ports.update(range(start, end + 1))
        else:
            try:
                port = int(token)
            except ValueError as exc:
                raise ValueError(f"无效端口：{token}") from exc
            if not 1 <= port <= 65535:
                raise ValueError(f"端口必须在 1～65535 之间：{token}")
            ports.add(port)
        if len(ports) > 65535:
            raise ValueError("端口数量不能超过 65,535 个")
    if not ports:
        raise ValueError("请填写至少一个有效端口，例如 8888 或 8888,9200")
    return sorted(ports)


async def probe_port(host: str, port: int, timeout: float, sem: asyncio.Semaphore) -> dict[str, Any] | None:
    async with sem:
        started = time.perf_counter()
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return {
                "host": host, "port": port, "state": "open",
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "service": "HTTP API 待识别",
            }
        except (OSError, asyncio.TimeoutError):
            return None


async def inspect_models(client: httpx.AsyncClient, host: str, port: int) -> dict[str, Any]:
    candidates = [f"http://{host}:{port}", f"https://{host}:{port}"]
    errors = []
    for base in candidates:
        for path in DEFAULT_PATHS:
            url = base + path
            started = time.perf_counter()
            try:
                response = await client.get(url)
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = {}
                    data = payload.get("data", []) if isinstance(payload, dict) else []
                    models = [
                        {"id": item.get("id", str(item)) if isinstance(item, dict) else str(item),
                         "owned_by": item.get("owned_by", "") if isinstance(item, dict) else ""}
                        for item in data
                    ]
                    return {"detected": True, "base_url": base, "endpoint": path,
                            "status_code": response.status_code, "latency_ms": elapsed,
                            "models": models, "model_count": len(models), "error": ""}
                errors.append(f"{path}: HTTP {response.status_code}")
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{base}{path}: {str(exc)[:120]}")
    return {"detected": False, "base_url": "", "endpoint": "", "status_code": None,
            "latency_ms": None, "models": [], "model_count": 0, "error": "; ".join(errors[-4:])}


init_database()


async def run_scan(task_id: str, request: ScanRequest) -> None:
    task = TASKS[task_id]
    try:
        hosts = expand_targets(request.hosts)
        ports = expand_ports(request.port_spec, request.port_start, request.port_end)
        total = len(hosts) * len(ports)
        if total > MAX_PORT_PROBES:
            raise ValueError(f"本次计划探测 {total:,} 个 IP/端口组合，超过上限 {MAX_PORT_PROBES:,}。请缩小端口范围或目标网段。")
        task.update(status="running", total=total, target_count=len(hosts),
                    started_at=datetime.now(timezone.utc).isoformat())
        results = task["results"]
        with database() as conn:
            known_rows = conn.execute("SELECT * FROM model_assets").fetchall()
        known_assets = {(row["host"], row["port"]): asset_from_row(row) for row in known_rows}
        # 固定数量 worker，避免大网段扫描时一次性创建海量协程。
        jobs = iter((host, port) for host in hosts for port in ports)
        sem = asyncio.Semaphore(request.concurrency)
        progress_lock = asyncio.Lock()
        done = 0

        async def worker() -> None:
            nonlocal done
            while True:
                try:
                    host, port = next(jobs)
                except StopIteration:
                    return
                result = await probe_port(host, port, request.timeout, sem)
                async with progress_lock:
                    done += 1
                    task["progress"] = round(done / total * 100, 1)
                    if result:
                        results.append(result)
                        task["open_ports"] = len(results)

        await asyncio.gather(*(worker() for _ in range(min(request.concurrency, total))))
        task["results"] = sorted(results, key=lambda x: (x["host"], x["port"]))
        task["status"] = "identifying"
        skipped_existing = 0
        async with httpx.AsyncClient(timeout=2.5, follow_redirects=False, verify=False) as client:
            for item in task["results"]:
                existing = item.pop("existing_asset", None) or known_assets.get((item["host"], item["port"]))
                if existing:
                    item["api"] = {
                        "detected": True, "base_url": existing["base_url"],
                        "endpoint": existing["endpoint"], "status_code": existing["status_code"],
                        "latency_ms": existing["latency_ms"], "models": existing["models"],
                        "model_count": len(existing["models"]), "error": "",
                        "asset_id": existing["id"], "skipped_existing": True,
                    }
                    item["service"] = "已收录模型接口（跳过重复探测）"
                    skipped_existing += 1
                else:
                    item["api"] = await inspect_models(client, item["host"], item["port"])
                    item["service"] = "OpenAI Compatible API" if item["api"]["detected"] else "开放端口"
                    if item["api"]["detected"]:
                        if save_model_asset(item["host"], item["port"], item["api"]):
                            item["api"]["asset_saved"] = True
                        else:
                            item["api"]["skipped_existing"] = True
                            skipped_existing += 1
                task["detected_apis"] = sum(1 for x in task["results"] if x.get("api", {}).get("detected"))
                task["skipped_existing"] = skipped_existing
        task.update(status="completed", progress=100,
                    finished_at=datetime.now(timezone.utc).isoformat())
    except asyncio.CancelledError:
        task.update(status="stopped", finished_at=datetime.now(timezone.utc).isoformat())
        raise
    except Exception as exc:
        task.update(status="failed", error=str(exc), finished_at=datetime.now(timezone.utc).isoformat())


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


@app.get("/api/assets")
async def list_assets() -> list[dict[str, Any]]:
    with database() as conn:
        rows = conn.execute("SELECT * FROM model_assets ORDER BY last_seen DESC, id DESC").fetchall()
    return [asset_from_row(row) for row in rows]


@app.delete("/api/assets/{asset_id}")
async def delete_asset(asset_id: int) -> dict[str, Any]:
    with database() as conn:
        cursor = conn.execute("DELETE FROM model_assets WHERE id=?", (asset_id,))
        if cursor.rowcount == 0:
            raise HTTPException(404, "模型资产不存在")
    return {"id": asset_id, "deleted": True}


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """仅允许对持久化模型资产发起在线对话。"""
    asset = get_model_asset(request.asset_id)
    if not asset:
        raise HTTPException(404, "模型资产不存在或已被删除")

    available_models = {str(item.get("id", "")) for item in asset["models"] if item.get("id")}
    if request.model not in available_models:
        raise HTTPException(400, "所选模型不属于该资产记录的模型列表")

    base_url = str(asset.get("base_url", "")).rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(400, "扫描结果中的模型接口地址无效")
    chat_url = base_url + "/v1/chat/completions"
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if request.api_key and request.api_key.strip():
        headers["Authorization"] = "Bearer " + request.api_key.strip()

    async def generate():
        payload = {
            "model": request.model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": True,
        }
        try:
            timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, verify=False) as client:
                async with client.stream("POST", chat_url, headers=headers, json=payload) as response:
                    if response.status_code < 200 or response.status_code >= 300:
                        body = (await response.aread()).decode("utf-8", errors="replace")[:4000]
                        message = f"模型接口返回 HTTP {response.status_code}: {body or response.reason_phrase}"
                        yield "data: " + json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n\n"
                        return
                    content_type = response.headers.get("content-type", "").lower()
                    if "application/json" in content_type:
                        raw_body = await response.aread()
                        try:
                            result = json.loads(raw_body)
                            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                            if isinstance(content, str) and content:
                                yield "data: " + json.dumps({"type": "delta", "content": content}, ensure_ascii=False) + "\n\n"
                            yield "data: " + json.dumps({"type": "done"}) + "\n\n"
                        except (ValueError, IndexError, AttributeError, TypeError):
                            yield "data: " + json.dumps({"type": "error", "message": "模型返回了无法识别的 JSON 响应"}, ensure_ascii=False) + "\n\n"
                        return
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            yield "data: " + json.dumps({"type": "done"}) + "\n\n"
                            return
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices", []) if isinstance(chunk, dict) else []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {}) or {}
                        content = delta.get("content", "")
                        if isinstance(content, str) and content:
                            event = json.dumps({"type": "delta", "content": content}, ensure_ascii=False)
                            yield "data: " + event + "\n\n"
                    yield "data: " + json.dumps({"type": "done"}) + "\n\n"
        except httpx.TimeoutException:
            yield "data: " + json.dumps({"type": "error", "message": "模型响应超时，请检查服务状态或稍后重试"}, ensure_ascii=False) + "\n\n"
        except httpx.HTTPError as exc:
            yield "data: " + json.dumps({"type": "error", "message": f"连接模型接口失败：{str(exc)[:500]}"}, ensure_ascii=False) + "\n\n"
        except Exception as exc:
            yield "data: " + json.dumps({"type": "error", "message": f"处理模型响应时发生错误：{str(exc)[:500]}"}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/embedding/test")
async def embedding_test(request: EmbeddingTestRequest) -> dict[str, Any]:
    """调用 OpenAI-compatible Embeddings API，返回向量摘要及可选的两文本相似度。"""
    asset = get_model_asset(request.asset_id)
    if not asset:
        raise HTTPException(404, "模型资产不存在或已被删除")
    available_models = {str(item.get("id", "")) for item in asset["models"] if item.get("id")}
    if request.model not in available_models:
        raise HTTPException(400, "所选模型不属于该资产记录的模型列表")
    texts = [value.strip() for value in request.texts]
    if any(not value for value in texts):
        raise HTTPException(400, "测试文本不能为空")
    if sum(len(value) for value in texts) > 40000:
        raise HTTPException(400, "单次测试文本总长度不能超过 40,000 个字符")
    base_url = str(asset.get("base_url", "")).rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(400, "扫描结果中的模型接口地址无效")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if request.api_key and request.api_key.strip():
        headers["Authorization"] = "Bearer " + request.api_key.strip()
    started = time.perf_counter()
    try:
        timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, verify=False) as client:
            response = await client.post(base_url + "/v1/embeddings", headers=headers,
                                         json={"model": request.model, "input": texts})
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Embedding 接口响应超时") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"连接 Embedding 接口失败：{str(exc)[:500]}") from exc
    if response.status_code < 200 or response.status_code >= 300:
        detail = response.text[:3000] or response.reason_phrase
        raise HTTPException(response.status_code if response.status_code < 500 else 502,
                            f"Embedding 接口返回 HTTP {response.status_code}: {detail}")
    try:
        payload = response.json()
        data = payload.get("data", []) if isinstance(payload, dict) else []
        ordered = sorted(data, key=lambda item: item.get("index", 0) if isinstance(item, dict) else 0)
        vectors = [item.get("embedding") for item in ordered if isinstance(item, dict)]
        if len(vectors) != len(texts) or any(
            not isinstance(vector, list) or not vector or
            any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise ValueError("返回的 embedding 数量或向量格式不符合预期")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise ValueError("同一次请求返回的向量维度不一致")
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(502, f"无法解析 Embedding 接口响应：{str(exc)[:300]}") from exc
    similarity = None
    if len(vectors) >= 2:
        left, right = vectors[0], vectors[1]
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        similarity = round(dot / (norm_left * norm_right), 6) if norm_left and norm_right else None
    return {
        "model": request.model, "text_count": len(texts),
        "dimensions": next(iter(dimensions)), "latency_ms": elapsed_ms,
        "usage": payload.get("usage") if isinstance(payload, dict) else None,
        "similarity": similarity,
        "vectors": [{"index": index, "text": texts[index], "dimensions": len(vector),
                     "preview": [round(float(value), 6) for value in vector[:16]],
                     "preview_count": min(16, len(vector))}
                    for index, vector in enumerate(vectors)],
    }


@app.post("/api/embedding/evaluate")
async def embedding_evaluate(request: EmbeddingEvaluationRequest) -> dict[str, Any]:
    """执行语义相似度、Top-K 检索或批量性能评测。"""
    asset = get_model_asset(request.asset_id)
    if not asset:
        raise HTTPException(404, "模型资产不存在或已被删除")
    available_models = {str(item.get("id", "")) for item in asset["models"] if item.get("id")}
    if request.model not in available_models:
        raise HTTPException(400, "所选模型不属于该资产记录的模型列表")

    if request.mode == "similarity":
        texts = [value.strip() for value in request.texts]
        if len(texts) < 2:
            raise HTTPException(400, "语义相似度测试至少需要两段文本")
        if any(not value for value in texts):
            raise HTTPException(400, "测试文本不能为空")
        if sum(map(len, texts)) > 40000:
            raise HTTPException(400, "单次测试文本总长度不能超过 40,000 个字符")
        batches = [texts]
    elif request.mode == "retrieval":
        query = request.query.strip()
        candidates = [value.strip() for value in request.candidates]
        if not query or not candidates or any(not value for value in candidates):
            raise HTTPException(400, "请输入查询文本和至少一条候选文本")
        if len(candidates) > 49 or len(query) + sum(map(len, candidates)) > 40000:
            raise HTTPException(400, "候选文本最多 49 条，且总字符数不能超过 40,000")
        if not request.relevant_indices or any(i < 0 or i >= len(candidates) for i in request.relevant_indices):
            raise HTTPException(400, "请填写有效的相关候选序号（从 1 开始）")
        if len(set(request.relevant_indices)) != len(request.relevant_indices):
            raise HTTPException(400, "相关候选序号不能重复")
        texts = [query] + candidates
        batches = [texts]
    else:
        texts = [value.strip() for value in request.texts]
        if not texts or any(not value for value in texts):
            raise HTTPException(400, "性能测试至少需要一段非空文本")
        if len(texts) > 20 or sum(map(len, texts)) > 40000:
            raise HTTPException(400, "性能测试最多 20 段文本，且总字符数不能超过 40,000")
        batches = [texts] * request.repeats

    base_url = str(asset.get("base_url", "")).rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(400, "扫描结果中的模型接口地址无效")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if request.api_key and request.api_key.strip():
        headers["Authorization"] = "Bearer " + request.api_key.strip()

    durations: list[float] = []
    usage_total = 0
    usage_available = False
    first_vectors: list[list[float]] = []
    started_all = time.perf_counter()
    try:
        timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, verify=False) as client:
            for batch_index, batch in enumerate(batches):
                started = time.perf_counter()
                response = await client.post(
                    base_url + "/v1/embeddings", headers=headers,
                    json={"model": request.model, "input": batch},
                )
                durations.append((time.perf_counter() - started) * 1000)
                if response.status_code < 200 or response.status_code >= 300:
                    detail = response.text[:2000] or response.reason_phrase
                    raise HTTPException(
                        response.status_code if response.status_code < 500 else 502,
                        f"Embedding 接口返回 HTTP {response.status_code}: {detail}",
                    )
                try:
                    payload = response.json()
                    data = payload.get("data", []) if isinstance(payload, dict) else []
                    ordered = sorted(data, key=lambda item: item.get("index", 0) if isinstance(item, dict) else 0)
                    vectors = [item.get("embedding") for item in ordered if isinstance(item, dict)]
                    if len(vectors) != len(batch) or any(
                        not isinstance(vector, list) or not vector or
                        any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector)
                        for vector in vectors
                    ):
                        raise ValueError("返回的 embedding 数量或向量格式不符合预期")
                    dimensions = {len(vector) for vector in vectors}
                    if len(dimensions) != 1:
                        raise ValueError("同一次请求返回的向量维度不一致")
                    if batch_index == 0:
                        first_vectors = [[float(value) for value in vector] for vector in vectors]
                    usage = payload.get("usage") if isinstance(payload, dict) else None
                    if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), (int, float)):
                        usage_total += int(usage["total_tokens"])
                        usage_available = True
                except (ValueError, TypeError, AttributeError) as exc:
                    raise HTTPException(502, f"无法解析 Embedding 接口响应：{str(exc)[:300]}") from exc
    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Embedding 接口响应超时") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"连接 Embedding 接口失败：{str(exc)[:500]}") from exc

    elapsed_ms = (time.perf_counter() - started_all) * 1000
    dims = len(first_vectors[0])
    def cosine(left: list[float], right: list[float]) -> float | None:
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        return round(dot / (norm_left * norm_right), 6) if norm_left and norm_right else None

    if request.mode == "similarity":
        matrix = [[cosine(left, right) for right in first_vectors] for left in first_vectors]
        return {"mode": request.mode, "dimensions": dims, "latency_ms": round(durations[0], 2),
                "texts": texts, "similarity_matrix": matrix, "vectors_count": len(first_vectors),
                "usage_total_tokens": usage_total if usage_available else None}

    if request.mode == "retrieval":
        scored = [
            {"index": index + 1, "text": candidate,
             "score": cosine(first_vectors[0], first_vectors[index + 1])}
            for index, candidate in enumerate(request.candidates)
        ]
        ranked = sorted(scored, key=lambda item: item["score"] if item["score"] is not None else -2, reverse=True)
        relevant = {index + 1 for index in request.relevant_indices}
        top = ranked[:request.top_k]
        hit = any(item["index"] in relevant for item in top)
        reciprocal_rank = next((1 / rank for rank, item in enumerate(ranked, 1) if item["index"] in relevant), 0.0)
        precision = sum(item["index"] in relevant for item in top) / len(top) if top else 0.0
        recall = sum(item["index"] in relevant for item in top) / len(relevant)
        dcg = sum((1 / math.log2(rank + 1)) for rank, item in enumerate(ranked[:request.top_k], 1) if item["index"] in relevant)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), request.top_k) + 1))
        return {"mode": request.mode, "dimensions": dims, "latency_ms": round(durations[0], 2),
                "query": request.query, "top_k": request.top_k, "ranking": ranked,
                "metrics": {"hit_at_k": int(hit), "precision_at_k": round(precision, 4),
                            "recall_at_k": round(recall, 4), "mrr": round(reciprocal_rank, 4),
                            "ndcg_at_k": round(dcg / ideal, 4) if ideal else 0.0},
                "usage_total_tokens": usage_total if usage_available else None}

    total_texts = len(texts) * request.repeats
    return {"mode": request.mode, "dimensions": dims, "repeats": request.repeats,
            "texts_per_request": len(texts), "total_texts": total_texts,
            "total_elapsed_ms": round(elapsed_ms, 2), "avg_latency_ms": round(sum(durations) / len(durations), 2),
            "min_latency_ms": round(min(durations), 2), "max_latency_ms": round(max(durations), 2),
            "throughput_texts_per_second": round(total_texts / (elapsed_ms / 1000), 2) if elapsed_ms else 0,
            "usage_total_tokens": usage_total if usage_available else None}


@app.post("/api/tts/generate")
async def tts_generate(request: TTSSpeechRequest) -> Response:
    asset = get_model_asset(request.asset_id)
    if not asset:
        raise HTTPException(404, "模型资产不存在或已被删除")
    available_models = {str(item.get("id", "")) for item in asset["models"] if item.get("id")}
    if request.model not in available_models:
        raise HTTPException(400, "所选模型不属于该资产记录的模型列表")
    base_url = str(asset.get("base_url", "")).rstrip("/")
    headers = {"Accept": "audio/*, application/octet-stream", "Content-Type": "application/json"}
    if request.api_key and request.api_key.strip():
        headers["Authorization"] = "Bearer " + request.api_key.strip()
    voice = request.voice or "vivian"
    if voice not in TTS_PRESET_VOICES:
        raise HTTPException(400, "当前 CustomVoice 模型仅支持内置预设音色")
    payload = {"model": request.model, "input": request.input,
               "voice": voice, "response_format": request.response_format,
               "speed": request.speed}
    if request.language and request.language != "Auto":
        payload["language"] = request.language
    started = time.perf_counter()
    try:
        timeout = httpx.Timeout(connect=10.0, read=240.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, verify=False) as client:
            upstream = await client.post(base_url + "/v1/audio/speech", headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "TTS 接口响应超时") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"连接 TTS 接口失败：{str(exc)[:500]}") from exc
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    if upstream.status_code < 200 or upstream.status_code >= 300:
        detail = upstream.text[:2500] or upstream.reason_phrase
        hint = "；请确认服务是否支持 /v1/audio/speech" if upstream.status_code in (404, 405, 501) else ""
        raise HTTPException(upstream.status_code if upstream.status_code < 500 else 502,
                            f"TTS 接口返回 HTTP {upstream.status_code}: {detail}{hint}")
    content_type = upstream.headers.get("content-type", "application/octet-stream").split(";")[0]
    if not (content_type.startswith("audio/") or content_type == "application/octet-stream") or not upstream.content:
        raise HTTPException(502, "TTS 接口未返回有效音频数据")
    return Response(content=upstream.content, media_type=content_type,
                    headers={"X-TTS-Latency-Ms": str(elapsed), "X-TTS-Bytes": str(len(upstream.content))})


def _tts_asset_and_model(asset_id: int, model: str) -> tuple[dict[str, Any], str]:
    asset = get_model_asset(asset_id)
    if not asset:
        raise HTTPException(404, "模型资产不存在或已被删除")
    available_models = {str(item.get("id", "")) for item in asset["models"] if item.get("id")}
    if model not in available_models:
        raise HTTPException(400, "所选模型不属于该资产记录的模型列表")
    base_url = str(asset.get("base_url", "")).rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(400, "扫描结果中的 TTS 接口地址无效")
    return asset, base_url


def _tts_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "audio/*, application/octet-stream, text/event-stream", "Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = "Bearer " + api_key.strip()
    return headers


def _get_voice_profile(profile_id: int, asset_id: int, model: str | None = None) -> dict[str, Any]:
    with database() as conn:
        row = conn.execute("SELECT * FROM tts_voice_profiles WHERE id=? AND asset_id=?",
                           (profile_id, asset_id)).fetchone()
    if not row:
        raise HTTPException(404, "参考音色不存在或不属于当前模型资产")
    profile = dict(row)
    if model and profile["model"] != model:
        raise HTTPException(400, "该参考音色是为其他模型创建的，请重新上传参考音频")
    path = Path(profile["audio_path"])
    if not path.is_file():
        raise HTTPException(404, "参考音频文件不存在，请重新上传")
    return profile


@app.post("/api/tts/voices")
async def create_tts_voice_profile(
    asset_id: int = Form(...), model: str = Form(...), name: str = Form(...),
    ref_text: str = Form(...), audio: UploadFile = File(...)
) -> dict[str, Any]:
    _tts_asset_and_model(asset_id, model)
    if not name.strip() or not ref_text.strip():
        raise HTTPException(400, "请填写音色名称和参考音频对应的文本")
    content = await audio.read(15 * 1024 * 1024 + 1)
    if not content or len(content) > 15 * 1024 * 1024:
        raise HTTPException(400, "参考音频不能为空，且不能超过 15 MB")
    mime = audio.content_type or mimetypes.guess_type(audio.filename or "")[0] or "application/octet-stream"
    if not (mime.startswith("audio/") or mime in {"application/octet-stream"}):
        raise HTTPException(400, "请上传音频文件")
    ext = Path(audio.filename or "reference.wav").suffix.lower()
    if ext not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}:
        ext = mimetypes.guess_extension(mime) or ".audio"
    folder = DB_PATH.parent / "tts_voices"
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{ext}"
    path = folder / filename
    path.write_bytes(content)
    created = datetime.now(timezone.utc).isoformat()
    try:
        with database() as conn:
            cur = conn.execute(
                "INSERT INTO tts_voice_profiles(asset_id,model,name,ref_text,audio_path,mime_type,created_at) VALUES(?,?,?,?,?,?,?)",
                (asset_id, model, name.strip(), ref_text.strip(), str(path), mime, created))
            profile_id = cur.lastrowid
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {"id": profile_id, "asset_id": asset_id, "model": model, "name": name.strip(),
            "ref_text": ref_text.strip(), "created_at": created, "size_bytes": len(content)}


@app.get("/api/tts/voices")
async def list_tts_voice_profiles(asset_id: int, model: str | None = None) -> list[dict[str, Any]]:
    if model:
        _tts_asset_and_model(asset_id, model)
    elif not get_model_asset(asset_id):
        raise HTTPException(404, "模型资产不存在或已被删除")
    with database() as conn:
        if model:
            rows = conn.execute("SELECT id,asset_id,model,name,ref_text,mime_type,created_at FROM tts_voice_profiles WHERE asset_id=? AND model=? ORDER BY id DESC",
                                (asset_id, model)).fetchall()
        else:
            rows = conn.execute("SELECT id,asset_id,model,name,ref_text,mime_type,created_at FROM tts_voice_profiles WHERE asset_id=? ORDER BY id DESC",
                                (asset_id,)).fetchall()
    return [dict(row) for row in rows]


@app.delete("/api/tts/voices/{profile_id}")
async def delete_tts_voice_profile(profile_id: int) -> dict[str, str]:
    with database() as conn:
        row = conn.execute("SELECT audio_path FROM tts_voice_profiles WHERE id=?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(404, "参考音色不存在")
        conn.execute("DELETE FROM tts_voice_profiles WHERE id=?", (profile_id,))
    Path(row["audio_path"]).unlink(missing_ok=True)
    return {"status": "deleted"}


@app.get("/api/tts/favorites")
async def list_tts_voice_favorites(asset_id: int, model: str) -> list[dict[str, Any]]:
    _tts_asset_and_model(asset_id, model)
    with database() as conn:
        rows = conn.execute(
            "SELECT id,asset_id,model,voice,name,created_at FROM tts_voice_favorites WHERE asset_id=? AND model=? ORDER BY id DESC",
            (asset_id, model)
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/tts/favorites")
async def create_tts_voice_favorite(request: TTSVoiceFavoriteRequest) -> dict[str, Any]:
    _tts_asset_and_model(request.asset_id, request.model)
    if request.voice not in TTS_PRESET_VOICES:
        raise HTTPException(400, "不支持的 Qwen3-TTS 预设音色")
    name = (request.name or "").strip() or request.voice
    created = datetime.now(timezone.utc).isoformat()
    with database() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO tts_voice_favorites(asset_id,model,voice,name,created_at) VALUES(?,?,?,?,?)",
                (request.asset_id, request.model, request.voice, name, created)
            )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "该预设音色已经收藏")
        row = conn.execute(
            "SELECT id,asset_id,model,voice,name,created_at FROM tts_voice_favorites WHERE id=?",
            (cur.lastrowid,)
        ).fetchone()
    return dict(row)


@app.delete("/api/tts/favorites/{favorite_id}")
async def delete_tts_voice_favorite(favorite_id: int) -> dict[str, str]:
    with database() as conn:
        cur = conn.execute("DELETE FROM tts_voice_favorites WHERE id=?", (favorite_id,))
        if cur.rowcount == 0:
            raise HTTPException(404, "收藏音色不存在")
    return {"status": "deleted"}


@app.post("/api/tts/clone")
async def tts_clone(request: TTSCloneRequest) -> Response:
    asset, base_url = _tts_asset_and_model(request.asset_id, request.model)
    profile = _get_voice_profile(request.profile_id, request.asset_id, request.model)
    audio = Path(profile["audio_path"]).read_bytes()
    data_url = f"data:{profile['mime_type']};base64," + base64.b64encode(audio).decode("ascii")
    payload = {"model": request.model, "input": request.input, "voice": "default",
               "language": request.language, "response_format": request.response_format,
               "speed": request.speed,
               "references": [{"audio_path": data_url, "text": profile["ref_text"]}]}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=240, write=30, pool=10),
                                     follow_redirects=False, verify=False) as client:
            upstream = await client.post(base_url + "/v1/audio/speech",
                                         headers=_tts_headers(request.api_key), json=payload)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "声音克隆请求超时") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"连接声音克隆接口失败：{str(exc)[:500]}") from exc
    if not upstream.is_success:
        raise HTTPException(upstream.status_code if upstream.status_code < 500 else 502,
                            f"声音克隆接口返回 HTTP {upstream.status_code}: {upstream.text[:2500]}")
    content_type = upstream.headers.get("content-type", "application/octet-stream").split(";")[0]
    if not content_type.startswith("audio/") and content_type != "application/octet-stream":
        raise HTTPException(502, "声音克隆接口未返回音频数据")
    return Response(upstream.content, media_type=content_type,
                    headers={"X-TTS-Bytes": str(len(upstream.content))})


@app.post("/api/tts/stream")
async def tts_stream(request: TTSStreamRequest) -> StreamingResponse:
    asset, base_url = _tts_asset_and_model(request.asset_id, request.model)
    if request.voice not in TTS_PRESET_VOICES:
        raise HTTPException(400, "当前 CustomVoice 模型仅支持内置预设音色")
    payload: dict[str, Any] = {"model": request.model, "input": request.input,
                               "voice": request.voice, "stream_format": "sse",
                               "response_format": "pcm"}
    if request.language and request.language != "Auto":
        payload["language"] = request.language

    timeout = httpx.Timeout(connect=10, read=300, write=30, pool=10)
    client = httpx.AsyncClient(timeout=timeout, follow_redirects=False, verify=False)
    try:
        upstream_request = client.build_request("POST", base_url + "/v1/audio/speech",
                                                headers=_tts_headers(request.api_key), json=payload)
        upstream = await client.send(upstream_request, stream=True)
    except httpx.TimeoutException as exc:
        await client.aclose()
        raise HTTPException(504, "流式 TTS 请求超时") from exc
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(502, f"连接流式 TTS 接口失败：{str(exc)[:500]}") from exc
    if not upstream.is_success:
        detail = (await upstream.aread()).decode("utf-8", "replace")[:2500]
        status = upstream.status_code
        await upstream.aclose()
        await client.aclose()
        raise HTTPException(status if status < 500 else 502, f"上游 HTTP {status}: {detail}")
    if "text/event-stream" not in upstream.headers.get("content-type", ""):
        await upstream.aclose()
        await client.aclose()
        raise HTTPException(502, "上游未返回 SSE 流；请确认部署支持 stream_format=sse")

    async def events():
        try:
            async for chunk in upstream.aiter_bytes():
                if chunk:
                    yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    response_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    for header in ("X-Sample-Rate", "X-Channels", "X-Bit-Depth"):
        if upstream.headers.get(header):
            response_headers[header] = upstream.headers[header]
    return StreamingResponse(events(), media_type="text/event-stream", headers=response_headers)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "Scan LLM API"}


@app.post("/api/scan")
async def create_scan(request: ScanRequest) -> dict[str, str]:
    try:
        hosts = expand_targets(request.hosts)
        ports = expand_ports(request.port_spec, request.port_start, request.port_end)
        probe_count = len(hosts) * len(ports)
        if probe_count > MAX_PORT_PROBES:
            raise ValueError(f"本次计划探测 {probe_count:,} 个 IP/端口组合，超过上限 {MAX_PORT_PROBES:,}。请缩小端口范围或目标网段。")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    task_id = uuid.uuid4().hex[:12]
    TASKS[task_id] = {"id": task_id, "status": "queued", "progress": 0,
                      "total": 0, "open_ports": 0, "detected_apis": 0,
                      "results": [], "created_at": datetime.now(timezone.utc).isoformat()}
    TASK_RUNNERS[task_id] = asyncio.create_task(run_scan(task_id, request))
    return {"task_id": task_id}


@app.post("/api/tasks/{task_id}/stop")
async def stop_scan(task_id: str) -> dict[str, str]:
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(404, "扫描任务不存在")
    if task["status"] in {"completed", "failed", "stopped"}:
        return {"task_id": task_id, "status": task["status"], "message": "任务已结束，无需停止"}
    runner = TASK_RUNNERS.get(task_id)
    if runner and not runner.done():
        task["status"] = "stopping"
        runner.cancel()
        # 即使任务协程尚未开始执行、无法进入 CancelledError 处理分支，也确保最终状态落为 stopped。
        def finalize_stopped(_: asyncio.Task[None]) -> None:
            if task.get("status") == "stopping":
                task.update(status="stopped", finished_at=datetime.now(timezone.utc).isoformat())
        runner.add_done_callback(finalize_stopped)
        return {"task_id": task_id, "status": "stopping", "message": "已发送停止请求"}
    task.update(status="stopped", finished_at=datetime.now(timezone.utc).isoformat())
    return {"task_id": task_id, "status": "stopped", "message": "扫描已停止"}


@app.get("/api/tasks")
async def list_tasks() -> list[dict[str, Any]]:
    return [{k: v for k, v in task.items() if k != "results"}
            for task in sorted(TASKS.values(), key=lambda x: x["created_at"], reverse=True)]


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(404, "扫描任务不存在")
    return task


INDEX_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scan LLM API · 模型接口探测平台</title>
<style>
:root{--bg:#f4f7fb;--panel:#fff;--ink:#17243a;--muted:#7b8798;--line:#e7edf4;--blue:#2463eb;--green:#16a36a;--orange:#e99a26;--shadow:0 8px 28px #1b35500b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Inter,"Segoe UI","Microsoft YaHei",sans-serif}
.app{display:flex;min-height:100vh}.sidebar{width:236px;background:#fff;border-right:1px solid var(--line);padding:25px 16px;flex-shrink:0}
.brand{display:flex;align-items:center;gap:11px;padding:0 9px 30px;font-size:17px;font-weight:750}.logo{width:35px;height:35px;border-radius:10px;background:linear-gradient(145deg,#3479f6,#1749bc);display:grid;place-items:center;color:#fff;font-size:18px}
.nav-label{font-size:11px;color:#a1abba;padding:12px 12px 8px;letter-spacing:1px}.nav{padding:11px 13px;border-radius:8px;color:#68768a;margin:4px 0;cursor:pointer;display:flex;gap:12px;align-items:center}.nav.active{background:#edf3ff;color:#245fe0;font-weight:650}.nav:hover{background:#f3f6fa}
.main{min-width:0;flex:1}.top{height:70px;background:#fff;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 34px}.crumb{color:#8b96a6}.status{color:#159b65;background:#eaf8f1;border-radius:20px;padding:6px 11px;font-size:12px}
.content{padding:30px 34px;max-width:1500px;margin:auto}.heading{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:24px}.heading h1{font-size:24px;margin:0 0 5px}.sub{color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:22px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}.stat{padding:19px 21px}.stat .label{color:var(--muted);font-size:12px}.stat .value{font-size:27px;font-weight:720;margin-top:8px}.stat .hint{font-size:11px;color:#a0aaba;margin-top:2px}
.panel{padding:22px;margin-bottom:20px}.panel-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}.panel-title{font-weight:700;font-size:15px}.form-grid{display:grid;grid-template-columns:2fr 1fr 1fr 1fr;gap:13px;align-items:end}
label{display:block;color:#647287;font-size:12px;margin-bottom:7px}input{width:100%;border:1px solid #dce4ee;border-radius:7px;padding:10px 11px;outline:none;color:var(--ink);background:#fff}input:focus{border-color:#6d9af6;box-shadow:0 0 0 3px #2463eb14}
.btn{border:0;border-radius:7px;background:var(--blue);color:white;padding:10px 17px;font-weight:650;cursor:pointer}.btn:hover{background:#174fc9}.btn:disabled{opacity:.55;cursor:wait}.btn.secondary{background:#edf3ff;color:#245fe0}
.actions{display:flex;justify-content:flex-end;margin-top:16px}.progress-wrap{height:7px;background:#edf1f6;border-radius:8px;overflow:hidden;margin-top:10px}.progress{height:100%;background:#3478f6;width:0%;transition:width .25s}
.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}th{text-align:left;color:#8995a5;font-size:11px;font-weight:600;background:#fafbfd}td,th{padding:13px 12px;border-bottom:1px solid #edf1f5}td{font-size:12px}.pill{padding:4px 8px;border-radius:20px;font-size:11px;background:#edf2f8;color:#66758a}.pill.green{background:#e9f8f0;color:#13945e}.pill.blue{background:#edf3ff;color:#2863db}.empty{text-align:center;color:#9aa5b3;padding:38px}
.detail{background:#f8faff;border:1px solid #e6edf8;border-radius:8px;padding:12px;margin-top:8px;white-space:normal;min-width:250px}.model{display:inline-block;background:#eaf1ff;color:#285dca;padding:3px 8px;border-radius:5px;margin:3px;font-size:11px}
.chat-mask{display:none;position:fixed;inset:0;background:#17243a66;z-index:50;align-items:center;justify-content:center;padding:20px}.chat-dialog{width:min(820px,100%);height:min(760px,92vh);background:#fff;border-radius:14px;box-shadow:0 24px 80px #10213a40;display:flex;flex-direction:column;overflow:hidden}.chat-head{padding:17px 21px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between}.chat-head h2{font-size:17px;margin:0}.chat-meta{font-size:12px;color:var(--muted);margin-top:3px}.chat-close{border:0;background:#f1f4f8;border-radius:7px;padding:7px 11px;cursor:pointer}.chat-config{padding:13px 20px;border-bottom:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr;gap:12px}.chat-config label{margin-bottom:5px}.chat-config select,.chat-config input{width:100%;border:1px solid #dce4ee;border-radius:7px;padding:9px;background:#fff}.chat-messages{flex:1;overflow:auto;padding:20px;background:#f7f9fc;display:flex;flex-direction:column;gap:14px}.chat-msg{max-width:85%;padding:11px 14px;border-radius:11px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65}.chat-msg.user{align-self:flex-end;background:#e8f0ff;color:#1d4fb5}.chat-msg.assistant{align-self:flex-start;background:#fff;border:1px solid #e7edf4}.chat-msg.error{align-self:flex-start;background:#fff1f0;color:#b42318;border:1px solid #ffd7d2}.chat-compose{padding:14px 18px;border-top:1px solid var(--line);display:flex;gap:10px;align-items:flex-end}.chat-compose textarea{flex:1;resize:vertical;min-height:66px;max-height:160px;border:1px solid #dce4ee;border-radius:8px;padding:10px;font:inherit;outline:none}.chat-compose textarea:focus{border-color:#6d9af6}.chat-hint{font-size:11px;color:#98a3b2;padding:0 20px 10px}.test-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.test-grid textarea{width:100%;min-height:115px;resize:vertical;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit;color:var(--ink)}.test-config{display:grid;grid-template-columns:1fr 1fr 1fr;gap:13px}.test-config select,.test-config input{width:100%;border:1px solid #dce4ee;border-radius:7px;padding:10px;background:#fff}.metric-row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.metric{background:#f6f8fb;border:1px solid var(--line);border-radius:9px;padding:14px}.metric strong{display:block;font-size:22px;margin-top:5px}.vector-preview{font:12px/1.7 Consolas,monospace;overflow-wrap:anywhere;background:#f7f9fc;border:1px solid var(--line);border-radius:8px;padding:12px;max-height:150px;overflow:auto}.test-result{margin-top:16px}@media(max-width:650px){.chat-mask{padding:0}.chat-dialog{height:100vh;border-radius:0}.chat-config{grid-template-columns:1fr}.chat-msg{max-width:94%}}
@media(max-width:1000px){.sidebar{width:190px}.cards{grid-template-columns:repeat(2,1fr)}.form-grid{grid-template-columns:1fr 1fr}}@media(max-width:650px){.sidebar{display:none}.content{padding:20px 14px}.top{padding:0 16px}.cards{gap:9px}.stat{padding:14px}.form-grid{grid-template-columns:1fr}}
</style></head>
<body><div class="app">
<aside class="sidebar"><div class="brand"><div class="logo">⌕</div>Scan LLM API</div>
<div class="nav-label">工作台</div><div class="nav active" id="navDashboard" onclick="switchView('dashboard')">▦　总览仪表盘</div><div class="nav" onclick="switchView('dashboard')">◎　网络与端口扫描</div>
<div class="nav-label">数据管理</div><div class="nav" id="navAssets" onclick="switchView('assets')">▣　模型资产库</div><div class="nav" id="navEmbedding" onclick="switchView('embedding')">⌁　Embedding 测试</div><div class="nav" id="navTTS" onclick="switchView('tts')">♫　TTS 语音评测</div><div style="margin:35px 10px 0;color:#a0aaba;font-size:11px">FASTAPI · LOCAL WEB TOOL</div></aside>
<main class="main"><header class="top"><div class="crumb" id="pageCrumb">工作台　/　总览仪表盘</div><div class="status">● 服务运行中</div></header>
<div class="content" id="dashboardView"><div class="heading"><div><h1>模型接口探测总览</h1><div class="sub">扫描内网服务端口，自动发现并识别 OpenAI 兼容模型 API。</div></div></div>
<section class="cards">
<div class="card stat"><div class="label">扫描任务</div><div class="value" id="statTasks">0</div><div class="hint">累计创建任务</div></div>
<div class="card stat"><div class="label">发现开放端口</div><div class="value" id="statPorts">0</div><div class="hint">当前页面任务结果</div></div>
<div class="card stat"><div class="label">模型 API 服务</div><div class="value" id="statApis">0</div><div class="hint">成功响应模型列表接口</div></div>
<div class="card stat"><div class="label">发现模型</div><div class="value" id="statModels">0</div><div class="hint">从 /v1/models 获取</div></div></section>
<section class="panel"><div class="panel-head"><div class="panel-title">发起网络扫描</div><span class="pill blue">TCP PORT SCAN</span></div>
<div class="form-grid" style="grid-template-columns:2fr 2fr 1fr"><div><label>目标 IP / 网段（支持多个，逗号或换行分隔）</label><input id="hosts" placeholder="单 IP：172.27.13.54；网段：172.27.13.0/24；通配符：172.27.13.xx"></div>
<div><label>指定端口（支持单个、多个或范围）</label><input id="portSpec" value="8000-9000" placeholder="例如：8888,9200,8000-8100,11434"></div>
<div><label>并发数</label><input id="concurrency" type="number" value="200" min="1" max="500"></div></div>
<div class="sub" style="margin-top:10px;font-size:11px">支持单个 IP、CIDR、通配符和 IP 范围；端口支持单个（8888）、多个（8888,9200）、连续范围（8000-8100）及混合写法。单次最多 65,536 个地址、1,000,000 个 IP/端口组合。</div>
<div class="actions" style="gap:10px"><button class="btn secondary" id="stopBtn" onclick="stopScan()" style="display:none;background:#fff0f0;color:#c43d3d">停止扫描</button><button class="btn" id="startBtn" onclick="startScan()">开始扫描　→</button></div>
<div id="taskBox" style="display:none;margin-top:18px"><div style="display:flex;justify-content:space-between"><b id="taskStatus">正在扫描</b><span id="taskPercent">0%</span></div><div class="progress-wrap"><div class="progress" id="progress"></div></div><div class="sub" id="taskInfo" style="margin-top:8px;font-size:12px"></div></div></section>
<section class="panel"><div class="panel-head"><div class="panel-title">扫描结果</div><span class="pill" id="resultCount">0 条记录</span></div>
<div class="table-wrap"><table><thead><tr><th>目标地址</th><th>端口</th><th>服务识别</th><th>API 状态</th><th>模型数量</th><th>响应时间</th><th>操作</th></tr></thead><tbody id="results"><tr><td colspan="7" class="empty">尚无扫描结果，请先发起扫描</td></tr></tbody></table></div></section>
</div>
<div class="content" id="assetsView" style="display:none">
 <div class="heading"><div><h1>模型资产库</h1><div class="sub">集中管理扫描发现的模型接口，资产保存在本地 SQLite，服务重启后仍可使用。</div></div><button class="btn secondary" onclick="loadAssets()">刷新列表</button></div>
 <section class="cards">
  <div class="card stat"><div class="label">已收录接口</div><div class="value" id="assetCount">0</div><div class="hint">去重后的模型 API</div></div>
  <div class="card stat"><div class="label">模型总数</div><div class="value" id="assetModelCount">0</div><div class="hint">资产库模型 ID 数量</div></div>
 </section>
 <section class="panel"><div class="panel-head"><div class="panel-title">已发现的模型接口</div><span class="pill" id="assetListCount">0 条资产</span></div>
  <div class="table-wrap"><table><thead><tr><th>IP 地址</th><th>端口</th><th>接口地址</th><th>模型数量</th><th>首次发现</th><th>操作</th></tr></thead><tbody id="assetRows"><tr><td colspan="6" class="empty">暂无模型资产，扫描发现模型 API 后会自动收录。</td></tr></tbody></table></div>
 </section>
</div>
<div class="content" id="ttsView" style="display:none">
<div class="heading"><div><h1>TTS 语音评测</h1><div class="sub">文本转语音基础测试，支持试听、下载和耗时统计。</div></div></div>
<section class="panel"><div class="panel-title">模型配置</div><div class="test-config" style="margin-top:14px"><div><label>模型资产</label><select id="ttsAsset" onchange="refreshTTSModels()"></select></div><div><label>TTS 模型</label><select id="ttsModel"></select></div><div><label>API Key（可选）</label><input id="ttsApiKey" type="password"></div></div></section>
<section class="panel"><div class="panel-title">语音生成</div><div style="margin-top:14px"><label>待合成文本</label><textarea id="ttsInput" style="width:100%;min-height:140px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit">你好，欢迎使用 Qwen3-TTS 语音合成测试平台。</textarea></div>
<div class="test-config" style="margin-top:14px"><div><label>生成模式</label><select id="ttsMode" onchange="switchTTSMode()"><option value="preset">预设音色</option><option value="design">自定义音色设计</option></select></div><div id="ttsVoiceField"><label>预设音色</label><select id="ttsVoice"><option value="vivian" selected>vivian</option><option value="serena">serena</option><option value="aiden">aiden</option><option value="dylan">dylan</option><option value="eric">eric</option><option value="ono_anna">ono_anna</option><option value="ryan">ryan</option><option value="sohee">sohee</option><option value="uncle_fu">uncle_fu</option></select></div><div><label>语言</label><select id="ttsLanguage"><option value="Auto">自动识别</option><option value="Chinese">中文</option><option value="English">英语</option><option value="Japanese">日语</option><option value="Korean">韩语</option><option value="German">德语</option><option value="French">法语</option><option value="Spanish">西班牙语</option><option value="Italian">意大利语</option><option value="Portuguese">葡萄牙语</option><option value="Russian">俄语</option></select></div><div><label>音频格式</label><select id="ttsFormat"><option>mp3</option><option>wav</option><option>opus</option><option>aac</option><option>flac</option></select></div><div><label>语速</label><input id="ttsSpeed" type="number" min="0.25" max="4" step="0.05" value="1"></div></div>
<div id="ttsDesignField" style="display:none;margin-top:14px"><label>音色设计描述</label><textarea id="ttsInstructions" style="width:100%;min-height:100px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="例如：温暖、沉稳的成年男性声音，中低音，语速适中，吐字清晰，带有自然亲切的播音感。"></textarea><div class="sub" style="margin-top:6px;font-size:11px">用自然语言描述希望生成的声音特征。需要选择支持 VoiceDesign / instructions 的模型和服务端协议。</div></div>
<div class="sub" style="margin-top:9px;font-size:11px">预设音色通过 /v1/audio/speech 生成；自定义音色设计会额外发送 instructions 和 language 字段。若服务端不支持这些扩展参数，将返回对应错误，不会伪装成已支持。</div>
<div class="actions"><button class="btn" id="ttsRun" onclick="runTTS()">生成语音　→</button></div><div id="ttsError" class="sub" style="display:none;color:#b42318;margin-top:12px"></div></section>
<section class="panel"><div class="panel-title">参考音频与声音克隆</div><div class="sub" style="margin:8px 0 14px">仅适用于支持参考音频的 Base / Voice Cloning 服务。上传参考音频并填写其准确文本，保存后可重复调用。</div><div class="test-config"><div><label>音色名称</label><input id="ttsProfileName" placeholder="例如：我的播报音色"></div><div><label>参考音频</label><input id="ttsRefAudio" type="file" accept="audio/*"></div></div><div style="margin-top:12px"><label>参考音频对应文本</label><textarea id="ttsRefText" style="width:100%;min-height:80px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="准确填写参考音频中说出的内容"></textarea></div><div class="actions"><button class="btn secondary" onclick="saveTTSVoice()">保存参考音色</button><select id="ttsProfileSelect" style="min-width:220px" onchange="loadTTSProfileText()"><option value="">选择已保存的参考音色</option></select><button class="btn" onclick="runTTSClone()">使用参考音色生成</button></div><div id="ttsProfileList" class="sub" style="margin-top:10px"></div><div id="ttsCloneError" class="sub" style="display:none;color:#b42318;margin-top:10px"></div><audio id="ttsCloneAudio" controls style="display:none;width:100%;margin-top:14px"></audio></section>
<section class="panel"><div class="panel-title">流式语音生成</div><div class="sub" style="margin:8px 0 14px">通过 SSE 接收增量 PCM 音频块并实时播放。要求上游部署支持流式 TTS（例如 SGLang-Omni）。</div><div class="test-config"><div><label>流式模式</label><select id="ttsStreamMode"><option value="preset">预设音色</option><option value="design">自定义音色设计</option><option value="clone">参考音色克隆</option></select></div><div><label>流式音色</label><select id="ttsStreamVoice"><option>vivian</option><option>serena</option><option>uncle_fu</option><option>dylan</option><option>eric</option><option>ryan</option><option>aiden</option><option>ono_anna</option><option>sohee</option></select></div><div><label>采样语言</label><select id="ttsStreamLanguage"><option value="Auto">自动识别</option><option value="Chinese">中文</option><option value="English">英语</option><option value="Japanese">日语</option><option value="Korean">韩语</option></select></div></div><div style="margin-top:12px"><label>音色描述（仅设计模式）</label><input id="ttsStreamInstructions" placeholder="温暖自然的成年女性声音，语速适中"></div><div class="actions"><button class="btn" id="ttsStreamRun" onclick="runTTSStream()">开始流式生成</button><button class="btn secondary" id="ttsStreamStop" onclick="stopTTSStream()" disabled>停止播放</button></div><div id="ttsStreamStatus" class="sub" style="margin-top:10px">等待开始</div></section>
<section class="panel" id="ttsResult" style="display:none"><div class="panel-title">生成结果</div><div class="metric-row" id="ttsMetrics" style="margin-top:14px"></div><audio id="ttsAudio" controls style="width:100%;margin-top:18px"></audio><div class="actions"><a id="ttsDownload" class="btn secondary" style="text-decoration:none">下载音频</a></div></section>
</div>
<div class="content" id="embeddingView" style="display:none">
 <div class="heading"><div><h1>Embedding 模型评测</h1><div class="sub">覆盖语义相似度、Top-K 语义检索和批量性能测试，不再局限于两段文本比较。</div></div><button class="btn secondary" onclick="switchView('assets')">返回模型资产库</button></div>
 <section class="panel"><div class="panel-head"><div class="panel-title">模型配置</div><span class="pill blue">MODEL</span></div>
  <div class="test-config"><div><label>模型资产</label><select id="embeddingAsset" onchange="refreshEmbeddingModels()"></select></div><div><label>Embedding 模型</label><select id="embeddingModel"></select></div><div><label>API Key（可选）</label><input id="embeddingApiKey" type="password" autocomplete="off" placeholder="无需鉴权可留空"></div></div>
 </section>
 <section class="panel" id="quickSimilarityPanel"><div class="panel-head"><div class="panel-title">快速相似度比较</div><span class="pill">QUICK COMPARE</span></div>
  <div class="sub" style="margin-bottom:14px">输入两段文本，快速查看语义接近程度。该功能保留原有的双文本比较方式，与下方综合评测相互独立。</div>
  <div class="test-config"><div><label>文本 A</label><textarea id="quickSimilarityTextA" style="width:100%;min-height:110px;resize:vertical;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="输入第一段文本">人工智能正在改变人们的生活方式。</textarea></div><div><label>文本 B</label><textarea id="quickSimilarityTextB" style="width:100%;min-height:110px;resize:vertical;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="输入第二段文本">AI 正在影响我们的日常生活。</textarea></div></div>
  <div class="actions"><button class="btn" id="quickSimilarityRun" onclick="runQuickSimilarity()">比较相似度　→</button></div>
  <div id="quickSimilarityError" class="sub" style="display:none;color:#b42318;margin-top:12px"></div>
  <div id="quickSimilarityResult" style="display:none;margin-top:16px"><div class="metric-row" id="quickSimilarityMetrics"></div><div class="sub" id="quickSimilarityUsage" style="margin-top:8px"></div><div class="test-result" id="quickSimilarityVectors"></div></div>
 </section>
 <section class="panel"><div class="panel-head"><div class="panel-title">综合评测工作台</div><span class="pill blue">EMBEDDING BENCHMARK</span></div>
  <div style="margin-top:18px"><label>评测类型</label><select id="embeddingMode" onchange="switchEmbeddingMode()" style="width:100%;max-width:360px;border:1px solid #dce4ee;border-radius:7px;padding:10px;background:#fff"><option value="similarity">语义相似度 · 多文本矩阵</option><option value="retrieval">语义检索 · Top-K 排序</option><option value="performance">批量性能 · 吞吐与延迟</option></select></div>
  <div id="embeddingSimilarityPanel" style="margin-top:16px"><label>测试文本（每行一条，至少 2 条，最多 20 条）</label><textarea id="embeddingSimilarityTexts" style="width:100%;min-height:145px;resize:vertical;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit">人工智能正在改变人们的生活方式。
AI 正在影响我们的日常生活。
今天天气晴朗，适合外出散步。
我想购买一部拍照效果好的手机。</textarea><div class="sub" style="margin-top:6px;font-size:11px">生成所有文本的向量，并计算两两余弦相似度矩阵，可观察语义接近与语义区分能力。</div></div>
  <div id="embeddingRetrievalPanel" style="display:none;margin-top:16px"><div><label>查询文本</label><textarea id="embeddingQuery" style="width:100%;min-height:75px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="例如：如何提升手机拍摄夜景的清晰度？"></textarea></div><div style="margin-top:12px"><label>候选文本（每行一条，最多 49 条）</label><textarea id="embeddingCandidates" style="width:100%;min-height:150px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="输入候选文档或答案，每行一条"></textarea></div><div class="test-config" style="margin-top:12px"><div><label>相关候选序号（从 1 开始，逗号分隔）</label><input id="embeddingRelevant" value="1" placeholder="例如：1,3"></div><div><label>Top-K</label><select id="embeddingTopK"><option>1</option><option>3</option><option selected>5</option><option>10</option><option>20</option></select></div><div class="sub" style="align-self:end;font-size:11px">相关序号作为标准答案，用于计算检索指标。</div></div></div>
  <div id="embeddingPerformancePanel" style="display:none;margin-top:16px"><label>性能测试文本（每行一条，最多 20 条）</label><textarea id="embeddingPerformanceTexts" style="width:100%;min-height:120px;border:1px solid #dce4ee;border-radius:8px;padding:11px;font:inherit" placeholder="每行一条待向量化文本"></textarea><div style="margin-top:12px;max-width:260px"><label>重复请求次数（1～5）</label><select id="embeddingRepeats"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>5</option></select></div><div class="sub" style="margin-top:7px;font-size:11px">按批次重复请求，统计平均/最快/最慢延迟和文本处理吞吐量；结果受网络、服务负载和并发影响。</div></div>
  <div class="actions"><button class="btn" id="embeddingRun" onclick="runEmbeddingEvaluation()">开始评测　→</button></div><div id="embeddingError" class="sub" style="display:none;color:#b42318;margin-top:12px"></div>
 </section>
 <section class="panel" id="embeddingResult" style="display:none"><div class="panel-head"><div class="panel-title">评测结果</div><span class="pill green">请求成功</span></div><div id="embeddingMetrics" class="metric-row"></div><div id="embeddingDetails" class="test-result"></div></section>
</div>
</main></div>
<div class="chat-mask" id="chatMask" onclick="if(event.target===this)closeChat()"><section class="chat-dialog" role="dialog" aria-modal="true" aria-label="模型在线对话"><header class="chat-head"><div><h2>模型在线对话</h2><div class="chat-meta" id="chatMeta">选择模型并开始提问</div></div><button class="chat-close" onclick="closeChat()">关闭</button></header><div class="chat-config"><div><label>模型</label><select id="chatModel"></select></div><div><label>API Key（可选，仅本次会话使用）</label><input id="chatApiKey" type="password" autocomplete="off" placeholder="无需鉴权可留空"></div></div><div class="chat-messages" id="chatMessages"><div class="sub" style="text-align:center;margin:auto">向模型发送第一条消息，开始对话。</div></div><div class="chat-hint">支持多轮上下文 · 流式输出 · Ctrl + Enter 发送</div><footer class="chat-compose"><textarea id="chatInput" placeholder="输入消息……"></textarea><button class="btn" id="chatSend" onclick="sendChat()">发送</button></footer></section></div>
<script>
let activeTask=null,pollTimer=null;
const $=id=>document.getElementById(id);
async function startScan(){
 const hosts=$('hosts').value.split(/[，,\n\r]+/).map(x=>x.trim()).filter(Boolean);
 if(!hosts.length){alert('请填写至少一个目标 IP 地址');return}
 const portSpec=$('portSpec').value.trim();
 if(!portSpec){alert('请填写至少一个端口或端口范围');return}
 $('startBtn').disabled=true;
 try{
  const res=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({hosts,port_spec:portSpec,concurrency:Number($('concurrency').value)})});
  const data=await res.json();if(!res.ok)throw new Error(data.detail||'创建任务失败');
  activeTask=data.task_id;$('taskBox').style.display='block';$('taskStatus').textContent='任务已创建';$('taskInfo').textContent='任务 ID：'+activeTask;
  $('stopBtn').style.display='inline-block';$('startBtn').disabled=true;
  poll();
 }catch(e){alert(e.message);$('startBtn').disabled=false}
}
async function stopScan(){
 if(!activeTask)return;
 $('stopBtn').disabled=true;$('taskStatus').textContent='正在停止…';
 try{
  const r=await fetch('/api/tasks/'+activeTask+'/stop',{method:'POST'}),data=await r.json();
  if(!r.ok)throw new Error(data.detail||'停止请求失败');
 }catch(e){alert(e.message);$('stopBtn').disabled=false}
}
async function poll(){
 if(!activeTask)return;
 try{
  const r=await fetch('/api/tasks/'+activeTask),t=await r.json();
  $('progress').style.width=t.progress+'%';$('taskPercent').textContent=t.progress+'%';
  $('taskStatus').textContent=({queued:'等待执行',running:'正在扫描端口',identifying:'正在识别模型接口',stopping:'正在停止扫描',stopped:'已停止扫描',completed:'扫描完成',failed:'扫描失败'})[t.status]||t.status;
  $('taskInfo').textContent='目标 '+(t.target_count||'—')+' 个 IP · 已发现 '+t.open_ports+' 个开放端口 · '+t.detected_apis+' 个模型 API'+(t.error?' · '+t.error:'');
  if(t.results)renderResults(t.results);
  $('taskInfo').textContent+=' · 已跳过重复资产 '+(t.skipped_existing||0)+' 个';
  if(['completed','failed','stopped'].includes(t.status)){$('startBtn').disabled=false;$('stopBtn').style.display='none';$('stopBtn').disabled=false;activeTask=null;return}
 }catch(e){console.error(e)}
 pollTimer=setTimeout(poll,700);
}
function renderResults(rows){
 rows.forEach(x=>x._task_id=activeTask);
 $('resultCount').textContent=rows.length+' 条记录';
 $('statPorts').textContent=rows.length;
 $('statApis').textContent=rows.filter(x=>x.api&&x.api.detected).length;
 $('statModels').textContent=rows.reduce((n,x)=>n+(x.api?.model_count||0),0);
 if(!rows.length){$('results').innerHTML='<tr><td colspan="7" class="empty">扫描完成，未发现开放端口</td></tr>';return}
 $('results').innerHTML=rows.map((x,i)=>{const a=x.api||{},ok=a.detected;
 const models=(a.models||[]).map(m=>'<span class="model">'+esc(m.id)+'</span>').join('')||'—';
 return '<tr><td><b>'+esc(x.host)+'</b></td><td>'+x.port+'</td><td>'+esc(x.service)+'</td><td><span class="pill '+(ok?'green':'')+'">'+(ok?'已识别':'未识别')+'</span></td><td>'+(a.model_count||0)+'</td><td>'+(a.latency_ms??'—')+(a.latency_ms?' ms':'')+'</td><td><button class="btn secondary" onclick="toggleDetail('+i+')">详情</button> '+(a.skipped_existing?'<span class="pill">已跳过重复</span>':'')+'<div id="detail'+i+'" style="display:none"><div class="detail"><b>接口地址：</b>'+esc(a.base_url||'—')+'<br><b>接口路径：</b>'+esc(a.endpoint||'—')+'<br><b>模型：</b>'+models+'<br><b>说明：</b>'+esc(a.error||'接口响应正常')+'</div></div></td></tr>'}).join('');
 window.currentRows=rows;
}
function toggleDetail(i){const el=$('detail'+i);el.style.display=el.style.display==='none'?'block':'none'}
let chatTarget=null,chatMessages=[];
function isEmbeddingModel(model){return /embedding|embed(?:ding)?(?:[-_.]|$)|(^|[/_-])bge([/_-]|$)|(^|[/_-])gte([/_-]|$)|(^|[/_-])e5([/_-]|$)|jina[-_/].*embed|nomic[-_/].*embed|voyage.*embed/i.test(String(model||''))}
function isRerankerModel(model){return /rerank|re-rank/i.test(String(model||''))}
function openEmbeddingTest(assetId){const asset=(window.modelAssets||[]).find(x=>x.id===assetId);if(!asset)return;switchView('embedding');$('embeddingAsset').value=String(assetId);refreshEmbeddingModels();$('embeddingApiKey').value='';$('embeddingResult').style.display='none';$('embeddingError').style.display='none'}
function refreshEmbeddingModels(){const asset=(window.modelAssets||[]).find(x=>String(x.id)===$('embeddingAsset').value);const models=(asset?.models||[]).filter(m=>isEmbeddingModel(m.id));$('embeddingModel').innerHTML=models.map(m=>'<option value="'+esc(m.id)+'">'+esc(m.id)+'</option>').join('')}
async function runQuickSimilarity(){
 const assetId=Number($('embeddingAsset').value),model=$('embeddingModel').value;
 const textA=$('quickSimilarityTextA').value.trim(),textB=$('quickSimilarityTextB').value.trim();
 if(!assetId||!model){alert('请选择模型资产和 Embedding 模型');return}
 if(!textA||!textB){alert('请分别填写文本 A 和文本 B');return}
 const button=$('quickSimilarityRun');button.disabled=true;button.textContent='正在比较…';
 $('quickSimilarityError').style.display='none';$('quickSimilarityResult').style.display='none';
 try{
  const response=await fetch('/api/embedding/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id:assetId,model,texts:[textA,textB],api_key:$('embeddingApiKey').value||null})});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||'相似度比较失败');
  const score=data.similarity;
  const scoreText=score===null?'无法计算':Number(score).toFixed(6);
  $('quickSimilarityMetrics').innerHTML=[
   ['余弦相似度',scoreText],
   ['向量维度',data.dimensions],
   ['接口耗时',data.latency_ms+' ms']
  ].map(x=>'<div class="metric"><span class="sub">'+esc(x[0])+'</span><strong>'+esc(x[1])+'</strong></div>').join('');
  const usage=data.usage;
  $('quickSimilarityUsage').textContent=usage?'Token 用量：'+(usage.total_tokens??'接口未提供'):'接口未返回 Token 用量';
  $('quickSimilarityVectors').innerHTML='<div class="panel-title" style="margin:14px 0 8px">向量预览（前 16 维）</div><div class="sub">文本 A：'+esc((data.vectors?.[0]?.preview||[]).join(', '))+'</div><div class="sub" style="margin-top:6px">文本 B：'+esc((data.vectors?.[1]?.preview||[]).join(', '))+'</div>';
  $('quickSimilarityResult').style.display='block';
 }catch(e){$('quickSimilarityError').textContent=e.message;$('quickSimilarityError').style.display='block'}
 finally{button.disabled=false;button.textContent='比较相似度　→'}
}
function isTTSModel(m){return /qwen.*tts|(^|[/_-])tts([/_-]|$)/i.test(String(m||''))}
function refreshTTSModels(){const a=(window.modelAssets||[]).find(x=>String(x.id)===$('ttsAsset').value);$('ttsModel').innerHTML=(a?.models||[]).filter(m=>isTTSModel(m.id)).map(m=>'<option>'+esc(m.id)+'</option>').join('');refreshTTSProfiles()}
function openTTSTest(id){switchView('tts');$('ttsAsset').value=String(id);refreshTTSModels();$('ttsResult').style.display='none'}
function switchTTSMode(){const design=$('ttsMode').value==='design';$('ttsVoiceField').style.display=design?'none':'block';$('ttsDesignField').style.display=design?'block':'none'}
async function runTTS(){const asset_id=Number($('ttsAsset').value),model=$('ttsModel').value,input=$('ttsInput').value.trim(),speed=Number($('ttsSpeed').value),mode=$('ttsMode').value,instructions=$('ttsInstructions').value.trim();if(!asset_id||!model||!input){alert('请选择 TTS 模型并填写文本');return}if(mode==='design'&&!instructions){alert('请填写音色设计描述');return}if(speed<0.25||speed>4){alert('语速范围为 0.25～4');return}const b=$('ttsRun');b.disabled=true;b.textContent='正在生成…';$('ttsError').style.display='none';$('ttsResult').style.display='none';try{const r=await fetch('/api/tts/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id,model,input,mode,voice:$('ttsVoice').value||'vivian',language:$('ttsLanguage').value,instructions:mode==='design'?instructions:null,response_format:$('ttsFormat').value,speed,api_key:$('ttsApiKey').value||null})});if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw Error(d.detail||'TTS 请求失败：HTTP '+r.status)}const blob=await r.blob(),url=URL.createObjectURL(blob);$('ttsAudio').src=url;$('ttsDownload').href=url;$('ttsDownload').download='tts-output.'+$('ttsFormat').value;const latency=r.headers.get('X-TTS-Latency-Ms')||'—';$('ttsMetrics').innerHTML=[['接口耗时',latency+' ms'],['音频大小',(blob.size/1024).toFixed(1)+' KB'],['格式',blob.type||$('ttsFormat').value]].map(x=>'<div class="metric"><span class="sub">'+esc(x[0])+'</span><strong>'+esc(x[1])+'</strong></div>').join('');$('ttsResult').style.display='block'}catch(e){$('ttsError').textContent=e.message;$('ttsError').style.display='block'}finally{b.disabled=false;b.textContent='生成语音　→'}}
let ttsAudioContext=null,ttsNextPlayTime=0,ttsStreamAbort=null,ttsActiveSources=[];
async function refreshTTSProfiles(){const asset_id=Number($('ttsAsset').value),model=$('ttsModel').value;if(!asset_id||!model)return;try{const r=await fetch('/api/tts/voices?asset_id='+asset_id+'&model='+encodeURIComponent(model));if(!r.ok)throw Error((await r.json()).detail||'加载参考音色失败');const rows=await r.json();$('ttsProfileSelect').innerHTML='<option value="">选择已保存的参考音色</option>'+rows.map(x=>'<option value="'+x.id+'">'+esc(x.name)+'</option>').join('');$('ttsProfileList').innerHTML=rows.length?rows.map(x=>'<div style="display:flex;justify-content:space-between;gap:12px;padding:7px 0;border-bottom:1px solid #edf0f4"><span>'+esc(x.name)+' <span class="sub">('+esc(x.model)+')</span></span><button class="btn secondary" style="padding:4px 9px" onclick="deleteTTSVoice('+x.id+')">删除</button></div>').join(''):'暂无已保存的参考音色'}catch(e){$('ttsProfileList').textContent=e.message}}
async function saveTTSVoice(){const asset_id=Number($('ttsAsset').value),model=$('ttsModel').value,file=$('ttsRefAudio').files[0],name=$('ttsProfileName').value.trim(),ref_text=$('ttsRefText').value.trim();$('ttsCloneError').style.display='none';if(!asset_id||!model||!file||!name||!ref_text){$('ttsCloneError').textContent='请填写音色名称、参考音频和参考文本';$('ttsCloneError').style.display='block';return}if(file.size>15*1024*1024){$('ttsCloneError').textContent='参考音频不能超过 15 MB';$('ttsCloneError').style.display='block';return}const fd=new FormData();fd.append('asset_id',asset_id);fd.append('model',model);fd.append('name',name);fd.append('ref_text',ref_text);fd.append('audio',file);try{const r=await fetch('/api/tts/voices',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw Error(d.detail||'保存参考音色失败');await refreshTTSProfiles();$('ttsProfileSelect').value=String(d.id);$('ttsCloneError').textContent='参考音色已保存';$('ttsCloneError').style.display='block'}catch(e){$('ttsCloneError').textContent=e.message;$('ttsCloneError').style.display='block'}}
async function deleteTTSVoice(id){if(!confirm('确定删除该参考音色及其上传音频吗？'))return;const r=await fetch('/api/tts/voices/'+id,{method:'DELETE'});const d=await r.json();if(!r.ok){alert(d.detail||'删除失败');return}await refreshTTSProfiles()}
function loadTTSProfileText(){const opt=$('ttsProfileSelect').selectedOptions[0];if(opt&&opt.value)$('ttsStreamMode').value='clone'}
async function runTTSClone(){const asset_id=Number($('ttsAsset').value),model=$('ttsModel').value,profile_id=Number($('ttsProfileSelect').value),input=$('ttsInput').value.trim();if(!profile_id){alert('请先上传并保存参考音色');return}if(!input){alert('请填写待合成文本');return}const b=$('ttsCloneError');b.style.display='none';try{const r=await fetch('/api/tts/clone',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({asset_id,model,profile_id,input,language:$('ttsLanguage').value,response_format:'wav',speed:Number($('ttsSpeed').value),api_key:$('ttsApiKey').value||null})});if(!r.ok){let d={};try{d=await r.json()}catch(e){}throw Error(d.detail||'声音克隆失败 HTTP '+r.status)}const blob=await r.blob();$('ttsCloneAudio').src=URL.createObjectURL(blob);$('ttsCloneAudio').style.display='block';b.textContent='克隆语音生成成功（'+(blob.size/1024).toFixed(1)+' KB）';b.style.display='block'}catch(e){b.textContent=e.message;b.style.display='block'}}
function stopTTSStream(){if(ttsStreamAbort)ttsStreamAbort.abort();ttsActiveSources.forEach(x=>{try{x.stop()}catch(e){}});ttsActiveSources=[];$('ttsStreamStatus').textContent='已停止';$('ttsStreamStop').disabled=true;$('ttsStreamRun').disabled=false}
function queueTTSPCM(base64Audio,sampleRate,channels){const raw=atob(base64Audio),frames=Math.floor(raw.length/2/channels);if(!frames)return;const buffer=ttsAudioContext.createBuffer(channels,frames,sampleRate);for(let c=0;c<channels;c++){const channel=buffer.getChannelData(c);for(let i=0;i<frames;i++){const offset=(i*channels+c)*2;let value=raw.charCodeAt(offset)|(raw.charCodeAt(offset+1)<<8);if(value>=32768)value-=65536;channel[i]=value/32768}}const source=ttsAudioContext.createBufferSource();source.buffer=buffer;source.connect(ttsAudioContext.destination);const start=Math.max(ttsNextPlayTime,ttsAudioContext.currentTime+0.03);source.start(start);ttsNextPlayTime=start+buffer.duration;ttsActiveSources.push(source);source.onended=()=>{ttsActiveSources=ttsActiveSources.filter(x=>x!==source)}}
async function runTTSStream(){const asset_id=Number($('ttsAsset').value),model=$('ttsModel').value,input=$('ttsInput').value.trim(),mode=$('ttsStreamMode').value;if(!asset_id||!model||!input){alert('请选择模型并填写文本');return}if(mode==='design'&&!$('ttsStreamInstructions').value.trim()){alert('请填写音色描述');return}if(mode==='clone'&&!Number($('ttsProfileSelect').value)){alert('请先保存并选择参考音色');return}stopTTSStream();ttsStreamAbort=new AbortController();$('ttsStreamRun').disabled=true;$('ttsStreamStop').disabled=false;$('ttsStreamStatus').textContent='正在连接流式接口…';try{const AudioCtx=window.AudioContext||window.webkitAudioContext;if(!AudioCtx)throw Error('当前浏览器不支持 Web Audio API');ttsAudioContext=new AudioCtx();await ttsAudioContext.resume();ttsNextPlayTime=ttsAudioContext.currentTime+0.05;const body={asset_id,model,input,mode,voice:$('ttsStreamVoice').value,profile_id:mode==='clone'?Number($('ttsProfileSelect').value):null,language:$('ttsStreamLanguage').value,instructions:$('ttsStreamInstructions').value.trim()||null,api_key:$('ttsApiKey').value||null};const r=await fetch('/api/tts/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ttsStreamAbort.signal});if(!r.ok)throw Error((await r.text()).slice(0,1500));const reader=r.body.getReader(),decoder=new TextDecoder();let pending='',sampleRate=Number(r.headers.get('X-Sample-Rate'))||24000,channels=Number(r.headers.get('X-Channels'))||1,done=false,received=0;while(!done){const part=await reader.read();done=part.done;pending+=decoder.decode(part.value||new Uint8Array(),{stream:!done});let split;while((split=pending.indexOf('\n\n'))>=0){const frame=pending.slice(0,split);pending=pending.slice(split+2);const data=frame.split('\n').filter(x=>x.startsWith('data:')).map(x=>x.slice(5).trim()).join('\n');if(!data)continue;const event=JSON.parse(data);if(event.type==='speech.audio.delta'){queueTTSPCM(event.audio,sampleRate,channels);received++}else if(event.type==='speech.audio.error'||event.type==='error')throw Error(event.message||event.error?.message||'流式合成失败');else if(event.type==='speech.audio.done')$('ttsStreamStatus').textContent='生成完成，已接收 '+received+' 个音频块，时长 '+(event.duration??'—')+' 秒'} }if(!received)throw Error('流结束但没有收到音频数据，请确认服务端 SSE 事件协议');if($('ttsStreamStatus').textContent.startsWith('正在'))$('ttsStreamStatus').textContent='音频流接收完成，共 '+received+' 个音频块'}catch(e){if(e.name!=='AbortError')$('ttsStreamStatus').textContent='流式生成失败：'+e.message}finally{$('ttsStreamRun').disabled=false;$('ttsStreamStop').disabled=true;ttsStreamAbort=null}}
function switchEmbeddingMode(){const mode=$('embeddingMode').value;$('embeddingSimilarityPanel').style.display=mode==='similarity'?'block':'none';$('embeddingRetrievalPanel').style.display=mode==='retrieval'?'block':'none';$('embeddingPerformancePanel').style.display=mode==='performance'?'block':'none';$('embeddingResult').style.display='none';$('embeddingError').style.display='none'}
function renderEmbeddingMetrics(items){$('embeddingMetrics').innerHTML=items.map(x=>'<div class="metric"><span class="sub">'+esc(x[0])+'</span><strong>'+esc(x[1])+'</strong></div>').join('')}
async function runEmbeddingEvaluation(){
 const assetId=Number($('embeddingAsset').value),model=$('embeddingModel').value,mode=$('embeddingMode').value;
 if(!assetId||!model){alert('请选择模型资产和 Embedding 模型');return}
 let body={asset_id:assetId,model,mode,api_key:$('embeddingApiKey').value||null};
 const lines=id=>$(id).value.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
 if(mode==='similarity'){body.texts=lines('embeddingSimilarityTexts');if(body.texts.length<2){alert('语义相似度测试至少需要两条文本');return}if(body.texts.length>20){alert('最多支持 20 条文本');return}}
 if(mode==='retrieval'){body.query=$('embeddingQuery').value.trim();body.candidates=lines('embeddingCandidates');body.relevant_indices=$('embeddingRelevant').value.split(/[,，;；]/).map(x=>Number(x.trim())-1);body.top_k=Number($('embeddingTopK').value);if(!body.query||!body.candidates.length){alert('请填写查询文本和候选文本');return}if(body.relevant_indices.some(x=>!Number.isInteger(x)||x<0)){alert('相关候选序号必须为正整数');return}}
 if(mode==='performance'){body.texts=lines('embeddingPerformanceTexts');body.repeats=Number($('embeddingRepeats').value);if(!body.texts.length){alert('请填写性能测试文本');return}}
 const button=$('embeddingRun');button.disabled=true;button.textContent='正在评测…';$('embeddingError').style.display='none';$('embeddingResult').style.display='none';
 try{
  const response=await fetch('/api/embedding/evaluate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const data=await response.json();if(!response.ok)throw new Error(data.detail||'Embedding 评测失败');
  let metrics=[],details='';
  if(mode==='similarity'){
   metrics=[['向量维度',data.dimensions],['文本数量',data.vectors_count],['接口耗时',data.latency_ms+' ms']];
   details='<div class="panel-title" style="margin:18px 0 10px">余弦相似度矩阵</div><div class="table-wrap"><table><thead><tr><th>文本</th>'+data.texts.map((_,i)=>'<th>文本 '+(i+1)+'</th>').join('')+'</tr></thead><tbody>'+data.similarity_matrix.map((row,i)=>'<tr><td>'+esc(data.texts[i])+'</td>'+row.map(v=>'<td>'+(v===null?'—':Number(v).toFixed(4))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div><div class="sub" style="margin-top:8px">余弦相似度越接近 1，向量方向越接近；具体阈值应结合业务数据集确定。</div>';
  }else if(mode==='retrieval'){
   metrics=[['Hit@K',data.metrics.hit_at_k],['Precision@K',data.metrics.precision_at_k],['Recall@K',data.metrics.recall_at_k],['MRR',data.metrics.mrr],['nDCG@K',data.metrics.ndcg_at_k],['接口耗时',data.latency_ms+' ms']];
   details='<div class="panel-title" style="margin:18px 0 10px">候选文本排序结果（Top '+data.top_k+'）</div><div class="table-wrap"><table><thead><tr><th>排名</th><th>候选序号</th><th>相似度</th><th>标准答案</th><th>候选文本</th></tr></thead><tbody>'+data.ranking.map((x,i)=>'<tr><td>'+(i+1)+'</td><td>'+x.index+'</td><td>'+Number(x.score??0).toFixed(6)+'</td><td>'+(body.relevant_indices.includes(x.index-1)?'是':'否')+'</td><td style="white-space:normal;min-width:260px">'+esc(x.text)+'</td></tr>').join('')+'</tbody></table></div><div class="sub" style="margin-top:8px">指标说明：Hit@K 判断前 K 名是否命中；Precision/Recall 衡量前 K 名的准确率和召回率；MRR 衡量首个相关结果排名；nDCG 衡量排序质量。</div>';
  }else{
   metrics=[['向量维度',data.dimensions],['请求次数',data.repeats],['处理文本数',data.total_texts],['平均请求耗时',data.avg_latency_ms+' ms'],['最快 / 最慢',data.min_latency_ms+' / '+data.max_latency_ms+' ms'],['吞吐量',data.throughput_texts_per_second+' 条/秒']];
   details='<div class="sub" style="margin-top:14px">总耗时：'+data.total_elapsed_ms+' ms'+(data.usage_total_tokens===null?'':' · Token 总量：'+data.usage_total_tokens)+'</div>';
  }
  if(data.usage_total_tokens!==undefined&&data.usage_total_tokens!==null)details+='<div class="sub" style="margin-top:8px">Token 用量：'+data.usage_total_tokens+'</div>';
  renderEmbeddingMetrics(metrics);$('embeddingDetails').innerHTML=details;$('embeddingResult').style.display='block';
 }catch(e){$('embeddingError').textContent=e.message;$('embeddingError').style.display='block'}finally{button.disabled=false;button.textContent='开始评测　→'}
}
function openAssetChat(id){
 const asset=(window.modelAssets||[]).find(x=>x.id===id);if(!asset)return;
 chatTarget={asset_id:asset.id};
 $('chatModel').innerHTML=asset.models.map(m=>'<option value="'+esc(m.id)+'">'+esc(m.id)+'</option>').join('');
 $('chatMeta').textContent=asset.host+':'+asset.port+' · '+asset.base_url;
 $('chatApiKey').value='';chatMessages=[];$('chatMessages').innerHTML='<div class="sub" style="text-align:center;margin:auto">向模型发送第一条消息，开始对话。</div>';
 $('chatMask').style.display='flex';$('chatInput').focus();
}
function switchView(view){
 const assets=view==='assets',embedding=view==='embedding',tts=view==='tts';$('dashboardView').style.display=assets||embedding||tts?'none':'block';$('assetsView').style.display=assets?'block':'none';$('embeddingView').style.display=embedding?'block':'none';$('ttsView').style.display=tts?'block':'none';
 $('navDashboard').classList.toggle('active',!assets&&!embedding&&!tts);$('navAssets').classList.toggle('active',assets);$('navEmbedding').classList.toggle('active',embedding);$('navTTS').classList.toggle('active',tts);
 $('pageCrumb').textContent=assets?'数据管理　/　模型资产库':embedding?'模型测试　/　Embedding 测试':tts?'模型测试　/　TTS 语音评测':'工作台　/　总览仪表盘';if(assets||embedding||tts)loadAssets();
}
async function loadAssets(){
 try{
  const r=await fetch('/api/assets'),assets=await r.json();if(!r.ok)throw new Error(assets.detail||'加载模型资产失败');
  window.modelAssets=assets;$('assetCount').textContent=assets.length;$('assetListCount').textContent=assets.length+' 条资产';
  $('assetModelCount').textContent=assets.reduce((n,a)=>n+a.models.length,0);
  if(!assets.length){$('assetRows').innerHTML='<tr><td colspan="6" class="empty">暂无模型资产，扫描发现模型 API 后会自动收录。</td></tr>';return}
  $('assetRows').innerHTML=assets.map(a=>'<tr><td><b>'+esc(a.host)+'</b></td><td>'+a.port+'</td><td>'+esc(a.base_url+a.endpoint)+'</td><td>'+a.models.length+'</td><td>'+esc(new Date(a.first_seen).toLocaleString())+'</td><td>'+(a.models.some(m=>isEmbeddingModel(m.id))?'<button class="btn" onclick="openEmbeddingTest('+a.id+')">Embedding 测试</button>':'')+(a.models.some(m=>isTTSModel(m.id))?'<button class="btn" onclick="openTTSTest('+a.id+')">TTS 语音评测</button>':'')+(a.models.some(m=>!isEmbeddingModel(m.id)&&!isTTSModel(m.id)&&!isRerankerModel(m.id))?'<button class="btn secondary" onclick="openAssetChat('+a.id+')">在线对话</button>':'')+(a.models.some(m=>isRerankerModel(m.id))?'<span class="pill">Reranker · 暂未支持</span>':'')+' <button class="btn secondary" onclick="deleteAsset('+a.id+')">删除</button><div class="detail">'+a.models.map(m=>'<span class="model">'+esc(m.id)+'</span>').join('')+'</div></td></tr>').join('');
  const embeddingAssets=assets.filter(a=>a.models.some(m=>isEmbeddingModel(m.id)));$('embeddingAsset').innerHTML=embeddingAssets.map(a=>'<option value="'+a.id+'">'+esc(a.host+':'+a.port+' · '+a.base_url)+'</option>').join('');refreshEmbeddingModels();const ttsAssets=assets.filter(a=>a.models.some(m=>isTTSModel(m.id)));$('ttsAsset').innerHTML=ttsAssets.map(a=>'<option value="'+a.id+'">'+esc(a.host+':'+a.port+' · '+a.base_url)+'</option>').join('');refreshTTSModels();
 }catch(e){alert(e.message)}
}
async function deleteAsset(id){
 if(!confirm('确定从模型资产库删除该接口吗？'))return;
 try{const r=await fetch('/api/assets/'+id,{method:'DELETE'}),d=await r.json();if(!r.ok)throw new Error(d.detail||'删除失败');loadAssets()}catch(e){alert(e.message)}
}
function closeChat(){$('chatMask').style.display='none'}
function addChatBubble(role,content){const box=document.createElement('div');box.className='chat-msg '+role;box.textContent=content;$('chatMessages').appendChild(box);$('chatMessages').scrollTop=$('chatMessages').scrollHeight;return box}
function parseChatFrame(frame,assistantBubble){const line=frame.split(/\r?\n/).find(x=>x.startsWith('data:'));if(!line)return;try{const event=JSON.parse(line.slice(5).trim());if(event.type==='delta'){assistantBubble.textContent+=event.content;$('chatMessages').scrollTop=$('chatMessages').scrollHeight}else if(event.type==='error'){assistantBubble.className='chat-msg error';assistantBubble.textContent=event.message;throw new Error(event.message)}}catch(e){if(e instanceof SyntaxError)return;throw e}}
async function sendChat(){
 const input=$('chatInput'),content=input.value.trim();if(!content||!chatTarget)return;
 const send=$('chatSend');send.disabled=true;input.disabled=true;
 if(!$('chatMessages').querySelector('.chat-msg'))$('chatMessages').innerHTML='';
 chatMessages.push({role:'user',content});addChatBubble('user',content);input.value='';
 const assistantBubble=addChatBubble('assistant','');chatMessages.push({role:'assistant',content:''});
 try{
  const response=await fetch('/api/chat/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...chatTarget,model:$('chatModel').value,api_key:$('chatApiKey').value||null,messages:chatMessages.slice(0,-1)})});
  if(!response.ok){let detail='请求失败：HTTP '+response.status;try{const data=await response.json();detail=data.detail||detail}catch(e){}throw new Error(detail)}
  if(!response.body)throw new Error('浏览器不支持流式响应');
  const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',answer='';
  while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});const frames=buffer.split(/\r?\n\r?\n/);buffer=frames.pop()||'';for(const frame of frames){try{parseChatFrame(frame,assistantBubble);answer=assistantBubble.textContent}catch(e){throw e}}}
  if(buffer.trim())parseChatFrame(buffer,assistantBubble);
  if(!assistantBubble.textContent)assistantBubble.textContent='（模型未返回文本内容）';
  chatMessages[chatMessages.length-1].content=assistantBubble.textContent;
 }catch(e){assistantBubble.className='chat-msg error';assistantBubble.textContent=e.message;chatMessages.pop();chatMessages.pop()}
 finally{send.disabled=false;input.disabled=false;input.focus()}
}
$('chatInput').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();sendChat()}});
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function loadTasks(){try{const r=await fetch('/api/tasks'),a=await r.json();$('statTasks').textContent=a.length}catch(e){}}
loadAssets();
loadTasks();
</script></body></html>
"""
