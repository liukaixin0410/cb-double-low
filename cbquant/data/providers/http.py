"""限速 + 重试的 HTTP 客户端。

数据采集必须可断点续跑：所有原始响应落盘为 JSON，重建仓库时优先读缓存。
"""
from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from cbquant.config import SETTINGS

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}


class RateLimiter:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                time.sleep(self._next_at - now)
            self._next_at = time.monotonic() + self.min_interval


class HttpClient:
    def __init__(
        self,
        timeout: Optional[int] = None,
        retries: Optional[int] = None,
        min_interval: Optional[float] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        cfg = SETTINGS.data.request
        self.timeout = timeout or cfg.timeout
        self.retries = retries if retries is not None else cfg.retries
        self.backoff = cfg.backoff
        self.limiter = RateLimiter(min_interval if min_interval is not None else cfg.min_interval)
        self.session = requests.Session()
        self.session.headers.update(_DEFAULT_HEADERS)
        if headers:
            self.session.headers.update(headers)

    def get_json(self, url: str, params: Optional[dict] = None) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001 - 网络异常统一重试
                last_err = exc
                if attempt < self.retries:
                    time.sleep(self.backoff ** attempt + random.uniform(0, 0.3))
        raise RuntimeError(f"GET 失败 {url}: {last_err}")

    def post_json(self, url: str, data: dict) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.post(url, data=data, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.retries:
                    time.sleep(self.backoff ** attempt + random.uniform(0, 0.3))
        raise RuntimeError(f"POST 失败 {url}: {last_err}")


def load_or_fetch_json(
    client: HttpClient,
    cache_path: Path,
    url: str,
    params: Optional[dict] = None,
    method: str = "GET",
    force: bool = False,
) -> Any:
    """缓存优先；force=True 时强制刷新并覆盖缓存。"""
    if cache_path.exists() and not force:
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except json.JSONDecodeError:
            cache_path.unlink(missing_ok=True)

    payload = client.get_json(url, params=params) if method == "GET" else client.post_json(url, params or {})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    tmp.replace(cache_path)
    return payload
