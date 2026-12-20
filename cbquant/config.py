"""项目配置加载。

所有路径统一相对仓库根目录解析，避免脚本从不同工作目录启动时路径漂移。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RequestConfig:
    timeout: int = 20
    retries: int = 3
    backoff: float = 1.6
    min_interval: float = 0.08
    workers: int = 6


@dataclass
class DataConfig:
    raw_dir: Path = REPO_ROOT / "data" / "raw"
    parquet_dir: Path = REPO_ROOT / "data" / "parquet"
    log_dir: Path = REPO_ROOT / "data" / "logs"
    manifest: Path = REPO_ROOT / "data" / "manifest.json"
    history_start: str = "2014-01-01"
    request: RequestConfig = field(default_factory=RequestConfig)


@dataclass
class Settings:
    raw: Dict[str, Any]
    data: DataConfig

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    cfg_path = Path(path) if path else REPO_ROOT / "config" / "settings.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    d = raw.get("data", {}) or {}
    req = d.get("request", {}) or {}
    data_cfg = DataConfig(
        raw_dir=REPO_ROOT / d.get("raw_dir", "data/raw"),
        parquet_dir=REPO_ROOT / d.get("parquet_dir", "data/parquet"),
        log_dir=REPO_ROOT / d.get("log_dir", "data/logs"),
        manifest=REPO_ROOT / d.get("manifest", "data/manifest.json"),
        history_start=str(d.get("history_start", "2014-01-01")),
        request=RequestConfig(**req),
    )
    return Settings(raw=raw, data=data_cfg)


SETTINGS = load_settings()
