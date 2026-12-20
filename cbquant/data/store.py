"""Parquet 数据仓库：原子写入、版本清单、PIT 读取闸门。"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from cbquant.config import SETTINGS
from cbquant.data import schema


def new_data_version() -> str:
    """一次采集一个版本号，写入每行，便于复现与回滚。"""
    return datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%SZ")


class ParquetStore:
    def __init__(self, parquet_dir: Optional[Path] = None, manifest_path: Optional[Path] = None) -> None:
        self.dir = Path(parquet_dir or SETTINGS.data.parquet_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = Path(manifest_path or SETTINGS.data.manifest)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- 写入 ----------
    def write(self, table: str, df: pd.DataFrame, source_note: str = "") -> dict:
        """校验后原子写入：先写临时文件再 os.replace，失败不破坏旧文件。"""
        clean = schema.validate(table, df)
        target = self.dir / f"{table}.parquet"

        fd, tmp_name = tempfile.mkstemp(dir=str(self.dir), suffix=".parquet.tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            clean.to_parquet(tmp_path, index=False, compression="snappy")
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        meta = {
            "rows": int(len(clean)),
            "version": str(clean["data_version"].iloc[0]),
            "source": "|".join(sorted(clean["source"].astype(str).unique())),
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": self._sha256(target),
            "date_min": str(clean["effective_date"].min().date()),
            "date_max": str(clean["effective_date"].max().date()),
            "partial_rows": int((clean["completeness_flag"] != "ok").sum()),
            "source_note": source_note,
        }
        self._update_manifest(table, meta)
        return meta

    def _sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _update_manifest(self, table: str, meta: dict) -> None:
        manifest = self.manifest()
        manifest.setdefault("tables", {})[table] = meta
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.manifest_path)

    def manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {"tables": {}}
        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ---------- 读取 ----------
    def exists(self, table: str) -> bool:
        return (self.dir / f"{table}.parquet").exists()

    def read(self, table: str, columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
        path = self.dir / f"{table}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"表不存在：{path}")
        return pd.read_parquet(path, columns=list(columns) if columns else None)

    def as_of(
        self,
        table: str,
        trade_date,
        columns: Optional[Iterable[str]] = None,
        codes: Optional[List[str]] = None,
        code_col: str = "cb_code",
    ) -> pd.DataFrame:
        """PIT 唯一读取入口：只返回 available_date <= trade_date 的记录。"""
        df = self.read(table, columns=columns)
        if "available_date" not in df.columns:
            raise schema.SchemaError(f"{table} 缺少 available_date，禁止用于回测")
        gate = pd.Timestamp(trade_date).normalize()
        df = df[df["available_date"] <= gate]
        if codes is not None:
            df = df[df[code_col].isin(codes)]
        return schema.assert_pit_read(df, gate).reset_index(drop=True)

    def tables(self) -> List[str]:
        return sorted(p.stem for p in self.dir.glob("*.parquet"))
