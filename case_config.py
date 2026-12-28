from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

CONFIG_FILENAME = "case_config.json"
SOURCE_STL_REL = Path("source_stl") / "original.stl"


def save_case_config(case_dir: Path | str, payload: dict[str, Any]) -> Path:
    """case_dir/case_config.json へ原子的に設定を保存する。"""
    target_dir = Path(case_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = target_dir / CONFIG_FILENAME
    tmp_path = target_dir / f".{CONFIG_FILENAME}.tmp"

    data: dict[str, Any] = {
        "schema_version": 1,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    data.update(payload)

    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(cfg_path)
    return cfg_path


def load_case_config(case_dir: Path | str) -> dict[str, Any] | None:
    """case_config.json を読み込む。未作成または破損時は None を返す。"""
    cfg_path = Path(case_dir) / CONFIG_FILENAME
    if not cfg_path.exists():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_source_stl(case_dir: Path | str, stl_bytes: bytes) -> Path:
    """回転・単位変換前の元 STL をケース内に非破壊で保存する。"""
    dst = Path(case_dir) / SOURCE_STL_REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(stl_bytes)
    return dst


def load_source_stl(case_dir: Path | str) -> bytes | None:
    """ケース内に保存された元 STL のバイト列を返す。"""
    src = Path(case_dir) / SOURCE_STL_REL
    if not src.exists():
        return None
    try:
        return src.read_bytes()
    except OSError:
        return None


def _strip_foam_comments(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//.*", "", no_block)


def infer_fallback_from_controldict(case_dir: Path | str) -> dict[str, Any]:
    """case_config.json が無い旧ケース向けに controlDict から主要値を推定する。"""
    cdict = Path(case_dir) / "simulation" / "system" / "controlDict"
    if not cdict.exists():
        return {}
    try:
        clean = _strip_foam_comments(cdict.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return {}

    # functions ブロック内の writeInterval (forceCoeffs 用など) と混同しないよう前半だけ使う
    header_part = re.split(r"\bfunctions\s*\{", clean, maxsplit=1)[0]
    out: dict[str, Any] = {}

    for key, dest, cast in [
        ("endTime", "end_time", lambda s: int(round(float(s)))),
        ("writeInterval", "write_interval", lambda s: float(s)),
        ("purgeWrite", "purge_write", lambda s: int(round(float(s)))),
    ]:
        m = re.search(rf"^\s*{key}\s+([0-9eE+\-.]+)\s*;", header_part, flags=re.M)
        if m:
            try:
                out[dest] = cast(m.group(1))
            except ValueError:
                pass

    for key, dest in [("lRef", "lref"), ("Aref", "aref_raw")]:
        m = re.search(rf"\b{key}\s+([0-9eE+\-.]+)\s*;", clean)
        if m:
            try:
                out[dest] = float(m.group(1))
            except ValueError:
                pass

    m_cofr = re.search(
        r"\bCofR\s*\(\s*([0-9eE+\-.]+)\s+([0-9eE+\-.]+)\s+([0-9eE+\-.]+)\s*\)\s*;",
        clean,
    )
    if m_cofr:
        try:
            out["cofr"] = [float(m_cofr.group(i)) for i in (1, 2, 3)]
        except ValueError:
            pass

    if out:
        out["_source"] = "controlDict_fallback"
    return out
