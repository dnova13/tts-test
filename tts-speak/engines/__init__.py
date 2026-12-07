"""model.json의 engine 이름으로 엔진을 고른다.

엔진 모듈은 고를 때만 불러온다 (설치 안 된 엔진 때문에 다른 엔진이 막히지 않게).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from .base import Audio, Engine

ENGINES = {
    "system": ("engines.system", "SystemEngine"),
    "gptsovits": ("engines.gptsovits", "GptSovitsEngine"),
    "melo": ("engines.melo", "MeloEngine"),
}

__all__ = ["Audio", "Engine", "ENGINES", "read_spec", "load_engine"]


def read_spec(model_dir: Path) -> dict:
    spec_path = model_dir / "model.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"model.json이 없습니다: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    if spec.get("engine") not in ENGINES:
        raise ValueError(f"모르는 엔진입니다: {spec.get('engine')!r} (가능: {', '.join(ENGINES)})")
    return spec


def load_engine(model_dir: Path) -> Engine:
    spec = read_spec(model_dir)
    module_name, class_name = ENGINES[spec["engine"]]
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(model_dir.resolve(), spec)
