"""Helpers for mirroring OSWorld HuggingFace file-cache URLs to Azure Blob."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

HF_FILE_CACHE_PREFIX = (
    "https://huggingface.co/datasets/xlangai/"
    "ubuntu_osworld_file_cache/resolve/main/"
)

AZURE_BASE_URL_ENV = "OSWORLD_FILE_CACHE_AZURE_BASE_URL"
AZURE_SAS_TOKEN_ENV = "OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN"
AZURE_SAS_TOKEN_ENV_LEGACY = "OSWORLD_FILE_CACHE_SAS_TOKEN"

_HF_URL_RE = re.compile(re.escape(HF_FILE_CACHE_PREFIX) + r'([^\s"<>]+)')


def mirror_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    source: Mapping[str, str] = env or os.environ
    out: dict[str, str] = {}
    for key in (
        AZURE_BASE_URL_ENV,
        AZURE_SAS_TOKEN_ENV,
        AZURE_SAS_TOKEN_ENV_LEGACY,
    ):
        value = source.get(key)
        if value:
            out[key] = str(value)
    return out


def rewrite_osworld_file_cache_url(
    value: str,
    env: Mapping[str, str] | None = None,
) -> str:
    if not isinstance(value, str) or HF_FILE_CACHE_PREFIX not in value:
        return value

    source: Mapping[str, str] = env or os.environ
    base = str(source.get(AZURE_BASE_URL_ENV) or "").strip()
    if not base:
        return value

    embedded_sas = ""
    if "?" in base:
        base, embedded_sas = base.split("?", 1)
        embedded_sas = "?" + embedded_sas
    base = base.rstrip("/")
    sas = str(
        source.get(AZURE_SAS_TOKEN_ENV)
        or source.get(AZURE_SAS_TOKEN_ENV_LEGACY)
        or embedded_sas
        or ""
    ).strip()

    def _replace(match: re.Match[str]) -> str:
        rel_path = match.group(1).rstrip("\\")
        rel_path = rel_path.split("#", 1)[0].split("?", 1)[0]
        url = f"{base}/{rel_path}"
        if not sas:
            return url
        if sas.startswith("?"):
            return url + sas
        if sas.startswith("&"):
            return url + ("&" if "?" in url else "?") + sas[1:]
        return url + ("&" if "?" in url else "?") + sas

    return _HF_URL_RE.sub(_replace, value)


def rewrite_urls_in_obj(
    obj: Any,
    env: Mapping[str, str] | None = None,
) -> Any:
    if isinstance(obj, str):
        return rewrite_osworld_file_cache_url(obj, env=env)
    if isinstance(obj, list):
        return [rewrite_urls_in_obj(item, env=env) for item in obj]
    if isinstance(obj, tuple):
        return tuple(rewrite_urls_in_obj(item, env=env) for item in obj)
    if isinstance(obj, dict):
        return {key: rewrite_urls_in_obj(value, env=env) for key, value in obj.items()}
    return obj
