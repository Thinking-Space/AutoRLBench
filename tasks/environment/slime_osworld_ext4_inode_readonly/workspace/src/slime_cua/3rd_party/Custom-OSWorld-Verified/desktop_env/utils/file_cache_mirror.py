"""Rewrite OSWorld HuggingFace file-cache URLs to an Azure Blob mirror.

The public OSWorld task JSONs reference files under
``https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/`` for
setup/evaluation assets.  In large parallel rollouts HuggingFace occasionally
returns 504s; this helper lets the same task JSONs transparently read from a
private Azure Blob mirror instead.

Environment variables:

``OSWORLD_FILE_CACHE_AZURE_BASE_URL``
    Blob base URL/prefix, e.g.
    ``https://<account>.blob.core.windows.net/<container>/osworld_file_cache``.
    The relative path after HF ``resolve/main/`` is appended to this prefix.
    For convenience, this value may include a SAS query string.

``OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN`` or ``OSWORLD_FILE_CACHE_SAS_TOKEN``
    SAS token appended to rewritten Blob URLs.  It may start with ``?``, ``&``,
    or neither.
"""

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
    """Return the subset of environment needed for URL rewriting."""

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
    """Rewrite any OSWorld HF file-cache URLs embedded in ``value``.

    If no Azure base URL is configured, ``value`` is returned unchanged.  Query
    strings from HuggingFace URLs (for example ``?download=true``) are dropped
    because Azure Blob SAS is supplied separately.
    """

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
        rel_path = match.group(1)
        # The regex may see a JSON-escaped quote when called on raw text.
        rel_path = rel_path.rstrip("\\")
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
    """Recursively rewrite OSWorld HF file-cache URLs in JSON-like objects."""

    if isinstance(obj, str):
        return rewrite_osworld_file_cache_url(obj, env=env)
    if isinstance(obj, list):
        return [rewrite_urls_in_obj(item, env=env) for item in obj]
    if isinstance(obj, tuple):
        return tuple(rewrite_urls_in_obj(item, env=env) for item in obj)
    if isinstance(obj, dict):
        return {key: rewrite_urls_in_obj(value, env=env) for key, value in obj.items()}
    return obj
