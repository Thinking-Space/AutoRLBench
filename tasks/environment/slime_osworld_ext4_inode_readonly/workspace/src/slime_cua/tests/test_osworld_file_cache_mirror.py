from __future__ import annotations

import os

from slime_cua.polar.osworld_file_cache_mirror import (
    AZURE_BASE_URL_ENV,
    AZURE_SAS_TOKEN_ENV,
    rewrite_osworld_file_cache_url,
)
from slime_cua.polar.osworld_runtime import OSWorldRuntime


def test_runtime_spec_mirror_env_replaces_stale_gateway_sas(monkeypatch) -> None:
    monkeypatch.setenv(AZURE_BASE_URL_ENV, "https://old.example/cache")
    monkeypatch.setenv(AZURE_SAS_TOKEN_ENV, "se=expired&sig=old")

    OSWorldRuntime._install_file_cache_mirror_env(
        {
            AZURE_BASE_URL_ENV: "https://new.example/cache",
            AZURE_SAS_TOKEN_ENV: "se=future&sig=new",
        }
    )

    assert os.environ[AZURE_BASE_URL_ENV] == "https://new.example/cache"
    assert os.environ[AZURE_SAS_TOKEN_ENV] == "se=future&sig=new"

    rewritten = rewrite_osworld_file_cache_url(
        "https://huggingface.co/datasets/xlangai/"
        "ubuntu_osworld_file_cache/resolve/main/gimp/example/input.png"
    )
    assert rewritten == (
        "https://new.example/cache/gimp/example/input.png?se=future&sig=new"
    )
