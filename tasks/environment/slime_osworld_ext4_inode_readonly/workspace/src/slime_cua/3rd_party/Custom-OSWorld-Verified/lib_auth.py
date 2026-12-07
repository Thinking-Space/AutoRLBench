"""Azure OpenAI authentication helper.

Provides Azure AD token-based auth (via AzureCliCredential or ManagedIdentityCredential)
as the default, with API key fallback.

Usage:
    from lib_auth import get_client

    # Auto: uses Azure AD token if no OPENAI_API_KEY set, otherwise uses key
    client = get_client()

    # Explicit Azure AD (local dev)
    client = get_client(use_azure_ad=True)

    # Explicit API key
    client = get_client(api_key="my-key")

Note on token expiry:
    When using Azure AD auth, the returned OpenAI client contains a static bearer
    token that expires after ~1 hour. Callers should NOT cache the client for long
    periods — create a new client per request or short batch of requests.
"""

import os
import logging
import threading
from typing import Optional
from openai import OpenAI

logger = logging.getLogger("desktopenv.auth")

_token_provider = None
_token_lock = threading.Lock()

MANAGED_IDENTITY_CLIENT_ID = os.environ.get("AZURE_MANAGED_IDENTITY_CLIENT_ID")


def init_credential(remote_cred: bool = False):
    """Initialize the Azure AD token provider.

    Args:
        remote_cred: If True, use ManagedIdentityCredential (for Azure ML compute).
                     If False, use AzureCliCredential (for local dev).
    """
    global _token_provider
    try:
        from azure.identity import AzureCliCredential, ManagedIdentityCredential
        from azure.identity import get_bearer_token_provider
    except ImportError:
        raise ImportError(
            "azure-identity package is required for Azure AD authentication. "
            "Install it with: pip install azure-identity"
        )

    if remote_cred:
        credential = ManagedIdentityCredential(client_id=MANAGED_IDENTITY_CLIENT_ID)
    else:
        credential = AzureCliCredential()

    _token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default"
    )
    logger.info("Azure AD credential initialized (remote=%s)", remote_cred)


def get_api_token() -> str:
    """Get a fresh Azure AD bearer token.

    Thread-safe: uses double-checked locking to ensure init_credential()
    is called exactly once even under concurrent access.
    The underlying token provider handles caching and refresh internally;
    each call returns a valid token (refreshed automatically if expired).
    """
    global _token_provider
    if _token_provider is None:
        with _token_lock:
            if _token_provider is None:  # double-checked locking
                # Auto-detect: if running on Azure ML, use managed identity
                remote = os.path.exists("/mnt/amldc") or os.environ.get("AZUREML_RUN_ID")
                init_credential(remote_cred=bool(remote))
    return _token_provider()


def get_client(
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    use_azure_ad: Optional[bool] = None,
) -> OpenAI:
    """Create an OpenAI client configured for Azure.

    Auth priority:
    1. Explicit api_key parameter
    2. OPENAI_API_KEY env var (if non-empty)
    3. Azure AD token (auto-detected local vs remote)

    Args:
        api_key: Explicit API key. If provided, uses key auth.
        api_base: Base URL. Defaults to OPENAI_BASE_URL env var.
        use_azure_ad: If True, force Azure AD auth. If False/None, use
                      api_key or env var, falling back to Azure AD if neither
                      is available.
    """
    api_base = api_base or os.environ.get(
        "OPENAI_BASE_URL", "https://openai.example.invalid/openai/v1"
    )

    # Determine auth method
    if use_azure_ad is True:
        token = get_api_token()
        return OpenAI(api_key=token, base_url=api_base)
    elif api_key:
        return OpenAI(
            api_key=api_key,
            base_url=api_base,
            default_headers={"api-key": api_key},
        )
    else:
        # Auto: check env var first, then fall back to Azure AD
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return OpenAI(
                api_key=env_key,
                base_url=api_base,
                default_headers={"api-key": env_key},
            )
        else:
            token = get_api_token()
            return OpenAI(api_key=token, base_url=api_base)
