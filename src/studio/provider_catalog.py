"""Live provider metadata for Studio, sourced from the runtime registry."""

from copy import deepcopy
from src.engine.providers.Registry import ProviderRegistry


def discover_providers():
    registry = ProviderRegistry()
    registry.discover()
    return dict(registry.providers)


def provider_names():
    return sorted(discover_providers())


def provider_defaults(name):
    provider = discover_providers().get(name)
    if provider is None:
        return {"model_name": "", "generation_config": {}}
    return {
        "model_name": getattr(provider, "defaultModel", "") or "",
        "generation_config": deepcopy(getattr(provider, "defaultConfig", {}) or {}),
    }


def output_token_key(name):
    provider = discover_providers().get(name)
    return getattr(provider, "studio_output_token_key", "max_tokens")


def supports_native_context(name):
    provider = discover_providers().get(name)
    return bool(getattr(provider, "studio_native_context", False))
