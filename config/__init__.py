"""Configuration module initialization."""

from config.settings import Config, Environment

# Load default config
settings = Config()

__all__ = ["settings", "Config", "Environment"]
