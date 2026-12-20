"""Forge AI local SDK. Heavy dependencies load only when needed."""
from .config import Settings
from .sdk import API, ML, Forge

__version__ = "0.6.0"
__all__ = ["API", "ML", "Forge", "Settings"]
