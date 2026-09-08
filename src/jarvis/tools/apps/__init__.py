"""Per-application skills: knowing how to work each site, not just any site."""

from .catalog import APPS, WebApp, resolve
from .tools import app_tools

__all__ = ["APPS", "WebApp", "app_tools", "resolve"]
