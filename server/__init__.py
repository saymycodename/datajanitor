"""DataJanitor server package."""

try:
    from server.environment import DataJanitorEnvironment
except ImportError:
    from .environment import DataJanitorEnvironment

__all__ = ["DataJanitorEnvironment"]
