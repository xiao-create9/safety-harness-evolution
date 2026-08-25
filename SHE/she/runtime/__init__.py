"""Runtime components for the lightweight SHE safety harness."""

__all__ = ["SHERuntime"]


def __getattr__(name: str):
    if name == "SHERuntime":
        from she.runtime.harness import SHERuntime

        return SHERuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
