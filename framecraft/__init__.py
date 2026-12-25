"""FrameCraft: video production engine with cloud, local and programmatic backends. No local GPU is required."""
__version__ = "2.1.0"


def requirement(extra: str = "") -> str:
    """What to give pip. The package is not on PyPI yet, so it is always the tagged source of this version."""
    return f'"framecraft-studio{f"[{extra}]" if extra else ""} @ git+https://github.com/always7895/framecraft.git@v{__version__}"'
