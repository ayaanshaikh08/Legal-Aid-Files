import functools
import time
from typing import Callable, Optional

from app.rag.utils.logging_utils import get_logger

logger = get_logger(__name__)


class Timer:

    def __init__(self, name: str = "Timer", log_level: str = "info"):
        self.name = name
        self.log_level = log_level
        self._start: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        msg = f"{self.name} took {self.elapsed:.4f}s"
        log_method = getattr(logger, self.log_level, logger.info)
        log_method(msg)

    def __str__(self) -> str:
        return f"{self.name}: {self.elapsed:.4f}s"


def time_function(func: Optional[Callable] = None, log_level: str = "info"):
    if func is not None:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with Timer(name=func.__name__, log_level=log_level):
                return func(*args, **kwargs)
        return wrapper

    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            with Timer(name=f.__name__, log_level=log_level):
                return f(*args, **kwargs)
        return wrapper
    return decorator
