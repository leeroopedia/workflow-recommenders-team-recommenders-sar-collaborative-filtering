"""Timer utility for benchmarking workflow steps."""

from timeit import default_timer


class Timer:
    """Simple timer for measuring execution duration of workflow steps.

    Can be used as a context manager or with explicit start/stop calls.

    Examples:
        >>> import time
        >>> with Timer() as t:
        ...     time.sleep(0.1)
        >>> t.interval > 0
        True
    """

    def __init__(self) -> None:
        self._timer = default_timer
        self._interval = 0.0
        self.running = False

    def __enter__(self) -> "Timer":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    def __str__(self) -> str:
        return f"{self.interval:0.4f}"

    def start(self) -> None:
        """Start the timer."""
        self.init = self._timer()
        self.running = True

    def stop(self) -> None:
        """Stop the timer and record the elapsed interval."""
        self.end = self._timer()
        try:
            self._interval = self.end - self.init
            self.running = False
        except AttributeError:
            raise ValueError(
                "Timer has not been initialized: use start() or the contextual "
                "form with Timer() as t:"
            )

    @property
    def interval(self) -> float:
        """Get the elapsed time in seconds.

        Returns:
            float: Elapsed seconds.

        Raises:
            ValueError: If the timer has not been stopped yet.
        """
        if self.running:
            raise ValueError("Timer has not been stopped, please use stop().")
        return self._interval
