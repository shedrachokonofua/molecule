"""WASI has no mmap. Dulwich falls back to plain reads when mmap.mmap raises."""
ACCESS_READ, ACCESS_WRITE, ACCESS_COPY = 1, 2, 3


class mmap:  # noqa: N801  (stdlib name)
    def __init__(self, *args, **kwargs):
        raise OSError("mmap is unavailable on WASI")
