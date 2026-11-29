"""Minimal stand-in for the modal package so infra/claude_e2e.py imports inside the judged image (local runs only)."""


class _Any:
    def __getattr__(self, name):
        return _Any()

    def __call__(self, *args, **kwargs):
        return _Any()

    def __truediv__(self, other):
        return _Any()


class _App:
    def __init__(self, *args, **kwargs):
        pass

    def function(self, *args, **kwargs):
        return lambda f: f

    def local_entrypoint(self, *args, **kwargs):
        return lambda f: f

    def cls(self, *args, **kwargs):
        return lambda c: c


App = _App
Image = _Any()
Volume = _Any()
Dict = _Any()
Cls = _Any()


def method(*args, **kwargs):
    return lambda f: f
