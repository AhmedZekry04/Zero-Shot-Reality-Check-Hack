"""Start the official engine while writing evaluator-only diagnostics to a pipe."""
from __future__ import annotations

import os

from rc_engine.__main__ import main as serve

from infra.eval_diagnostics import observe_engine


def main():
    descriptor = int(os.environ.pop("RC_DIAGNOSTIC_FD"))
    with os.fdopen(descriptor, "w", buffering=1) as stream:
        observe_engine(stream, serve, include_oracle=os.environ.get("RC_DEBUG_ORACLE") == "1")


if __name__ == "__main__":
    main()
