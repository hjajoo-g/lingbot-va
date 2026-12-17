# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Standalone companion benchmarking, determinism, metrics, and opt-in audit utilities
# designed to live outside the core lingbot-va repository checkout.
import os
import sys


def resolve_lingbot_va_root() -> str:
    """Locate the external lingbot-va repository via LINGBOT_VA_ROOT, PYTHONPATH, or cwd.

    Also removes this benchmark/ package directory from sys.path so benchmark/configs.py
    never shadows wan_va/configs/ when a script inside benchmark/ is executed directly.
    Returns the absolute path to the lingbot-va repository root (for git_sha_dirty, etc.).
    """
    bench_pkg_dir = os.path.dirname(os.path.abspath(__file__))
    bench_root = os.path.dirname(bench_pkg_dir)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != bench_pkg_dir]

    env_root = os.environ.get("LINGBOT_VA_ROOT")
    core_root = None
    if env_root:
        cand = os.path.abspath(env_root)
        if not os.path.isfile(os.path.join(cand, "wan_va", "train.py")):
            raise ImportError(
                f"LINGBOT_VA_ROOT={env_root!r} does not contain wan_va/train.py"
            )
        core_root = cand
    else:
        for entry in list(sys.path) + [os.getcwd()]:
            c = os.path.abspath(entry or ".")
            if os.path.isfile(os.path.join(c, "wan_va", "train.py")):
                core_root = c
                break
            if os.path.basename(c) == "wan_va" and os.path.isfile(os.path.join(c, "train.py")):
                core_root = os.path.dirname(c)
                break
    if core_root is None:
        raise ImportError(
            "Cannot locate lingbot-va repository (expected wan_va/train.py). "
            "Set LINGBOT_VA_ROOT=/path/to/lingbot-va or add /path/to/lingbot-va to PYTHONPATH."
        )

    wan_va_dir = os.path.join(core_root, "wan_va")
    for p in (bench_root, wan_va_dir, core_root):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return core_root
