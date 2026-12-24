#!/usr/bin/env python3
"""Measure recipe for a Python module, as imported in the application's own
environment. Prints one number; lower is better.

    measure.py <metric> <module> [--python CMD]

Metrics:
    import_ms        import time, ms (best of 5 fresh interpreters)
    import_rss_mb    memory after import, MB, less a bare interpreter's
    modules_loaded   modules loaded on import
    installed_mb     installed size with exclusive dependencies, MB
    exclusive_deps   dependencies nothing else needs

`--python` is the command that runs Python where the application's
dependencies are installed (default: this interpreter), for example
"docker compose exec -T api python". The probes run in fresh interpreters;
nothing here imports the measured module itself. A module that does not
import exits 1 with the error on stderr. Standard library only."""

import argparse
import json
import shlex
import subprocess
import sys

RUNS = 5
METRICS = ("import_ms", "import_rss_mb", "modules_loaded", "installed_mb", "exclusive_deps")

# argv[1] is the module ("" for a bare interpreter). json is imported after
# the measurement so it is not charged to, or hidden from, the module.
_IMPORT_PROBE = r"""
import sys, time, resource
mod = sys.argv[1]
before = len(sys.modules)
err = None
t = time.perf_counter()
if mod:
    try:
        __import__(mod)
    except BaseException as e:
        err = type(e).__name__ + ": " + str(e)
ms = (time.perf_counter() - t) * 1000
loaded = len(sys.modules) - before
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)
import json
print(json.dumps({"import_ms": ms, "rss_mb": rss, "modules_loaded": loaded, "error": err}))
"""

# Installed size. A top-level module owned by a distribution is charged the
# distribution plus every distribution reachable only through it; a module
# inside another distribution (a derived library living in the app) is
# charged its own files and no dependencies.
_SIZE_PROBE = r"""
import sys, os, re, json, importlib.util
import importlib.metadata as md
mod = sys.argv[1]
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()

def tree_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for base, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return total

out = {"installed_mb": None, "exclusive_deps": None, "distribution": None, "error": None}
try:
    owners = md.packages_distributions().get(mod, []) if "." not in mod else []
    if owners:
        dists = {}
        for d in md.distributions():
            name = d.metadata["Name"]
            if name:
                dists.setdefault(norm(name), d)
        def requires(d):
            found = set()
            for r in d.requires or []:
                if re.search(r"extra\s*==", r.partition(";")[2]):
                    continue
                m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", r)
                if m and norm(m.group()) in dists:
                    found.add(norm(m.group()))
            return found
        graph = {n: requires(d) for n, d in dists.items()}
        def reach(starts, block=None):
            seen, todo = set(), list(starts)
            while todo:
                n = todo.pop()
                if n in seen or n == block:
                    continue
                seen.add(n)
                todo.extend(graph.get(n, ()))
            return seen
        up = norm(owners[0])
        closure = reach([up])
        kept = reach([n for n in graph if n not in closure], block=up)
        exclusive = closure - kept - {up}
        def dist_size(d):
            total = 0
            for f in d.files or []:
                if "__pycache__" in f.parts:
                    continue
                try:
                    total += os.path.getsize(d.locate_file(f))
                except OSError:
                    pass
            return total
        size = sum(dist_size(dists[n]) for n in exclusive | {up})
        out.update(installed_mb=size / 1048576, exclusive_deps=len(exclusive), distribution=dists[up].metadata["Name"])
    else:
        spec = importlib.util.find_spec(mod)
        if spec is None:
            raise ModuleNotFoundError("No module named " + repr(mod))
        places = list(spec.submodule_search_locations or []) or [spec.origin]
        out.update(installed_mb=sum(tree_size(p) for p in places if p) / 1048576, exclusive_deps=0)
except BaseException as e:
    out["error"] = type(e).__name__ + ": " + str(e)
print(json.dumps(out))
"""


def _probe(python: str, script: str, module: str) -> dict:
    try:
        res = subprocess.run([*shlex.split(python), "-c", script, module], capture_output=True, text=True)
    except OSError as e:
        sys.exit(f"cannot run `{python}`: {e}")
    lines = res.stdout.strip().splitlines()
    try:
        out = json.loads(lines[-1])
    except (IndexError, ValueError):
        sys.exit(f"`{python}` gave no measurement (exit {res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}")
    if out["error"]:
        sys.exit(out["error"])
    return out


def measure(metric: str, module: str, python: str) -> float:
    if metric in ("installed_mb", "exclusive_deps"):
        size = _probe(python, _SIZE_PROBE, module)
        return round(size["installed_mb"], 1) if metric == "installed_mb" else size["exclusive_deps"]
    runs = [_probe(python, _IMPORT_PROBE, module) for _ in range(RUNS)]
    if metric == "import_ms":
        return round(min(r["import_ms"] for r in runs), 1)
    if metric == "modules_loaded":
        return min(r["modules_loaded"] for r in runs)
    bare = min(_probe(python, _IMPORT_PROBE, "")["rss_mb"] for _ in range(RUNS))
    return round(max(min(r["rss_mb"] for r in runs) - bare, 0), 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("metric", choices=METRICS)
    ap.add_argument("module", help="the import name to measure")
    ap.add_argument("--python", default=sys.executable,
                    help="command that runs Python where the application's dependencies are installed")
    args = ap.parse_args(argv)
    print(measure(args.metric, args.module, args.python))


if __name__ == "__main__":
    main()
