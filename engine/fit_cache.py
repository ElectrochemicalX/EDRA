"""
fit_cache.py
============
Disk cache for the slow, deterministic fits: pyDRTtools DRT, Kramers-Kronig
scores, Bayesian credible bands, peak deconvolution and equivalent-circuit
fits. Re-running an experiment after changing, say, a figure option then
skips the hundreds of identical fits.

A cached result is reused only when ALL of these are the same as when it was
made:
  * the arguments (spectra compared by their exact numbers),
  * every option in the experiment, drt_ecm, pydrt and eis_randles sections,
  * the source code of the fitting modules,
  * the versions of Python, NumPy, SciPy, pyDRTtools and cvxopt,
  * for fits that draw random numbers from NumPy's global generator, its
    state on entry (and the state on exit is restored on a hit, so the rest
    of the run is identical with and without the cache).
Anything printed and every [degraded] note made by the original call are
replayed on a hit, so logs and the degraded-steps list do not change.

Location: EDRA_CACHE_DIR, else %LOCALAPPDATA%\\EDRA\\fit_cache on
Windows and ~/.cache/edra/fit_cache elsewhere (a cache made before the app
was named EDRA, in CO2Analysis or co2analysis, stays in use). Switch off with the
FIT_CACHE option (drt_ecm section). Oldest entries are removed beyond
FIT_CACHE_MAX_MB.
"""
from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import io
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import diagnostics

VERSION = 1                                    # bump to drop every old entry
SECTIONS = ("experiment", "drt_ecm", "pydrt", "eis_randles")
SKIP_KEYS = {"FIT_CACHE", "FIT_CACHE_MAX_MB"}
CODE_FILES = ("edra_pydrt.py", "edra_eis_drt.py", "edra_electrode_export.py", "edra_oscillation.py",
              "fit_cache.py")
_HERE = Path(__file__).resolve().parent

stats = {"hit": 0, "miss": 0, "skip": 0}
_ENV: str | None = None


def cache_dir() -> Path:
    env = os.environ.get("EDRA_CACHE_DIR") or os.environ.get("CO2_CACHE_DIR")    # the earlier name still works
    if env:
        return Path(env)
    return _default_dir(os.environ.get("LOCALAPPDATA", "") if sys.platform.startswith("win") else "", str(Path.home()))


@functools.lru_cache(maxsize=4)
def _default_dir(local_appdata: str, home: str) -> Path:
    if local_appdata:
        new, old = (Path(local_appdata) / name / "fit_cache" for name in ("EDRA", "CO2Analysis"))
    else:
        new, old = (Path(home) / ".cache" / name / "fit_cache" for name in ("edra", "co2analysis"))
    return old if old.is_dir() and not new.is_dir() else new    # the folder had another name before the app was EDRA


def _setting(name, default):
    try:
        import settings as S
        return getattr(S, name, default)
    except Exception:
        return default


def enabled() -> bool:
    return bool(_setting("FIT_CACHE", True)) and os.environ.get("EDRA_FIT_CACHE", os.environ.get("CO2_FIT_CACHE", "1")) != "0"


# ── hashing ──────────────────────────────────────────────────────────
class _Unhashable(Exception):
    pass


def _feed(h, x) -> None:
    if x is None or isinstance(x, (bool, int, float, complex, str, bytes)):
        h.update(f"{type(x).__name__}:{x!r};".encode())
    elif isinstance(x, np.generic):
        _feed(h, x.item())
    elif isinstance(x, np.ndarray):
        if x.dtype == object:
            h.update(b"objarr[")
            for v in x.ravel():
                _feed(h, v)
            h.update(f"]{x.shape};".encode())
        else:
            a = np.ascontiguousarray(x)
            h.update(f"nd:{a.dtype.str}:{a.shape}:".encode())
            h.update(a.tobytes())
    elif isinstance(x, (list, tuple)):
        h.update(f"{type(x).__name__}[".encode())
        for v in x:
            _feed(h, v)
        h.update(b"];")
    elif isinstance(x, dict):
        h.update(b"dict{")
        for k in sorted(x, key=repr):
            _feed(h, k)
            _feed(h, x[k])
        h.update(b"};")
    else:
        try:
            import pandas as pd
        except Exception:                      # pragma: no cover
            pd = None
        if pd is not None and isinstance(x, (pd.DataFrame, pd.Series)):
            h.update(f"pd:{type(x).__name__}:{list(map(str, getattr(x, 'columns', [x.name])))};".encode())
            _feed(h, x.to_numpy())
            _feed(h, np.asarray(x.index))
        else:
            raise _Unhashable(type(x).__name__)


def _environment() -> str:
    """Settings + code + library versions: the part of the key shared by every call."""
    global _ENV
    if _ENV is None:
        h = hashlib.sha256()
        try:
            import settings as S
            from edra.schema import section_of
            names = sorted(k for k in vars(S) if k.isupper() and k not in SKIP_KEYS
                           and section_of(k) in SECTIONS)
            for k in names:
                h.update(k.encode())
                try:
                    _feed(h, getattr(S, k))
                except _Unhashable:
                    h.update(repr(getattr(S, k)).encode())
        except Exception as e:                 # no settings: key on code + versions only
            h.update(f"no-settings:{e}".encode())
        for f in CODE_FILES:
            p = _HERE / f
            h.update(p.read_bytes() if p.is_file() else f.encode())
        from importlib import metadata as md
        for pkg in ("numpy", "scipy", "pyDRTtools", "cvxopt"):
            try:
                h.update(f"{pkg}={md.version(pkg)};".encode())
            except Exception:
                h.update(f"{pkg}=none;".encode())
        h.update(f"py={sys.version_info[:2]};v={VERSION}".encode())
        _ENV = h.hexdigest()
    return _ENV


def _key(name: str, args, kwargs, rng: bool) -> str:
    h = hashlib.sha256()
    h.update(f"{name};{_environment()};".encode())
    _feed(h, list(args))
    _feed(h, dict(kwargs))
    if rng:
        st = np.random.get_state()
        h.update(st[1].tobytes())
        h.update(f"{st[2]}:{st[3]}:{st[4]}".encode())
    return h.hexdigest()


# ── replay of what the original call printed / noted ─────────────────
class _Tee(io.TextIOBase):
    def __init__(self, other):
        self.other, self.buf = other, io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return self.other.write(s)

    def flush(self):
        self.other.flush()


@contextlib.contextmanager
def _record():
    notes: list[tuple[str, str, str]] = []
    orig = diagnostics.note

    def note(where, what, detail=""):
        notes.append((str(where), str(what), str(detail)))
        orig(where, what, detail)

    tee = _Tee(sys.stdout)
    diagnostics.note = note
    try:
        with contextlib.redirect_stdout(tee):
            yield notes, tee.buf
    finally:
        diagnostics.note = orig


def _replay(entry: dict) -> None:
    for line in entry.get("printed", "").splitlines():
        if "[degraded]" not in line:
            print(line)
    for where, what, detail in entry.get("notes", []):
        diagnostics.note(where, what, detail)


# ── the decorator ────────────────────────────────────────────────────
_wrote = False


def cached(name: str, rng: bool = False, skip=None):
    """Cache the decorated fit on disk (see the module docstring).
    rng=True for fits that draw from NumPy's global random generator.
    skip(*args, **kwargs) -> True computes without the cache (for a call whose
    result depends on hidden state, e.g. pyDRTtools' k-fold call counter)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            global _wrote
            if not enabled() or (skip is not None and skip(*args, **kwargs)):
                stats["skip"] += 1 if enabled() else 0
                return fn(*args, **kwargs)
            try:
                key = _key(name, args, kwargs, rng)
            except _Unhashable:
                stats["skip"] += 1
                return fn(*args, **kwargs)
            path = cache_dir() / key[:2] / f"{key}.pkl"
            if path.is_file():
                try:
                    with open(path, "rb") as fh:
                        entry = pickle.load(fh)
                    stats["hit"] += 1
                    _replay(entry)
                    if rng and entry.get("rng_out") is not None:
                        np.random.set_state(entry["rng_out"])
                    try:
                        os.utime(path)          # recently used: pruned last
                    except OSError:
                        pass
                    return entry["result"]
                except Exception:
                    pass                        # unreadable entry: compute again
            stats["miss"] += 1
            with _record() as (notes, printed):
                result = fn(*args, **kwargs)
            entry = dict(result=result, notes=notes, printed=printed.getvalue(),
                         rng_out=np.random.get_state() if rng else None, made=time.time())
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(path)
                _wrote = True
            except Exception as e:
                diagnostics.note("Fit cache", "could not store a result (it is still used)", e)
            return result
        wrapper.uncached = fn
        wrapper.rng = rng
        wrapper.cache_name = name
        return wrapper
    return deco


def prune(max_mb: float | None = None) -> None:
    """Remove the least recently used entries beyond max_mb."""
    max_mb = float(_setting("FIT_CACHE_MAX_MB", 2000) if max_mb is None else max_mb)
    d = cache_dir()
    if not d.is_dir():
        return
    files = [(p.stat().st_mtime, p.stat().st_size, p) for p in d.glob("*/*.pkl")]
    total = sum(s for _, s, _ in files)
    for _, size, p in sorted(files):
        if total <= max_mb * 1e6:
            break
        try:
            p.unlink()
            total -= size
        except OSError:
            pass


def clear() -> int:
    """Delete every cached fit. Returns the number removed."""
    n = 0
    for p in cache_dir().glob("*/*.pkl"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n


def size_mb() -> float:
    d = cache_dir()
    return sum(p.stat().st_size for p in d.glob("*/*.pkl")) / 1e6 if d.is_dir() else 0.0


@atexit.register
def _report() -> None:
    if stats["hit"] or stats["miss"]:
        print(f"   [cache] fits reused {stats['hit']}, computed {stats['miss']}"
              + (f", not cacheable {stats['skip']}" if stats["skip"] else ""), flush=True)
    if _wrote:
        try:
            prune()
        except Exception:
            pass
