"""A problem report for whoever maintains the app.

The report is one small zip file with what is needed to understand a problem
and nothing that was measured:

    report.txt             what the person wrote, the app version, the computer
                           and package versions, the experiment folder with the
                           files the data check found and its warnings, and the
                           run that was open
    settings_changed.yaml  the options that differ from the defaults
    run/log.txt            the log of the run that was open (its end, if long)
    run/run_info.json      versions and inputs recorded with that run
    run/settings_used.yaml the settings of that run

It holds folder and file names (they often say what went wrong) and no data
files. The home folder of the person's account is written as ~ everywhere in
it, because a report is usually posted in public.

Where a report goes is set in config/app.yaml:

    repository      the page of the app on GitHub. The app opens a new issue
                    there with the description filled in.
    support_email   for a group that looks after its own copy: the app offers
                    an email addressed to that person.

Neither a web page nor an email program can be handed an attachment, so the
file is saved first and attached by the person.
"""
from __future__ import annotations

import io
import json
import platform
import re
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import yaml

from . import FULL_NAME, NAME, __version__, config, runner

APP_FILE = config.PROJECT_ROOT / "config" / "app.yaml"
LOG_TAIL_BYTES = 400_000          # a long log is cut to its end, where the failure is
ISSUE_BODY_CHARS = 1500           # of the description, in a link (a browser takes about 2000 characters)
_EMAIL = re.compile(r"^[^@\s<>,;]+@[^@\s<>,;]+\.[^@\s<>,;]+$")
_REPOSITORY = re.compile(r"^https://[A-Za-z0-9.-]+/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _app_file() -> dict:
    try:
        d = yaml.safe_load(APP_FILE.read_text(encoding="utf-8")) if APP_FILE.is_file() else {}
    except (OSError, yaml.YAMLError):
        d = {}
    return d if isinstance(d, dict) else {}


def support() -> dict:
    """Who gets problem reports by email: {"email": ..., "name": ...}, empty
    strings when config/app.yaml does not say (or the address is not an email
    address)."""
    d = _app_file()
    email = str(d.get("support_email") or "").strip()
    return {"email": email if _EMAIL.match(email) else "", "name": str(d.get("support_name") or "").strip()}


def repository() -> str:
    """The page of the app on GitHub (https://github.com/<owner>/<name>), as
    config/app.yaml gives it; "" when it gives none or something else."""
    url = str(_app_file().get("repository") or "").strip().rstrip("/")
    url = url[:-4] if url.endswith(".git") else url
    return url if _REPOSITORY.match(url) else ""


def _home_forms() -> list[str]:
    """The home folder as it can be written in a text: with the separators of
    this system, with forward slashes, and with doubled backslashes (JSON)."""
    home = str(Path.home())
    forms = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    return sorted((f for f in forms if len(f.strip("\\/")) > 2), key=len, reverse=True)   # never "/" or "C:\"


def private(s: str) -> str:
    """`s` with the home folder of this account written as ~. A path under it
    (Documents, Desktop, OneDrive) carries the name of the account, which is
    often the name of a person, and a report is usually posted in public."""
    for form in _home_forms():
        s = re.sub(re.escape(form) + r"(?=$|[\\/\s\"'<>|:;,)\]}])", "~", s, flags=re.IGNORECASE | re.MULTILINE)
    return s


def _private_bytes(raw: bytes) -> bytes:
    return private(raw.decode("utf-8", errors="replace")).encode("utf-8")


def _private_yaml(raw: bytes) -> bytes:
    """A settings file with the home folder written as ~ in its values. The
    file is read and written again, because YAML may have broken a long path
    over two lines, where it cannot be found as text."""
    try:
        d = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(d, dict):
            raise ValueError("not a settings file")
        return yaml.safe_dump(_private_values(d), sort_keys=False, allow_unicode=True, width=10_000).encode("utf-8")
    except (UnicodeDecodeError, yaml.YAMLError, ValueError):
        return _private_bytes(raw)


def _private_values(obj):
    """The same for the texts inside nested settings (before they are written
    as YAML, which breaks a long path with spaces over two lines)."""
    if isinstance(obj, dict):
        return {k: _private_values(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_private_values(v) for v in obj]
    return private(obj) if isinstance(obj, str) else obj


def file_name(when: datetime | None = None) -> str:
    return f"EDRA_problem_report_{(when or datetime.now()):%Y-%m-%d_%H%M}.zip"


def _data_check(report) -> list[str]:
    if report is None:
        return ["(the data check could not be made)"]
    out = [f"folder: {report.folder}", f"cell: {report.procedure or '-'}"]
    for s in report.sources.values():
        name = s.path.name if s.path else f"{len(s.files)} file(s)" if s.files else "not found"
        span = f"{s.start:%Y-%m-%d %H:%M} to {s.end:%Y-%m-%d %H:%M}" if s.start and s.end else ""
        out.append(f"  {s.label}: {name}  {span}  {s.error or s.note}".rstrip())
    out += [f"  error: {e}" for e in report.errors] + [f"  warning: {w}" for w in report.warnings]
    return out


def text(description: str, values: dict, run_dir: Path | None, report, page: str = "",
         when: datetime | None = None) -> str:
    """report.txt"""
    when = when or datetime.now()
    lines = [f"{NAME} ({FULL_NAME}): problem report", f"written: {when:%Y-%m-%d %H:%M}", "",
             "WHAT HAPPENED", (description or "").strip() or "(nothing written)", "",
             "APP", f"version: {__version__}", f"code: {runner._git('rev-parse', '--short', 'HEAD') or 'not a git copy'}",
             f"page open: {page or '-'}", "",
             "COMPUTER", f"system: {platform.platform()}",
             "packages: " + ", ".join(f"{k} {v}" for k, v in runner._versions().items()), "",
             "EXPERIMENT"] + _data_check(report) + ["", "SETTINGS",
             f"{len(config.diff(values, config.load()))} option(s) differ from the defaults "
             "(settings_changed.yaml, which also has the file locations)", "",
             "RUN THAT WAS OPEN"]
    if run_dir is None or not Path(run_dir).is_dir():
        lines.append("none")
    else:
        run_dir = Path(run_dir)
        lines.append(str(run_dir))
        log = run_dir / "log.txt"
        if log.is_file():
            noted = runner.degraded_steps(log.read_text(encoding="utf-8", errors="replace").splitlines())
            lines += [f"steps that did not run as intended: {len(noted)}"] + [f"  {d}" for d in noted[:40]]
        else:
            lines.append("(it has no log.txt)")
    return private("\n".join(lines) + "\n")


def build(description: str, values: dict, run_dir: Path | None = None, report=None, page: str = "",
          when: datetime | None = None) -> bytes:
    """The report as the bytes of a zip file."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.txt", text(description, values, run_dir, report, page, when))
        z.writestr("settings_changed.yaml",
                   yaml.safe_dump(_private_values(config.nest(config.changed_from_defaults(values))),
                                  sort_keys=False, allow_unicode=True, width=10_000)
                   or "# no option differs from the defaults\n")
        if run_dir is not None and Path(run_dir).is_dir():
            run_dir = Path(run_dir)
            log = run_dir / "log.txt"
            if log.is_file():
                raw = log.read_bytes()
                if len(raw) > LOG_TAIL_BYTES:
                    raw = (f"[the first {len(raw) - LOG_TAIL_BYTES} bytes of this log are left out]\n".encode()
                           + raw[-LOG_TAIL_BYTES:])
                z.writestr("run/log.txt", _private_bytes(raw))
            if (run_dir / "run_info.json").is_file():
                z.writestr("run/run_info.json", _private_bytes((run_dir / "run_info.json").read_bytes()))
            if (run_dir / "settings_used.yaml").is_file():
                z.writestr("run/settings_used.yaml", _private_yaml((run_dir / "settings_used.yaml").read_bytes()))
    return buf.getvalue()


def contents(data: bytes) -> list[tuple[str, int]]:
    """(name, size) of what a report holds, for showing it before it is sent."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return [(i.filename, i.file_size) for i in z.infolist()]


def _subject(description: str) -> str:
    first = next((ln.strip() for ln in (description or "").splitlines() if ln.strip()), "")
    return first[:70] if first else "problem report"


def issue_link(repository_url: str, description: str, attachment: str) -> str:
    """A link that opens a new issue on the GitHub page of the app, with a
    title and the description filled in and a reminder to attach the file.
    Nothing is sent until the person presses "Create" there."""
    body = private((description or "").strip())[:ISSUE_BODY_CHARS] or "(describe the problem here)"
    body += f"\n\n**Report file:** drag the file you saved ({attachment}) into this box to attach it.\n\n" \
            f"{NAME} {__version__}, {platform.system()} {platform.release()}"
    return f"{repository_url}/issues/new?title={quote(private(_subject(description)))}&body={quote(body)}"


def mailto(address: str, description: str, attachment: str) -> str:
    """A link that opens the person's email program with the address, a
    subject and the description filled in, and a reminder to attach the file."""
    subject = f"{NAME}: " + _subject(description)
    body = ((description or "").strip() or "(describe the problem here)") + "\n\n" \
        f"Please attach the report file you saved: {attachment}\n\n" \
        f"{NAME} version {__version__}, {platform.system()} {platform.release()}"
    # the @ of the address stays as it is: not every email program decodes %40 there
    return f"mailto:{quote(address, safe='@')}?subject={quote(subject)}&body={quote(body[:1500])}"
