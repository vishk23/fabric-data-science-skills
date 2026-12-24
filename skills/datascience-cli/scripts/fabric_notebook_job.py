#!/usr/bin/env python3
"""Deploy a notebook to Microsoft Fabric and run it as a job through the REST API.

Standard library only. Python 3.10+.

    python fabric_notebook_job.py deploy --workspace <id> --name <notebook> --source <file.py|file.ipynb>
        [--lakehouse-id <id> --lakehouse-name <name>] [--include helper.py ...] [--native on|off]
    python fabric_notebook_job.py run    --workspace <id> --name <notebook> [--param key=value ...] [--wait] [--timeout-min N]
    python fabric_notebook_job.py status --workspace <id> --name <notebook> --job <job id>
    python fabric_notebook_job.py cancel --workspace <id> --name <notebook> --job <job id>

A .py source is split into cells at lines that are exactly ``# %%`` (code),
``# %% [markdown]`` or ``# %% [parameters]`` (code cell tagged ``parameters``).

With --wait, run prints the job id as ``job_id=<id>``, each status change, and, when
the notebook ended with ``notebookutils.notebook.exit(...)``, ``exit_value=<string>``.

Authentication uses ``az account get-access-token``; AZURE_CONFIG_DIR is honoured.
Sign in with ``az login`` yourself first. This script never signs in and never
prints the token.

Run status is not proof of success. A notebook that catches its own errors still
reaches "Completed". Decide success from the notebook's own output: its exit value
or the data it wrote.

Retries: HTTP 429 is retried for every request (honouring Retry-After). HTTP 5xx
and network errors are retried only where repeating the request is safe; creating
a notebook and submitting a job are not repeated, to avoid duplicates. After such
a failure, check the workspace before trying again.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

API = "https://api.fabric.microsoft.com/v1"
RESOURCE = "https://api.fabric.microsoft.com"
TRUSTED_HOST_SUFFIXES = (".fabric.microsoft.com", ".analysis.windows.net")
TERMINAL_STATUSES = ("Completed", "Failed", "Cancelled", "Deduped")
MARKERS = {"# %%": "code", "# %% [markdown]": "markdown", "# %% [parameters]": "parameters"}
NATIVE_KEY = "spark.native.enabled"
MAX_ATTEMPTS = 5
MAX_BACKOFF_S = 60.0
LRO_POLL_S = 4.0
LRO_TIMEOUT_S = 300.0
JOB_POLL_S = 30.0

Response = tuple[int, dict[str, str], Any]


# ---------- pure functions ----------
def make_cell(kind: str, source: str, index: int = 0, tags: list[str] | None = None) -> dict[str, Any]:
    """Return one nbformat 4.5 cell with a deterministic id."""
    lines = source.rstrip("\n").split("\n")
    cell: dict[str, Any] = {
        "cell_type": kind,
        "id": uuid.uuid5(uuid.NAMESPACE_URL, f"{index}:{kind}:{source}").hex[:12],
        "metadata": {"tags": tags} if tags else {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _markdown_line(line: str) -> str:
    if line.startswith("# "):
        return line[2:]
    return line[1:] if line.startswith("#") else line


def py_to_ipynb(text: str) -> dict[str, Any]:
    """Convert ``# %%`` formatted Python source to a Synapse PySpark notebook."""
    blocks: list[tuple[str, list[str]]] = [("code", [])]
    for line in text.splitlines():
        kind = MARKERS.get(line.rstrip())
        if kind:
            blocks.append((kind, []))
        else:
            blocks[-1][1].append(line)
    cells: list[dict[str, Any]] = []
    for kind, lines in blocks:
        if kind == "markdown":
            lines = [_markdown_line(line) for line in lines]
        source = "\n".join(lines).strip("\n")
        if not source.strip():
            continue
        if kind == "parameters":
            cells.append(make_cell("code", source, len(cells), tags=["parameters"]))
        else:
            cells.append(make_cell(kind, source, len(cells)))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Synapse PySpark", "language": "Python", "name": "synapse_pyspark"},
            "kernel_info": {"name": "synapse_pyspark"},
            "language_info": {"name": "python"},
            "microsoft": {"language": "python", "language_group": "synapse_pyspark"},
        },
        "cells": cells,
    }


def cell_source(cell: dict[str, Any]) -> str:
    """Return a cell's source as one string."""
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def merge_configure(nb: dict[str, Any]) -> dict[str, Any]:
    """Enable the native execution engine through ``%%configure``.

    Merges into an existing leading ``%%configure`` code cell, else adds one as
    the first cell. A value already set in the source is kept. Modifies and
    returns ``nb``.
    """
    first_code = next((c for c in nb["cells"] if c["cell_type"] == "code"), None)
    if first_code is not None and cell_source(first_code).lstrip().startswith("%%configure"):
        header, _, body = cell_source(first_code).lstrip().partition("\n")
        try:
            config = json.loads(body) if body.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"the %%configure cell is not valid JSON: {exc}") from exc
        config.setdefault("conf", {}).setdefault(NATIVE_KEY, "true")
        first_code["source"] = make_cell("code", header + "\n" + json.dumps(config, indent=4))["source"]
    else:
        config = {"conf": {NATIVE_KEY: "true"}}
        nb["cells"].insert(0, make_cell("code", "%%configure\n" + json.dumps(config, indent=4)))
    return nb


def set_default_lakehouse(nb: dict[str, Any], workspace: str, lakehouse_id: str, lakehouse_name: str) -> dict[str, Any]:
    """Attach a default lakehouse in the notebook metadata. Modifies and returns ``nb``."""
    nb.setdefault("metadata", {}).setdefault("dependencies", {})["lakehouse"] = {
        "default_lakehouse": lakehouse_id,
        "default_lakehouse_name": lakehouse_name,
        "default_lakehouse_workspace_id": workspace,
        "known_lakehouses": [{"id": lakehouse_id}],
    }
    return nb


def definition_payload(nb: dict[str, Any]) -> dict[str, Any]:
    """Return the item ``definition`` object for a notebook."""
    encoded = base64.b64encode(json.dumps(nb, indent=1).encode()).decode()
    return {
        "format": "ipynb",
        "parts": [{"path": "notebook-content.ipynb", "payload": encoded, "payloadType": "InlineBase64"}],
    }


def parse_params(pairs: list[str]) -> dict[str, str]:
    """Parse ``key=value`` strings."""
    params: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--param must be key=value, got: {pair}")
        params[key] = value
    return params


def run_body(params: dict[str, str]) -> dict[str, Any]:
    """Return the RunNotebook request body."""
    if not params:
        return {}
    typed = {key: {"value": value, "type": "string"} for key, value in params.items()}
    return {"executionData": {"parameters": typed}}


def notebooks_url(workspace: str, notebook_id: str | None = None) -> str:
    url = f"{API}/workspaces/{urllib.parse.quote(workspace, safe='')}/notebooks"
    return f"{url}/{urllib.parse.quote(notebook_id, safe='')}" if notebook_id else url


def jobs_url(workspace: str, item_id: str, job_id: str | None = None) -> str:
    ws, item = (urllib.parse.quote(x, safe="") for x in (workspace, item_id))
    url = f"{API}/workspaces/{ws}/items/{item}/jobs/instances"
    return f"{url}/{urllib.parse.quote(job_id, safe='')}" if job_id else url


def is_terminal(status: str | None) -> bool:
    return status in TERMINAL_STATUSES


def exit_code_for(status: str | None) -> int:
    """0 only for Completed."""
    return 0 if status == "Completed" else 1


def header(headers: dict[str, str], name: str) -> str | None:
    """Case-insensitive header lookup."""
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def retry_after(headers: dict[str, str], default: float, cap: float = 120.0) -> float:
    """Seconds the service asked us to wait before polling (Retry-After), else ``default``."""
    after = header(headers, "Retry-After")
    return min(float(after), cap) if after and after.strip().isdigit() else default


def retry_delay(headers: dict[str, str], attempt: int) -> float:
    """Seconds to wait before retry number ``attempt`` (starting at 1)."""
    after = header(headers, "Retry-After")
    if after and after.strip().isdigit():
        return float(after)
    return min(MAX_BACKOFF_S, 2.0 ** attempt)


def is_trusted_url(url: str) -> bool:
    """True if the bearer token may be sent to ``url``."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    return parts.scheme == "https" and host.endswith(TRUSTED_HOST_SUFFIXES)


# ---------- auth and HTTP ----------
def get_token() -> str:
    """Return a Fabric access token from the Azure CLI."""
    az = shutil.which("az")
    if not az:
        sys.exit("Azure CLI (az) not found. Install it and run `az login`.")
    done = subprocess.run(
        [az, "account", "get-access-token", "--resource", RESOURCE, "--query", "accessToken", "-o", "tsv"],
        capture_output=True, text=True, env=os.environ.copy(),
    )
    if done.returncode != 0 or not done.stdout.strip():
        sys.exit("Could not get a token. Run `az login` yourself, then retry.\n" + done.stderr.strip()[:300])
    return done.stdout.strip()


def _parse_body(raw: str) -> Any:
    if raw.strip().startswith(("{", "[")):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


class _NoUntrustedRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse a redirect to a host the token must not reach (urllib would resend the header)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        if not is_trusted_url(newurl):
            return None            # urllib then raises HTTPError with the 3xx status
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_NoUntrustedRedirect)


def http_request(method: str, url: str, body: dict[str, Any] | None = None) -> Response:
    """Send one request and return (status, headers, parsed body). No retries."""
    if not is_trusted_url(url):
        sys.exit(f"refusing to send a token to an unexpected URL: {url}")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method,
        headers={"Authorization": "Bearer " + get_token(), "Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(request, timeout=120) as reply:
            return reply.status, dict(reply.headers), _parse_body(reply.read().decode())
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), _parse_body(err.read().decode(errors="replace"))


def call(method: str, url: str, body: dict[str, Any] | None = None, *, safe_to_repeat: bool | None = None) -> Response:
    """``http_request`` with retry. GET is assumed safe to repeat unless stated."""
    repeat = method == "GET" if safe_to_repeat is None else safe_to_repeat
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            status, headers, reply = http_request(method, url, body)
        except (urllib.error.URLError, OSError) as err:
            if not repeat or attempt == MAX_ATTEMPTS:
                raise
            print(f"network error ({err}), retrying", file=sys.stderr)
            time.sleep(retry_delay({}, attempt))
            continue
        if status == 401:
            sys.exit("HTTP 401: not authorised. Run `az login` yourself, then retry.")
        if attempt < MAX_ATTEMPTS and (status == 429 or (repeat and status >= 500)):
            time.sleep(retry_delay(headers, attempt))
            continue
        break
    return status, headers, reply


def wait_operation(response: Response, what: str) -> None:
    """Accept 200/201, or follow a 202 long-running operation to its end."""
    status, headers, body = response
    if status in (200, 201):
        return
    if status != 202:
        sys.exit(f"{what} failed: HTTP {status}: {str(body)[:600]}")
    location = header(headers, "Location")
    if not location:
        sys.exit(f"{what}: HTTP 202 without a Location header")
    deadline = time.monotonic() + LRO_TIMEOUT_S
    delay = retry_after(headers, LRO_POLL_S)
    while time.monotonic() < deadline:
        time.sleep(delay)
        status, headers, body = call("GET", location)
        delay = retry_after(headers, LRO_POLL_S)
        if status >= 400:
            sys.exit(f"{what}: polling failed: HTTP {status}: {str(body)[:600]}")
        state = body.get("status") if isinstance(body, dict) else None
        if state == "Succeeded":
            return
        if state == "Failed":
            sys.exit(f"{what} failed: {json.dumps(body)[:600]}")
    sys.exit(f"{what}: operation did not finish in {LRO_TIMEOUT_S:.0f} s")


# ---------- operations ----------
def find_notebook(workspace: str, name: str) -> str | None:
    """Return the id of the notebook with this display name, or None."""
    url: str | None = notebooks_url(workspace)
    while url:
        status, _, body = call("GET", url)
        if status != 200 or not isinstance(body, dict):
            sys.exit(f"cannot list notebooks: HTTP {status}: {str(body)[:300]}")
        for item in body.get("value", []):
            if item.get("displayName") == name:
                return item["id"]
        url = body.get("continuationUri")
    return None


def require_notebook(workspace: str, name: str) -> str:
    notebook_id = find_notebook(workspace, name)
    if not notebook_id:
        sys.exit(f"no notebook named {name!r} in this workspace")
    return notebook_id


def add_includes(nb: dict[str, Any], includes: list[Path]) -> dict[str, Any]:
    """Insert each included .py file as one code cell, in order, before the notebook's own code.

    This is how a notebook uses helper modules (for example time_splits.py) without
    installing a package: the file's definitions are simply run in the session.
    The cells go before the first code cell, or after it when it is a %%configure cell.
    """
    cells = []
    for i, path in enumerate(includes):
        if path.suffix != ".py":
            raise ValueError(f"--include must be a .py file: {path}")
        cells.append(make_cell("code", f"# included: {path.name}\n" + path.read_text(encoding="utf-8"), index=10_000 + i))
    existing = nb.get("cells") or []
    # Insert before the first code cell, or straight after it when it is the %%configure cell,
    # so that a %%configure stays the first code cell of the notebook.
    at = next((i for i, c in enumerate(existing) if c.get("cell_type") == "code"), len(existing))
    if at < len(existing) and cell_source(existing[at]).lstrip().startswith("%%configure"):
        at += 1
    nb["cells"] = existing[:at] + cells + existing[at:]
    return nb


def build_notebook(source: Path, workspace: str, lakehouse_id: str | None, lakehouse_name: str | None,
                   native: bool, includes: list[Path] | None = None) -> dict[str, Any]:
    """Read a .py or .ipynb source and apply the includes, configure and lakehouse settings."""
    if bool(lakehouse_id) != bool(lakehouse_name):
        raise ValueError("--lakehouse-id and --lakehouse-name must be given together")
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".py":
        nb = py_to_ipynb(text)
    elif source.suffix == ".ipynb":
        nb = json.loads(text)
    else:
        raise ValueError(f"--source must be a .py or .ipynb file: {source}")
    if includes:
        add_includes(nb, includes)
    if native:
        merge_configure(nb)
    if lakehouse_id and lakehouse_name:
        set_default_lakehouse(nb, workspace, lakehouse_id, lakehouse_name)
    return nb


def deploy(workspace: str, name: str, nb: dict[str, Any]) -> str:
    """Create the notebook, or replace the definition of the one with this name."""
    definition = definition_payload(nb)
    notebook_id = find_notebook(workspace, name)
    if notebook_id:
        url = notebooks_url(workspace, notebook_id) + "/updateDefinition"
        wait_operation(call("POST", url, {"definition": definition}, safe_to_repeat=True), "update")
        print(f"updated {name} {notebook_id}")
        return notebook_id
    body = {"displayName": name, "definition": definition}
    wait_operation(call("POST", notebooks_url(workspace), body), "create")
    notebook_id = require_notebook(workspace, name)
    print(f"created {name} {notebook_id}")
    return notebook_id


def start_run(workspace: str, item_id: str, params: dict[str, str]) -> tuple[str, float]:
    """Start one notebook run. Return the job instance id and the seconds to wait before the first poll."""
    url = jobs_url(workspace, item_id) + "?jobType=RunNotebook"
    status, headers, body = call("POST", url, run_body(params))
    location = header(headers, "Location") or ""
    job_id = location.rstrip("/").split("/")[-1]
    if status not in (200, 201, 202) or not job_id:
        sys.exit(f"submit refused: HTTP {status}: {str(body)[:600]}")
    return job_id, retry_after(headers, 0.0)


def submit(workspace: str, item_id: str, params: dict[str, str]) -> str:
    """Start one notebook run and return the job instance id."""
    return start_run(workspace, item_id, params)[0]


def job_instance(workspace: str, item_id: str, job_id: str) -> tuple[int, dict[str, Any]]:
    status, _, body = call("GET", jobs_url(workspace, item_id, job_id))
    return status, body if isinstance(body, dict) else {"body": str(body)[:600]}


def exit_value(workspace: str, item_id: str, job_id: str) -> str | None:
    """The string the notebook passed to notebookutils.notebook.exit, or None.

    Read from the notebook-specific job instance API (properties.exitValue), which
    is marked beta. Any failure returns None: callers must not depend on it alone,
    so notebooks should also write their summary to the lakehouse.
    """
    url = f"{notebooks_url(workspace, item_id)}/jobs/execute/instances/{urllib.parse.quote(job_id, safe='')}?beta=true"
    try:
        status, _, body = call("GET", url)
    except (urllib.error.URLError, OSError):
        return None
    if status != 200 or not isinstance(body, dict):
        return None
    value = (body.get("properties") or {}).get("exitValue")
    return value if isinstance(value, str) else None


def wait_job(workspace: str, item_id: str, job_id: str, timeout_min: float, first_delay: float = 0.0) -> int:
    """Poll until a terminal status. Return 0 for Completed, 1 otherwise, 2 on timeout."""
    deadline = time.monotonic() + timeout_min * 60
    last: str | None = None
    if first_delay > 0:
        time.sleep(first_delay)
    while True:
        try:
            status, body = job_instance(workspace, item_id, job_id)
            current = body.get("status") if status == 200 else f"poll error HTTP {status}"
        except (urllib.error.URLError, OSError) as err:
            body, current = {}, f"poll error {err}"
        if current != last:
            print(f"{time.strftime('%H:%M:%S')} {current}", flush=True)
            last = current
        if is_terminal(current):
            if current != "Completed" and body.get("failureReason"):
                print(json.dumps(body["failureReason"])[:600])
            value = exit_value(workspace, item_id, job_id)
            if value is not None:
                print(f"exit_value={value}", flush=True)
            return exit_code_for(current)
        if time.monotonic() >= deadline:
            print(f"timed out after {timeout_min:g} min; the job may still be running (job_id={job_id})")
            return 2
        time.sleep(JOB_POLL_S)


def cancel(workspace: str, item_id: str, job_id: str) -> None:
    status, _, body = call("POST", jobs_url(workspace, item_id, job_id) + "/cancel", safe_to_repeat=True)
    if status not in (200, 202):
        sys.exit(f"cancel failed: HTTP {status}: {str(body)[:300]}")
    print(f"cancel sent for {job_id}")


# ---------- CLI ----------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deploy and run Microsoft Fabric notebooks.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workspace", required=True, help="workspace id")
    common.add_argument("--name", required=True, help="notebook display name")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("deploy", parents=[common], help="create or update a notebook")
    p.add_argument("--source", required=True, type=Path, help=".py or .ipynb file")
    p.add_argument("--lakehouse-id", help="default lakehouse id")
    p.add_argument("--lakehouse-name", help="default lakehouse name")
    p.add_argument("--include", action="append", default=[], type=Path, metavar="FILE.py",
                   help="helper .py file to run as a cell before the notebook's own cells; repeatable")
    p.add_argument("--native", choices=("on", "off"), default="on",
                   help="on: enable the native engine in %%%%configure; off: leave the source as is")

    p = sub.add_parser("run", parents=[common], help="start a notebook run")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="string parameter; repeatable")
    p.add_argument("--wait", action="store_true", help="poll until the run ends")
    p.add_argument("--timeout-min", type=float, default=60.0, help="limit for --wait (default 60)")

    for command in ("status", "cancel"):
        p = sub.add_parser(command, parents=[common], help=f"{command} one job instance")
        p.add_argument("--job", required=True, help="job instance id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "deploy":
            nb = build_notebook(args.source, args.workspace, args.lakehouse_id, args.lakehouse_name,
                                args.native == "on", args.include)
            deploy(args.workspace, args.name, nb)
            return 0
        params = parse_params(args.param) if args.command == "run" else {}
        item_id = require_notebook(args.workspace, args.name)
        if args.command == "run":
            job_id, first_delay = start_run(args.workspace, item_id, params)
            print(f"job_id={job_id}", flush=True)
            return wait_job(args.workspace, item_id, job_id, args.timeout_min, first_delay) if args.wait else 0
        if args.command == "status":
            status, body = job_instance(args.workspace, item_id, args.job)
            print(json.dumps(body, indent=1))
            return 0 if status == 200 else 1
        cancel(args.workspace, item_id, args.job)
        return 0
    except (urllib.error.URLError, OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
