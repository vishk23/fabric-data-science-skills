"""Tests for skills/datascience-cli/scripts/fabric_notebook_job.py. No network and no az."""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills" / "datascience-cli" / "scripts" / "fabric_notebook_job.py"
EXAMPLES = sorted((ROOT / "skills" / "datascience-cli" / "examples").glob("*.py"))

spec = importlib.util.spec_from_file_location("fabric_notebook_job", SCRIPT)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)

API = "https://api.fabric.microsoft.com/v1"
NOTEBOOKS = f"{API}/workspaces/ws/notebooks"
JOBS = f"{API}/workspaces/ws/items/nb1/jobs/instances"
OPERATION = f"{API}/operations/op1"
FOUND = (200, {}, {"value": [{"displayName": "demo", "id": "nb1"}]})
MISSING = (200, {}, {"value": []})


class FakeHttp:
    """Replay queued responses and record the requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, method, url, body=None):
        self.requests.append((method, url, body))
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    seen: list[float] = []
    monkeypatch.setattr(job.time, "sleep", seen.append)
    monkeypatch.setattr(job, "get_token", lambda: pytest.fail("a token was requested in a test"))
    return seen


def fake(monkeypatch, *responses) -> FakeHttp:
    http = FakeHttp(*responses)
    monkeypatch.setattr(job, "http_request", http)
    return http


def sources(nb):
    return [job.cell_source(c) for c in nb["cells"]]


# ---------- pure functions ----------
def test_py_to_ipynb_cells():
    nb = job.py_to_ipynb("# %% [markdown]\n# # Title\n#\n# text\n\n# %% [parameters]\na = 1\n\n# %%\nb = a\n# %%\n")
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code"]
    assert sources(nb) == ["# Title\n\ntext", "a = 1", "b = a"]
    assert nb["cells"][1]["metadata"] == {"tags": ["parameters"]}
    assert len({c["id"] for c in nb["cells"]}) == 3


def test_marker_must_be_the_whole_line():
    assert sources(job.py_to_ipynb("x = 1  # %%\n# %% not a marker\n")) == ["x = 1  # %%\n# %% not a marker"]


def test_configure_added_first():
    nb = job.merge_configure(job.py_to_ipynb("# %%\nx = 1\n"))
    header, _, body = sources(nb)[0].partition("\n")
    assert header == "%%configure"
    assert json.loads(body) == {"conf": {"spark.native.enabled": "true"}}
    assert sources(nb)[1] == "x = 1"


def test_configure_merged_and_explicit_value_kept():
    nb = job.merge_configure(job.py_to_ipynb('# %%\n%%configure\n{"driverCores": 8, "conf": {"a": "b"}}\n# %%\nx = 1\n'))
    config = json.loads(sources(nb)[0].partition("\n")[2])
    assert config == {"driverCores": 8, "conf": {"a": "b", "spark.native.enabled": "true"}}
    assert len(nb["cells"]) == 2
    off = job.py_to_ipynb('# %%\n%%configure\n{"conf": {"spark.native.enabled": "false"}}\n')
    assert '"false"' in sources(job.merge_configure(off))[0]


def test_build_notebook(tmp_path):
    source = tmp_path / "n.py"
    source.write_text("# %%\nx = 1\n")
    nb = job.build_notebook(source, "ws", "lh", "lake", native=False)
    assert sources(nb) == ["x = 1"]
    assert nb["metadata"]["dependencies"]["lakehouse"] == {
        "default_lakehouse": "lh", "default_lakehouse_name": "lake",
        "default_lakehouse_workspace_id": "ws", "known_lakehouses": [{"id": "lh"}]}
    with pytest.raises(ValueError):
        job.build_notebook(source, "ws", "lh", None, native=True)


def test_parameter_payload():
    params = job.parse_params(["run_tag=demo", "expr=a=b"])
    assert job.run_body(params) == {"executionData": {"parameters": {
        "run_tag": {"value": "demo", "type": "string"}, "expr": {"value": "a=b", "type": "string"}}}}
    assert job.run_body({}) == {}
    with pytest.raises(ValueError):
        job.parse_params(["nope"])


def test_urls_and_status():
    assert job.notebooks_url("ws") == NOTEBOOKS
    assert job.jobs_url("ws", "nb1", "j1") == f"{JOBS}/j1"
    assert job.is_terminal("Cancelled") and not job.is_terminal("InProgress")
    assert job.exit_code_for("Completed") == 0 and job.exit_code_for("Deduped") == 1
    assert job.is_trusted_url(OPERATION)
    assert not job.is_trusted_url("https://example.com/v1")
    assert not job.is_trusted_url("http://api.fabric.microsoft.com/v1")


# ---------- flows ----------
def deploy_args(tmp_path):
    source = tmp_path / "n.py"
    source.write_text("# %%\nx = 1\n")
    return ["deploy", "--workspace", "ws", "--name", "demo", "--source", str(source)]


def test_deploy_creates_and_follows_lro(monkeypatch, tmp_path):
    http = fake(monkeypatch, MISSING, (202, {"location": OPERATION}, ""),
                (200, {}, {"status": "Running"}), (200, {}, {"status": "Succeeded"}), FOUND)
    assert job.main(deploy_args(tmp_path)) == 0
    method, url, body = http.requests[1]
    assert (method, url, body["displayName"]) == ("POST", NOTEBOOKS, "demo")
    part = body["definition"]["parts"][0]
    assert body["definition"]["format"] == "ipynb"
    assert (part["path"], part["payloadType"]) == ("notebook-content.ipynb", "InlineBase64")
    assert json.loads(base64.b64decode(part["payload"]))["cells"][0]["source"][0] == "%%configure\n"
    assert [r[1] for r in http.requests[2:4]] == [OPERATION, OPERATION]


def test_deploy_updates_existing(monkeypatch, tmp_path):
    http = fake(monkeypatch, FOUND, (200, {}, ""))
    assert job.main(deploy_args(tmp_path)) == 0
    assert http.requests[1][1] == f"{NOTEBOOKS}/nb1/updateDefinition"
    assert list(http.requests[1][2]) == ["definition"]


def test_deploy_lro_failure_exits(monkeypatch, tmp_path):
    fake(monkeypatch, FOUND, (202, {"Location": OPERATION}, ""), (200, {}, {"status": "Failed"}))
    with pytest.raises(SystemExit) as err:
        job.main(deploy_args(tmp_path))
    assert "update failed" in str(err.value)


def test_notebook_list_is_paged(monkeypatch):
    http = fake(monkeypatch, (200, {}, {"value": [], "continuationUri": f"{NOTEBOOKS}?page=2"}), FOUND)
    assert job.find_notebook("ws", "demo") == "nb1"
    assert len(http.requests) == 2


def test_429_honours_retry_after(monkeypatch, sleeps):
    fake(monkeypatch, (429, {"Retry-After": "7"}, ""), (503, {}, ""), FOUND)
    assert job.find_notebook("ws", "demo") == "nb1"
    assert sleeps == [7.0, 4.0]


def test_submit_is_not_repeated_on_5xx(monkeypatch):
    http = fake(monkeypatch, (503, {}, "busy"))
    with pytest.raises(SystemExit):
        job.submit("ws", "nb1", {})
    assert len(http.requests) == 1


def test_401_says_to_log_in(monkeypatch):
    fake(monkeypatch, (401, {}, ""))
    with pytest.raises(SystemExit) as err:
        job.find_notebook("ws", "demo")
    assert "az login" in str(err.value)


RUN = ["run", "--workspace", "ws", "--name", "demo", "--param", "run_tag=t1", "--wait"]
ACCEPTED = (202, {"Location": f"{JOBS}/j1"}, "")


@pytest.mark.parametrize("final,code", [("Completed", 0), ("Failed", 1), ("Cancelled", 1)])
def test_run_and_wait(monkeypatch, capsys, final, code):
    http = fake(monkeypatch, FOUND, ACCEPTED, (200, {}, {"status": "InProgress"}), (200, {}, {"status": final}),
                (200, {}, {"properties": {"exitValue": '{"rows": 3}'}}))
    assert job.main(RUN) == code
    lines = capsys.readouterr().out.splitlines()
    assert "job_id=j1" in lines
    assert 'exit_value={"rows": 3}' in lines
    assert http.requests[4][1].endswith("/notebooks/nb1/jobs/execute/instances/j1?beta=true")
    method, url, body = http.requests[1]
    assert (method, url) == ("POST", f"{JOBS}?jobType=RunNotebook")
    assert body == {"executionData": {"parameters": {"run_tag": {"value": "t1", "type": "string"}}}}
    assert http.requests[2][1] == f"{JOBS}/j1"


def test_wait_times_out(monkeypatch):
    fake(monkeypatch, (200, {}, {"status": "InProgress"}))
    assert job.wait_job("ws", "nb1", "j1", timeout_min=0) == 2


def test_status_and_cancel(monkeypatch):
    base = ["--workspace", "ws", "--name", "demo", "--job", "j1"]
    http = fake(monkeypatch, FOUND, (200, {}, {"status": "Completed"}), FOUND, (202, {}, ""))
    assert job.main(["status", *base]) == 0
    assert job.main(["cancel", *base]) == 0
    assert http.requests[-1][:2] == ("POST", f"{JOBS}/j1/cancel")


def test_both_examples_are_found():
    assert [p.name for p in EXAMPLES] == ["synthetic_automl_forward_split.py", "synthetic_churn_e2e.py"]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_example_converts_and_compiles(example):
    nb = job.merge_configure(job.py_to_ipynb(example.read_text()))
    assert sum("parameters" in c["metadata"].get("tags", []) for c in nb["cells"]) == 1
    code = [job.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code"]
    for index, source in enumerate(code):
        if not source.startswith("%%"):
            compile(source, f"cell{index}", "exec")
    assert "notebookutils.notebook.exit" in code[-1]


def test_exit_value_is_none_when_unavailable(monkeypatch):
    fake(monkeypatch, (404, {}, {"errorCode": "NotFound"}))
    assert job.exit_value("ws", "nb1", "j1") is None
    fake(monkeypatch, (200, {}, {"properties": {}}))
    assert job.exit_value("ws", "nb1", "j1") is None


def test_includes_come_after_configure_and_before_the_notebook(tmp_path):
    source = tmp_path / "nb.py"; source.write_text("# %%\nx = helper()\n")
    helper = tmp_path / "helper.py"; helper.write_text("def helper():\n    return 1\n")
    nb = job.build_notebook(source, "ws", None, None, native=True, includes=[helper])
    texts = [job.cell_source(c) for c in nb["cells"]]
    assert texts[0].startswith("%%configure")
    assert "def helper()" in texts[1] and texts[1].startswith("# included: helper.py")
    assert texts[2].strip() == "x = helper()"
    with pytest.raises(ValueError):
        job.build_notebook(source, "ws", None, None, native=True, includes=[tmp_path / "x.txt"])


def test_include_goes_after_a_configure_cell_that_follows_markdown(tmp_path):
    source = tmp_path / "nb.py"
    source.write_text('# %% [markdown]\n# Title\n# %%\n%%configure\n{"conf": {"a": "b"}}\n# %%\nx = helper()\n')
    helper = tmp_path / "helper.py"; helper.write_text("def helper():\n    return 1\n")
    nb = job.build_notebook(source, "ws", None, None, native=True, includes=[helper])
    code = [job.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert code[0].startswith("%%configure") and sum(c.startswith("%%configure") for c in code) == 1
    assert code[1].startswith("# included: helper.py")
    assert code[2].strip() == "x = helper()"


def test_redirect_to_another_host_is_refused():
    handler = job._NoUntrustedRedirect()
    request = job.urllib.request.Request("https://api.fabric.microsoft.com/v1/x", headers={"Authorization": "Bearer t"})
    assert handler.redirect_request(request, None, 302, "Found", {}, "https://example.com/steal") is None
    again = handler.redirect_request(request, None, 302, "Found", {}, "https://api.fabric.microsoft.com/v1/y")
    assert again is not None and again.full_url.endswith("/v1/y")


def test_retry_after_sets_the_first_poll_delay(monkeypatch, sleeps):
    accepted = (202, {"Location": f"{JOBS}/j1", "Retry-After": "7"}, "")
    fake(monkeypatch, FOUND, accepted, (200, {}, {"status": "Completed"}), (200, {}, {"properties": {}}))
    assert job.main(RUN) == 0
    assert sleeps[0] == 7.0
    assert job.retry_after({"retry-after": "500"}, 4.0) == 120.0
    assert job.retry_after({}, 4.0) == 4.0
