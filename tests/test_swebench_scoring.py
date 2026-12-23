"""Regression tests. No external model, network, Docker or dataset required."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmark.swebench.swebench_executor import (
    END_TEST_OUTPUT,
    START_TEST_OUTPUT,
    SWEBenchExecutor,
    _prepare_eval_lines,
    get_eval_tests_report,
    make_eval_script,
)


def wrap(body, status=None):
    text = f"{START_TEST_OUTPUT}\n{body}\n{END_TEST_OUTPUT}\n"
    if status is not None:
        text += f">>>>> Test Exit Code: {status}\n"
    return text


@pytest.mark.parametrize(
    "repo,version,files,expected",
    [
        (
            "pytest-dev/pytest",
            "5.4",
            ["testing/test_setuponly.py"],
            "pytest -rA testing/test_setuponly.py",
        ),
        ("psf/requests", "2.0", ["test_requests.py"], "pytest -rA test_requests.py"),
        (
            "django/django",
            "3.0",
            ["tests/checks/test_models.py"],
            "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 checks.test_models",
        ),
        (
            "sphinx-doc/sphinx",
            "5.0",
            ["tests/index.rst", "tests/links.txt", "tests/test_build.py"],
            "tox --current-env -epy39 -v -- tests/index.rst tests/test_build.py",
        ),
        (
            "astropy/astropy",
            "1.3",
            ["a.py"],
            "pytest -rA -vv -o console_output_style=classic --tb=no a.py",
        ),
        ("astropy/astropy", "5.2", ["a.py"], "pytest -rA a.py"),
        (
            "sympy/sympy",
            "1.7",
            ["test.py"],
            "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose test.py",
        ),
    ],
)
def test_old_dataset_without_eval_script_uses_compatible_test_command(repo, version, files, expected):
    patch = "".join(f"diff --git a/{path} b/{path}\n" for path in files)
    script = make_eval_script(repo, "base", patch, version=version)
    assert script.split(START_TEST_OUTPUT + "'", 1)[1].strip().splitlines()[0] == expected


def report(text, *, repo="scikit-learn/scikit-learn", repair="a.py::target", regression="b.py::works"):
    return get_eval_tests_report(text, repo, [repair], [regression])


def test_real_pytest_summary_is_not_a_blanket_pass(tmp_path):
    (tmp_path / "a.py").write_text(
        "def test_required_repair():\n    assert 1 == 2\ndef test_works():\n    assert 1 == 1\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "a.py",
            "--no-header",
            "-rA",
            "--tb=no",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PY_COLORS": "0",
            "PYTEST_ADDOPTS": "",
        },
    )
    assert proc.returncode == 1 and "1 failed, 1 passed" in proc.stdout
    r = report(wrap(proc.stdout, 1), repair="a.py::test_required_repair", regression="a.py::test_works")
    assert r["FAIL_TO_PASS"]["failure"] == ["a.py::test_required_repair"]
    assert r["PASS_TO_PASS"]["success"] == ["a.py::test_works"]


@pytest.mark.parametrize(
    "body",
    [
        "11 passed, 1 failed",
        "OK",
        "0 passed",
        "",
        "PASSED wrong.py::target\nPASSED b.py::works\n2 passed",
        "PASSED a.py::target_longer\nPASSED b.py::works\n2 passed",
        "SKIPPED a.py::target\nPASSED b.py::works",
        "ERROR a.py::target\nPASSED b.py::works",
    ],
)
def test_unseen_ambiguous_or_nonpassing_repair_fails(body):
    assert report(wrap(body))["FAIL_TO_PASS"]["failure"] == ["a.py::target"]


def test_unseen_regression_is_not_presumed_to_pass():
    r = report(wrap("PASSED a.py::target\n1 passed"))
    assert r["FAIL_TO_PASS"]["success"]
    assert r["PASS_TO_PASS"]["failure"] == ["b.py::works"]


GOOD = "PASSED a.py::target\nPASSED b.py::works"


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        START_TEST_OUTPUT + GOOD,
        END_TEST_OUTPUT + GOOD + START_TEST_OUTPUT,
        wrap(GOOD) + wrap(GOOD),
        GOOD + wrap("1 passed"),
        wrap(GOOD, 2),
        ">>>>> Patch Apply Failed\n" + wrap(GOOD),
        wrap(GOOD) + "\n>>>>> Tests Timed Out",
    ],
)
def test_bad_or_incomplete_execution_is_never_success(text):
    result = report(text)
    assert result["error"]
    assert not result["FAIL_TO_PASS"]["success"]


def test_sympy_verbose_output_and_regression():
    r = report(
        wrap("test_identity E\ntest_other ok\n11 passed, 1 exceptions", 1),
        repo="sympy/sympy",
        repair="test_identity",
        regression="test_other",
    )
    assert r["FAIL_TO_PASS"]["failure"] == ["test_identity"]
    assert r["PASS_TO_PASS"]["success"] == ["test_other"]
    r = report(
        wrap("test_identity ok\ntest_other F", 1),
        repo="sympy/sympy",
        repair="test_identity",
        regression="test_other",
    )
    assert r["FAIL_TO_PASS"]["success"] and r["PASS_TO_PASS"]["failure"]


def test_django_names_and_missing_failure():
    r = report(
        wrap("test_fix (pkg.A) ... ok\ntest_works (pkg.B) ... ok\nOK"),
        repo="django/django",
        repair="test_fix (pkg.A)",
        regression="test_works (pkg.B)",
    )
    assert r["FAIL_TO_PASS"]["success"] and r["PASS_TO_PASS"]["success"]
    r = report(
        wrap("test_fix (pkg.C) ... ok\ntest_works (pkg.B) ... ok\nOK"),
        repo="django/django",
        repair="test_fix (pkg.A)",
        regression="test_works (pkg.B)",
    )
    assert r["FAIL_TO_PASS"]["failure"]


def test_unsupported_or_missing_targets():
    assert report(wrap(GOOD), repo="unknown/project")["error"]
    assert get_eval_tests_report(wrap(GOOD), "pytest-dev/pytest", [], [])["error"]
    assert get_eval_tests_report(wrap(GOOD), "pytest-dev/pytest", ["a.py::target"], None)["error"]


@pytest.mark.parametrize("exit_code,expected", [(0, 1.0), (-1, 0.0), (2, 0.0)])
def test_real_executor_exit_status_and_saved_report(tmp_path, exit_code, expected):
    instance = SimpleNamespace(
        repo="scikit-learn/scikit-learn",
        instance_id="sample",
        version="1",
        base_commit="abc",
        test_patch="diff --git a/a.py b/a.py\n",
        eval_script=None,
        log_parser=None,
        FAIL_TO_PASS=["a.py::target"],
        PASS_TO_PASS=["b.py::works"],
    )
    executor = SWEBenchExecutor(instance, tmp_path)
    executor.container_id = "offline"
    executor._repo_path = "/testbed"
    executor.execute_command = AsyncMock(side_effect=[("", 0), (wrap(GOOD, 0), exit_code)])
    reward, result = asyncio.run(executor.run_tests())
    assert reward == result["reward"] == expected
    assert json.loads((tmp_path / "test_results.json").read_text()) == result
    assert "SWEBENCH_TEST_EXIT_CODE=$?" in (tmp_path / "eval.sh").read_text()
    assert "Patch Apply Failed" in (tmp_path / "eval.sh").read_text()


def test_failed_eval_setup_does_not_run_stale_script(tmp_path):
    instance = SimpleNamespace(
        repo="scikit-learn/scikit-learn",
        instance_id="demo",
        base_commit="abc",
        version="1",
        eval_script="echo hi",
        log_parser=None,
        FAIL_TO_PASS=[],
        PASS_TO_PASS=[],
    )
    executor = SWEBenchExecutor(instance, tmp_path)
    executor.container_id = "offline"
    executor.execute_command = AsyncMock(return_value=("could not write", 1))
    reward, detail = asyncio.run(executor.run_tests())
    assert reward == 0 and detail["error"] and executor.execute_command.await_count == 1


@pytest.mark.parametrize("reward", [1.0, 0.0])
def test_forced_submit_uses_executor_tuple(monkeypatch, reward):
    from aorchestra.runners import swebench_runner as runner
    from benchmark.common.env import BasicInfo

    llm = SimpleNamespace(get_usage_summary=dict)
    agent = SimpleNamespace(
        reset=lambda info: None,
        llm=llm,
        step=AsyncMock(return_value=({"action": "delegate_task", "result": {}}, "")),
    )
    monkeypatch.setattr(runner, "MainAgent", lambda **kw: agent)
    monkeypatch.setattr(runner, "DelegateTaskTool", lambda **kw: None)
    monkeypatch.setattr(runner, "SubmitTool", lambda **kw: None)
    monkeypatch.setattr(runner, "create_llm_instance", lambda cfg: llm)
    monkeypatch.setattr(runner.LLMsConfig, "default", staticmethod(lambda: {"test-model": {}}))
    env = SimpleNamespace(
        get_basic_info=lambda: BasicInfo(env_id="id", action_space="", instruction="test", max_steps=1),
        _container_started=True,
        _executor=SimpleNamespace(run_tests=AsyncMock(return_value=(reward, {"reward": reward}))),
        close=AsyncMock(),
    )
    obj = runner.SWEBenchRunner(main_model="test-model", sub_models=["test-model"], max_attempts=1)
    result = asyncio.run(obj.run(None, env))
    env._executor.run_tests.assert_awaited_once()
    assert result.done and result.total_reward == reward


@pytest.mark.parametrize("error", [asyncio.CancelledError(), RuntimeError("incomplete")])
def test_orchestrator_does_not_turn_cancellation_or_error_into_a_score(monkeypatch, error, tmp_path):
    from aorchestra.runners import swebench_runner as runner
    from benchmark.common.env import BasicInfo

    llm = SimpleNamespace(get_usage_summary=dict)
    agent = SimpleNamespace(reset=lambda info: None, llm=llm, step=AsyncMock(side_effect=error))
    monkeypatch.setattr(runner, "MainAgent", lambda **kw: agent)
    monkeypatch.setattr(runner, "DelegateTaskTool", lambda **kw: None)
    monkeypatch.setattr(runner, "SubmitTool", lambda **kw: None)
    monkeypatch.setattr(runner, "create_llm_instance", lambda cfg: llm)
    monkeypatch.setattr(runner.LLMsConfig, "default", staticmethod(lambda: {"test-model": {}}))
    env = SimpleNamespace(
        get_basic_info=lambda: BasicInfo(env_id="id", action_space="", instruction="test", max_steps=1),
        close=AsyncMock(),
    )
    obj = runner.SWEBenchRunner(main_model="test-model", sub_models=["test-model"], max_attempts=1)
    obj.csv_summary_path = tmp_path / "summary.csv"
    with pytest.raises(type(error)) as caught:
        asyncio.run(obj.run(None, env))
    assert not obj.csv_summary_path.exists()
    assert caught.value is error
    env.close.assert_awaited_once()


def test_regression_skip_and_xfail_follow_pinned_harness():
    r = report(wrap("XFAIL a.py::target\nSKIPPED b.py::works"))
    assert r["FAIL_TO_PASS"]["success"] == ["a.py::target"]
    assert r["PASS_TO_PASS"]["success"] == ["b.py::works"]


def test_only_the_declared_targets_determine_resolution():
    r = report(wrap(GOOD + "\nFAILED c.py::unrelated", 1))
    assert r["FAIL_TO_PASS"]["success"] and r["PASS_TO_PASS"]["success"]


def test_ambiguous_parameter_prefix_with_mixed_outcomes():
    body = "PASSED a.py::target[1/a]\nFAILED a.py::target[1/b]\nPASSED b.py::works"
    r = report(wrap(body, 1), repair="a.py::target[1")
    assert r["FAIL_TO_PASS"]["failure"] == ["a.py::target[1"]


def test_explicit_parser_metadata_must_match_repository():
    result = get_eval_tests_report(
        wrap(GOOD),
        "django/django",
        ["a.py::target"],
        ["b.py::works"],
        log_parser="parse_log_scikit",
    )
    assert result["error"]


def test_dataset_roundtrip():
    from benchmark.swebench.data_loader import SWEBenchInstance

    sample = {
        "instance_id": "repo-1",
        "repo": "django/django",
        "base_commit": "abc",
        "problem_statement": "fix",
        "FAIL_TO_PASS": '["a"]',
        "PASS_TO_PASS": ["b"],
        "log_parser": "parse_log_django",
        "eval_script": "run",
    }
    item = SWEBenchInstance.from_dict(sample)
    assert item.eval_script == "run" and item.log_parser == "parse_log_django"
    assert item.FAIL_TO_PASS == ["a"] and item.PASS_TO_PASS == ["b"]


@pytest.mark.parametrize("bad_patch", [True, False])
def test_actual_shell_guard_aborts_before_tests_on_patch_error(tmp_path, bad_patch):
    # A failing git apply must never be masked by the final checkout or test summary.
    if not all(shutil.which(cmd) for cmd in ("bash", "git")):
        pytest.skip("needs bash and git")
    (tmp_path / "demo").write_text("old\n")
    patch = (
        "bogus"
        if bad_patch
        else "diff --git a/demo b/demo\n--- a/demo\n+++ b/demo\n@@ -1 +1 @@\n-old\n+new"
    )
    script = (
        "git apply -v - <<'EOF_114329324912'\n"
        + patch
        + "\nEOF_114329324912\n"
        + f": '{START_TEST_OUTPUT}'\nprintf 'PASSED a.py::target\\nPASSED b.py::works\\n'\n"
        + f": '{END_TEST_OUTPUT}'\ntrue\n"
    )
    inst = SimpleNamespace(
        repo="scikit-learn/scikit-learn",
        instance_id="check",
        base_commit="abc",
        version="1",
        eval_script=script,
        log_parser=None,
        FAIL_TO_PASS=["a.py::target"],
        PASS_TO_PASS=["b.py::works"],
    )
    executor = SWEBenchExecutor(inst, tmp_path)
    executor.container_id = "offline"

    async def run(command, **kwargs):
        if command.startswith("cat >"):
            return "", 0
        proc = await asyncio.to_thread(
            subprocess.run,
            ["bash", "eval.sh"],
            check=False,
            cwd=tmp_path,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return proc.stdout, proc.returncode

    executor.execute_command = run
    reward, detail = asyncio.run(executor.run_tests())
    assert reward == float(not bad_patch)
    assert ("error" in detail) == bad_patch
    assert (START_TEST_OUTPUT in (tmp_path / "test_output.txt").read_text()) != bad_patch


@pytest.mark.parametrize("failed_step", [1, 2, 3])
def test_setup_stops_immediately_instead_of_grading_a_different_checkout(tmp_path, failed_step):
    executor = SWEBenchExecutor(SimpleNamespace(base_commit="abc"), tmp_path)
    executor.container_id = "offline"
    executor.execute_command = AsyncMock(side_effect=[("", 0)] * (failed_step - 1) + [("bad tree", 1)])
    with pytest.raises(RuntimeError, match="Repository setup failed"):
        asyncio.run(executor._setup_repo())
    assert executor.execute_command.await_count == failed_step


@pytest.mark.parametrize("repo,expected", [("sphinx-doc/sphinx", True), ("django/django", False)])
def test_sphinx_prints_named_successes_after_checkout(repo, expected):
    script = (
        f": '{START_TEST_OUTPUT}'\n"
        "tox --current-env -epy39 -v -- tests/test_util_inspect.py\n"
        f": '{END_TEST_OUTPUT}'\n"
    )
    instance = SimpleNamespace(repo=repo, base_commit="abc")
    result = _prepare_eval_lines(script, instance)
    assert "tox --current-env -epy39 -v -- tests/test_util_inspect.py" in result
    assert ('export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -rA"' in result) == expected


@pytest.mark.parametrize("before_tests", [True, False])
def test_failed_checkout_cannot_be_hidden_by_later_success(tmp_path, before_tests):
    if not all(shutil.which(cmd) for cmd in ("bash", "git")):
        pytest.skip("needs bash and git")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    tree = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
    checkout = f"git checkout {tree} -- missing.py\n"
    tests = f": '{START_TEST_OUTPUT}'\necho ran_tests\n: '{END_TEST_OUTPUT}'\n"
    script = (checkout + tests if before_tests else tests + checkout) + "true\n"
    instance = SimpleNamespace(repo="django/django", base_commit=tree, test_patch="")
    lines = _prepare_eval_lines(script, instance)
    proc = subprocess.run(
        ["bash"],
        check=False,
        input="\n".join(lines) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0
    assert ">>>>> Reset Failed" in proc.stdout
    assert ("ran_tests" in proc.stdout) == (not before_tests)
    assert report(wrap(GOOD) + proc.stdout)["error"]


@pytest.mark.parametrize("collision,separator", [(False, ""), (False, "-- "), (True, "")])
def test_added_test_file_does_not_disable_existing_checkout(tmp_path, collision, separator):
    if not all(shutil.which(cmd) for cmd in ("bash", "git")):
        pytest.skip("needs bash and git")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    existing = tmp_path / "old.py"
    added = tmp_path / "new.py"
    other = tmp_path / "candidate.py"
    existing.write_text("base\n")
    subprocess.run(["git", "add", "old.py"], cwd=tmp_path, check=True)
    tree = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
    existing.write_text("overwritten by candidate\n")
    other.write_text("keep\n")
    if collision:
        added.write_text("must not silently replace this file\n")
    patch = (
        "diff --git a/new.py b/new.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+new\n"
        "diff --git a/old.py b/old.py\n--- a/old.py\n+++ b/old.py\n"
        "@@ -1 +1 @@\n-base\n+reference\n"
    )
    checkout = f"git checkout {tree} {separator}old.py new.py\n"
    script = (
        checkout
        + "git apply -v - <<'EOF_114329324912'\n"
        + patch
        + "EOF_114329324912\n"
        + f": '{START_TEST_OUTPUT}'\n"
        + 'test "$(cat old.py)" = reference && test "$(cat new.py)" = new && echo ran_tests\n'
        + f": '{END_TEST_OUTPUT}'\n"
        + checkout
    )
    instance = SimpleNamespace(repo="django/django", base_commit=tree, test_patch=patch)
    lines = _prepare_eval_lines(script, instance)
    proc = subprocess.run(
        ["bash"],
        check=False,
        input="\n".join(lines) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == int(collision)
    assert ("ran_tests" in proc.stdout) == (not collision)
    assert existing.read_text() == "base\n" and other.read_text() == "keep\n"
    if collision:
        assert "Patch Apply Failed" in proc.stdout
        assert added.read_text() == "must not silently replace this file\n"
    else:
        assert not added.exists()
