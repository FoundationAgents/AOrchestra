"""Controller and worktree regression tests. No provider, Docker or dataset needed."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aorchestra.common.swebench import parse_decision
from aorchestra.config import SWEBenchOrchestraConfig
from aorchestra.runners.swebench_runner import SWEBenchRunner
from aorchestra.subagents.swebench_agent import parse_subagent_response
from base.agent.memory import Memory
from base.engine.async_llm import AsyncLLM, LLMsConfig
from benchmark.bench_swebench import SWEBenchConfig, SWEBenchEnvironment
from benchmark.swebench.data_loader import SWEBenchInstance

MODEL = "gemini-3-flash-preview"
DELEGATE = json.dumps({"action": "delegate_task", "params": {"task_instruction": "Fix the issue."}})
SUBMIT = '{"action":"submit","params":{"reason":"Ready"}}'
FENCE = "```"


@pytest.mark.parametrize("bad", [
    None, "", "   ", "not json", "[{}]", "null", "true", '{"action":',
    '{"action":"bash","params":{"command":"pwd"}}', '{"action":"submit","params":[]}',
    '{"action":"delegate_task","params":{}}', '{"action":"submit","params":{"command":"bad"}}',
    '{"action":"submit","action":"delegate_task"}', SUBMIT + SUBMIT,
    '{"action":"delegate_task","params":{"task_instruction":"x","tools":"shell"}}',
])
def test_bad_decision_cannot_dispatch(bad):
    with pytest.raises(ValueError):
        parse_decision(bad, [MODEL])


def test_single_model_binding_and_invalid_multi_model_route():
    text = DELEGATE.replace('"Fix the issue."', '"Fix the issue.", "model":"unconfigured"')
    fenced = f"{FENCE}JSON\n{text}\n{FENCE}"
    assert parse_decision(fenced, [MODEL])["params"]["model"] == MODEL
    with pytest.raises(ValueError, match="model"):
        parse_decision(fenced, ["a", "b"])


@pytest.mark.parametrize("bad", [
    None, "  ", "This is a description", "DISCUSSION\nls /testbed", "COMMAND\n",
    "COMMAND\nls\nCOMMAND\npwd", "COMMAND\npwd\nls", "COMMAND\nfinish LLM call failed",
    f"COMMAND\n{FENCE}bash\npwd", f"{FENCE}bash\npwd\n{FENCE}\n{FENCE}bash\nls\n{FENCE}",
])
def test_malformed_subagent_action_never_executes_text(bad):
    assert parse_subagent_response(bad)["action"] == "error"


@pytest.mark.parametrize("command", [
    "pwd", "edit 1:2\n    (x, y) = get_values()\nend_of_edit",
    "str_replace file.py\n<<<<<<< SEARCH\nold\n=======\n    **kwargs\n>>>>>>> REPLACE",
    "python - <<'PY'\nprint(1)\nPY",
])
def test_multiline_edits_and_fences_are_preserved(command):
    result = parse_subagent_response(f"DISCUSSION:\ncheck\nCOMMAND:\n{FENCE}bash\n{command}\n{FENCE}")
    assert result["action"] == "aci_command" and result["params"]["command"] == command


def make_env(tmp_path, steps=2):
    inst = SWEBenchInstance.from_dict(dict(instance_id="repo__test-1", repo="repo/test",
        problem_statement="Fix the example.", base_commit="deadbeef"))
    env = SWEBenchEnvironment({"id": inst.instance_id}, SWEBenchConfig(max_steps=steps, result_folder=tmp_path), inst)
    env._executor = SimpleNamespace(
        start_container=AsyncMock(), cleanup=AsyncMock(), execute_command=AsyncMock(return_value=("ok", 0)),
        run_tests=AsyncMock(return_value=(1.0, {"summary": "PRIVATE_VERDICT"})),
    )
    return env


def fake_llm(monkeypatch, answers):
    prompts = []
    config = LLMsConfig({MODEL: {"api_key": "offline", "base_url": "https://example.invalid"}})
    monkeypatch.setattr(LLMsConfig, "_default_config", config)
    monkeypatch.setattr("base.engine.async_llm.AsyncOpenAI", lambda **kw: None)
    async def reply(self, prompt, *args, **kwargs):
        prompts.append(prompt)
        if "You are a trajectory summarizer" in prompt:
            return "Delegate reported its progress."
        value = answers.pop(0)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(AsyncLLM, "__call__", reply)
    return prompts


def test_bad_round_and_child_limit_preserve_checkout_until_single_submission(monkeypatch, tmp_path):
    answers = [None, '{"action":"bash"}', DELEGATE, None, "COMMAND\ntouch worked",
               DELEGATE, "COMMAND\ntest -f worked", "COMMAND\nfinish done verified", SUBMIT]
    prompts = fake_llm(monkeypatch, answers)
    env = make_env(tmp_path)
    calls = []

    async def execute(command, **kwargs):
        assert not env._executor.run_tests.await_count
        calls.append(command)
        return "ok", 0

    env._executor.execute_command.side_effect = execute
    runner = SWEBenchRunner(MODEL, [MODEL], max_attempts=5, trajectory_dir=tmp_path / "trace")

    async def run():
        await env.reset()
        return await runner.run(None, env)

    result = asyncio.run(run())
    assert result.done and result.total_reward == 1 and result.steps == 5 and not answers
    assert result.trace[2].info["finish_result"]["status"] == "partial"
    assert result.trace[2].info["statistics"]["max_steps"] == 2
    assert result.trace[3].info["finish_result"]["status"] == "done"
    assert calls == ["touch worked", "test -f worked"]
    assert any("Previous decision rejected" in p for p in prompts)
    assert any("Empty model response" in p for p in prompts)
    assert any("Steps: 2/2" in p for p in prompts)
    assert not any("PRIVATE_VERDICT" in p for p in prompts)
    env._executor.start_container.assert_awaited_once()
    env._executor.run_tests.assert_awaited_once()
    env._executor.cleanup.assert_awaited_once()
    trace = json.loads(next((tmp_path / "trace").glob("*.json")).read_text())
    assert trace["submission"] == "submit"
    assert trace["attempts"][0]["main_agent"]["error"]


def test_transport_failure_is_never_reported_as_a_successful_finish(monkeypatch, tmp_path):
    fake_llm(monkeypatch, [DELEGATE, RuntimeError("unconfirmed request")])
    env = make_env(tmp_path)
    async def run():
        await env.reset()
        await SWEBenchRunner(MODEL, [MODEL], max_attempts=2).run(None, env)
    with pytest.raises(RuntimeError, match="unconfirmed request"):
        asyncio.run(run())
    env._executor.run_tests.assert_not_awaited()
    env._executor.cleanup.assert_awaited_once()


def test_baseline_still_submits_on_its_own_limit(tmp_path):
    env = make_env(tmp_path, steps=1)
    async def run():
        await env.reset()
        _, reward, done, info = await env.step({"action": "aci_command", "params": {"command": "pwd"}})
        assert (reward, done, info["max_steps_reached"]) == (1, True, True)
        with pytest.raises(RuntimeError, match="graded"):
            await env.start_delegation()
    asyncio.run(run())
    env._executor.run_tests.assert_awaited_once()


def test_missing_summary_keeps_previous_context():
    memory = Memory(llm=AsyncMock(return_value=None), max_memory=2, keep_recent=1)
    memory._summary = "Previous facts"
    async def add():
        for n in range(2):
            await memory.add_memory("observed", {"command": str(n)})
    asyncio.run(add())
    assert "Previous facts" in memory.as_text() and len(memory._records) == 1


def test_extended_config_has_a_distinct_output_and_fixed_100_ids():
    root = Path(__file__).resolve().parents[1] / "config/example/benchmarks"
    original = SWEBenchOrchestraConfig.load(root / "aorchestra_swebench.yaml")
    paper = SWEBenchOrchestraConfig.load(root / "aorchestra_swebench_10x50.yaml")
    larger = SWEBenchOrchestraConfig.load(root / "aorchestra_swebench_100x100.yaml")
    assert (original.max_attempts, original.max_steps) == (10, 50)
    assert (paper.max_attempts, paper.max_steps, paper.max_tasks) == (10, 50, 100)
    assert (larger.max_attempts, larger.max_steps, larger.max_tasks) == (100, 100, 100)
    assert len({original.result_folder, paper.result_folder, larger.result_folder}) == 3
    assert paper.main_model == larger.main_model == MODEL
    assert paper.sub_models == larger.sub_models == [MODEL]
    assert paper.selected_ids_file == larger.selected_ids_file
    assert paper.dataset_name == larger.dataset_name and paper.split == larger.split == "test"
    assert len(set(json.loads(larger.selected_ids_file.read_text()))) == 100


def test_legacy_parser_and_class_are_the_same():
    from agents import aorchestra_swebench_agent as old
    from aorchestra.subagents import SWEBenchSubAgent
    assert old.parse_subagent_response is parse_subagent_response
    assert old.SWEBenchSubAgent is SWEBenchSubAgent


def test_task_list_never_silently_falls_back_to_other_instances(tmp_path):
    from aorchestra.runners.swebench_runner import SWEBenchOrchestra
    selected = tmp_path / "tasks.json"
    bench = SWEBenchOrchestra(SWEBenchOrchestraConfig(
        main_model=MODEL, sub_models=[MODEL], selected_ids_file=selected, result_folder=tmp_path,
    ))
    bench._data_loader._instances = [SimpleNamespace(instance_id=i) for i in ["a", "b", "c"]]
    with pytest.raises(FileNotFoundError):
        bench.list_levels()
    for invalid in [[], "abc", ["a", "a"], ["b", "d"]]:
        selected.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            bench.list_levels()
    selected.write_text(json.dumps(["c", "a"]))
    assert [q["id"] for q in bench.list_levels()] == ["c", "a"]


def test_empty_choices_reach_format_recovery_with_usage(monkeypatch):
    from base.engine.async_llm import LLMConfig
    usage = SimpleNamespace(prompt_tokens=51, completion_tokens=0)
    call = AsyncMock(return_value=SimpleNamespace(usage=usage, choices=[]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
    monkeypatch.setattr("base.engine.async_llm.AsyncOpenAI", lambda **kw: client)
    llm = AsyncLLM(LLMConfig(dict(model=MODEL, key="offline")))
    assert asyncio.run(llm("example")) is None
    assert llm.get_usage_summary()["total_input_tokens"] == 51
    call.assert_awaited_once()


@pytest.mark.parametrize("bad", ["", '["submit"]', '{"action":"bash"}'])
def test_invalid_final_round_freezes_existing_work_once(monkeypatch, tmp_path, bad):
    answers = [DELEGATE, "COMMAND\ntouch work", bad]
    fake_llm(monkeypatch, answers)
    env = make_env(tmp_path, steps=1)
    runner = SWEBenchRunner(MODEL, [MODEL], max_attempts=2, trajectory_dir=tmp_path / "trace")
    async def run():
        await env.reset()
        return await runner.run(None, env)
    result = asyncio.run(run())
    assert result.done and result.steps == 2 and result.total_reward == 1.0
    assert not answers and result.trace[-1].action["action"] == "error"
    env._executor.start_container.assert_awaited_once()
    env._executor.execute_command.assert_awaited_once()
    env._executor.run_tests.assert_awaited_once()
    saved = json.loads(next((tmp_path / "trace").glob("*.json")).read_text())
    assert saved["submission"] == "max_attempts"
    assert saved["attempts"][0]["sub_agent"]["finish_result"]["status"] == "partial"


def test_subagent_submit_returns_progress_to_controller():
    action = parse_subagent_response("DISCUSSION\nready\nCOMMAND\nsubmit")
    assert action["action"] == "finish"
    assert action["params"]["status"] == "done"


def test_valid_multi_model_selection():
    decision = json.loads(DELEGATE)
    decision["params"]["model"] = "second"
    assert parse_decision(json.dumps(decision), ["first", "second"]) == decision


@pytest.mark.parametrize(("total", "completion", "expected"), [
    (80, 12, 30), (80, 30, 30), (80, None, 30), (75, 30, 30), (None, 12, 12),
])
def test_gemini_accounts_for_thinking_once(monkeypatch, total, completion, expected):
    from base.engine.async_llm import LLMConfig
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=completion, total_tokens=total)
    call = AsyncMock(return_value=SimpleNamespace(usage=usage, choices=[]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
    monkeypatch.setattr("base.engine.async_llm.AsyncOpenAI", lambda **kw: client)
    llm = AsyncLLM(LLMConfig(dict(model=MODEL, key="offline")))
    assert asyncio.run(llm("example")) is None
    assert llm.get_usage_summary()["total_output_tokens"] == expected
    assert call.await_args.kwargs["reasoning_effort"] == "high"
    call.assert_awaited_once()


@pytest.mark.parametrize("review", ["test passed", None])
def test_run_accounts_for_controller_child_memory_and_review(monkeypatch, tmp_path, review):
    from base.engine.cost_monitor import CostMonitor
    config = LLMsConfig({MODEL: {"api_key": "offline", "base_url": "https://example.invalid"}})
    monkeypatch.setattr(LLMsConfig, "_default_config", config)
    responses = [DELEGATE] + ["COMMAND\npwd"] * 19 + ["COMMAND\nfinish done fixed", "memory", review, SUBMIT]
    requests = []

    async def reply(**kwargs):
        requests.append(kwargs["messages"][-1]["content"])
        message = SimpleNamespace(content=responses.pop(0))
        usage = SimpleNamespace(prompt_tokens=50, completion_tokens=12, total_tokens=80)
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=reply)))
    monkeypatch.setattr("base.engine.async_llm.AsyncOpenAI", lambda **kw: client)
    env = make_env(tmp_path, steps=20)
    runner = SWEBenchRunner(MODEL, [MODEL], max_attempts=2, trajectory_dir=tmp_path / "trace")

    async def run():
        await env.reset()
        return await runner.run(None, env)

    with CostMonitor() as monitor:
        result = asyncio.run(run())
    assert not responses and monitor.call_count == len(requests) == 24
    assert requests[-3].lstrip().startswith("You are the memory compression module")
    assert requests[-2].startswith("You are a trajectory summarizer")
    assert result.input_tokens == monitor.total_input_tokens == 24 * 50
    assert result.output_tokens == monitor.total_output_tokens == 24 * 30
    assert result.cost == pytest.approx(24 * (50 * 0.50 + 30 * 3.00) / 1_000_000)
    assert result.cost == pytest.approx(monitor.total_cost)
    trace = json.loads(next((tmp_path / "trace").glob("*.json")).read_text())
    assert trace["total_cost"] == result.cost
    assert trace["input_tokens"] == result.input_tokens
    assert trace["output_tokens"] == result.output_tokens
    assert trace["attempts"][0]["sub_agent"]["statistics"]["review_cost"] == pytest.approx(result.cost / 24)
