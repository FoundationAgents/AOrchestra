"""Validate one controller decision before dispatching a SWE-bench tool."""
from __future__ import annotations

import json
import re


def _unique_fields(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError("Use each JSON key only once.")
        obj[name] = value
    return obj


def parse_decision(response: str | None, models: list[str]) -> dict:
    """Accept a plain or fenced JSON object. Never guess between multiple actions."""
    if not isinstance(response, str) or not response.strip():
        raise ValueError("The previous reply was empty.")

    text = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1)
    try:
        decision = json.loads(text, object_pairs_hook=_unique_fields)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Return one complete JSON object with no surrounding prose.") from exc
    if not isinstance(decision, dict):
        raise ValueError("Return a JSON object, not a list or a string.")

    action = decision.get("action")
    params = decision.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("The params field must be an object.")
    if action == "submit":
        if params.keys() - {"reason"} or not isinstance(params.get("reason", ""), str):
            raise ValueError("The only submit parameter is an optional string reason.")
    elif action == "delegate_task":
        if params.keys() - {"task_instruction", "model", "context", "tools"}:
            raise ValueError("Use only task_instruction, model, context and tools for delegate_task.")
        task = params.get("task_instruction")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Provide a nonempty params.task_instruction string.")
        if not isinstance(params.get("context", ""), str):
            raise ValueError("The optional context must be a string.")
        tools = params.get("tools")
        if tools is not None and not (isinstance(tools, list) and all(isinstance(t, str) for t in tools)):
            raise ValueError("The optional tools field must be a list of strings.")
        model = params.get("model")
        if len(models) == 1:
            # A single-model run has no routing decision. Bind it to the configured model.
            params["model"] = models[0]
        elif not isinstance(model, str) or model not in models:
            raise ValueError("Choose exactly one model from the model table.")
    else:
        raise ValueError("Only delegate_task and submit are available. Delegate shell commands to a subagent.")

    return decision
