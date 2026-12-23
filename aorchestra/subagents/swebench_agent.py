"""
SWE-bench SubAgent for aorchestra framework.

Uses DISCUSSION + COMMAND format (same as baseline SWEAgent),
with 'finish' command for reporting back to MainAgent.
"""
import re
from typing import Any, Dict, Optional

from pydantic import Field

from base.agent.base_agent import BaseAgent
from base.agent.memory import Memory
from base.engine.logs import logger, LogLevel
from benchmark.common.env import BasicInfo


# =============================================================================
# SWEBENCH SUBAGENT PROMPT
# =============================================================================
SWEBENCH_SUBAGENT_PROMPT = """
You are an autonomous software engineering agent tasked with solving GitHub issues.
You have access to a specialized command interface (ACI) for navigating, viewing, editing, and testing code.
You will work in a Docker container with the repository already cloned and checked out to the correct commit.

==== Progress ====
[Step {current_step}/{max_steps}] Remaining: {remaining_steps} step(s)
{budget_warning}
Your edits persist in this checkout. Report progress with "finish" before the step limit.

==== Your Task (from MainAgent) ====
{task_instruction}

==== Context (from previous attempts) ====
{context}

==== Current State ====
{state_info}

==== Command Reference ====
{command_docs}

=== FINISH (Report to MainAgent) ===
finish <status> <message>
    Report your progress back to MainAgent. Status MUST be one of:
    - done: Task completed successfully, tests pass
    - partial: Made progress but not finished (e.g., found bug but fix not working)

==== Memory ====
Recent memory:
{memory}

==== Current Observation ====
{observation}

==== OUTPUT FORMAT (STRICT) ====
You MUST output EXACTLY two sections in this order. No other text allowed.

DISCUSSION
<your reasoning here>

COMMAND
<single command here>

RULES:
- DISCUSSION should briefly describe the next action
- COMMAND must contain exactly one command. Include the entire block for a multiline ACI edit.
- After COMMAND line, do NOT add any explanation, examples, or comments
- Do NOT output anything after the command
"""


def build_subagent_prompt(
    task_instruction: str,
    context: str,
    command_docs: str,
    state_info: str,
    memory: str,
    observation: str,
    current_step: int,
    max_steps: int,
) -> str:
    """Build the complete prompt for SubAgent."""
    remaining_steps = max_steps - current_step
    
    # Budget warning
    if remaining_steps <= 3:
        budget_warning = "🚨 CRITICAL: Only {} steps left! Use 'finish' NOW to report your progress!".format(remaining_steps)
    elif remaining_steps <= 5:
        budget_warning = "⚠️ Warning: {} steps remaining. Plan to finish soon.".format(remaining_steps)
    else:
        budget_warning = ""
    
    return SWEBENCH_SUBAGENT_PROMPT.format(
        task_instruction=task_instruction,
        context=context if context else "No additional context provided.",
        command_docs=command_docs,
        state_info=state_info,
        memory=memory,
        observation=observation,
        current_step=current_step,
        max_steps=max_steps,
        remaining_steps=remaining_steps,
        budget_warning=budget_warning,
    )


def parse_subagent_response(response: Optional[str]) -> Dict[str, Any]:
    """Extract a single explicit command. Prose and empty replies never reach the shell."""
    def invalid(message):
        return {"action": "error", "params": {"message": message}, "reasoning": ""}

    if not isinstance(response, str) or not response.strip():
        return invalid("Empty model response")

    text = response.strip().replace("\r\n", "\n")
    headers = list(re.finditer(r"(?im)^[ \t]*(?:\*\*)?COMMAND:?(?:\*\*)?:?[ \t]*$", text))
    if len(headers) > 1:
        return invalid("Multiple COMMAND sections")
    if headers:
        prefix = text[:headers[0].start()].strip()
        discussion = re.sub(r"(?i)^(?:\*\*)?DISCUSSION:?(?:\*\*)?:?\s*", "", prefix)
        command = text[headers[0].end():].strip()
    else:
        # An unambiguous fenced command is also common on chat endpoints.
        discussion, command = "", text
    fence = "```"
    if fence in command:
        block = re.fullmatch(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)\n```", command, re.I | re.S)
        if not block or fence in block.group(1):
            return invalid("Expected a single complete command block")
        command = block.group(1).strip()
    elif not headers:
        return invalid("Missing COMMAND section")

    if not command or "\x00" in command:
        return invalid("Missing or invalid command")
    lines = command.splitlines()
    name = command.split(maxsplit=1)[0].lower()
    if name in {"finish", "submit"}:
        if name == "submit" and command.lower() == "submit":
            status, message = "done", discussion or "Ready for controller review"
        else:
            report = re.fullmatch(r"finish\s+(done|partial)\b[:\s]*(.*)", command, re.I | re.S)
            if not report:
                return invalid("Use finish done or finish partial followed by a progress report")
            status = report.group(1).lower()
            message = report.group(2).strip() or discussion
        return {
            "action": "finish",
            "params": {"status": status, "message": message, "completed": [], "issues": []},
            "reasoning": discussion,
        }

    if len(lines) > 1:
        # Preserve indentation and literal code, including lines beginning with
        # parentheses, asterisks or comments. Reject trailing unframed commands.
        endings = {"edit": "end_of_edit", "create": "end_of_create",
                   "insert": "end_of_insert", "str_replace": ">>>>>>> REPLACE"}
        if name in endings:
            if lines[-1].strip() != endings[name]:
                return invalid("Incomplete multiline edit")
        else:
            heredoc = re.search(r"<<-?\s*(['\"]?)(\w+)\1\s*$", lines[0])
            if not heredoc or lines[-1] != heredoc.group(2) or heredoc.group(2) in lines[1:-1]:
                return invalid("Use one command per turn")

    return {"action": "aci_command", "params": {"command": command}, "reasoning": discussion}


class SWEBenchSubAgent(BaseAgent):
    """
    SubAgent for SWE-bench in aorchestra framework.
    
    Uses DISCUSSION + COMMAND format (same as baseline SWEAgent),
    with 'finish' command for reporting back to MainAgent.
    """
    name: str = Field(default="SWEBenchSubAgent")
    description: str = Field(default="SubAgent for SWE-bench with ACI tools")
    
    # Task context from MainAgent
    task_instruction: str = Field(default="")
    context: str = Field(default="")
    original_question: str = Field(default="")
    
    # Internal state
    current_instruction: str = Field(default="")
    command_docs: str = Field(default="")
    state_info: str = Field(default="(Open file: n/a) (Current directory: /testbed)")
    memory: Optional[Memory] = Field(default=None)
    
    class Config:
        arbitrary_types_allowed = True

    def reset(self, env_info: BasicInfo) -> None:
        """Reset agent state for new task."""
        if self.memory is None:
            self.memory = Memory(llm=self.llm, max_memory=20)
        else:
            self.memory.clear()
        
        # Use task_instruction if set by MainAgent, otherwise use env instruction
        self.current_instruction = self.task_instruction or env_info.instruction
        self.command_docs = env_info.meta_data.get("command_docs", env_info.action_space)
        self.state_info = "(Open file: n/a) (Current directory: /testbed)"
        
        # Store original question for reference
        if not self.original_question:
            self.original_question = env_info.instruction
        
        logger.info(f"[SWEBenchSubAgent] Reset for task")

    def parse_action(self, resp: str) -> Dict[str, Any]:
        """Parse LLM response using DISCUSSION + COMMAND format."""
        return parse_subagent_response(resp)

    def _get_memory(self) -> str:
        """Get formatted memory context."""
        if self.memory:
            return self.memory.as_text()
        return "No previous observations."

    async def step(self, observation: Any, history: Any, current_step: int = 1, max_steps: int = 50) -> tuple:
        """Execute one step of the agent loop.
        
        Returns:
            tuple: (action, raw_response, raw_input_prompt)
        """
        # Format observation
        if isinstance(observation, dict):
            obs_str = observation.get("output", str(observation))
            if "state_info" in observation:
                self.state_info = observation["state_info"]
        else:
            obs_str = str(observation)
        
        # Build prompt
        prompt = build_subagent_prompt(
            task_instruction=self.current_instruction,
            context=self.context,
            command_docs=self.command_docs,
            state_info=self.state_info,
            memory=self._get_memory(),
            observation=obs_str,
            current_step=current_step,
            max_steps=max_steps,
        )
        
        logger.log_to_file(LogLevel.INFO, f"[SWEBenchSubAgent] Step {current_step} Input:\n{prompt}\n")
        
        # A transport error is not a successful finish. Let the caller handle it.
        resp = await self.llm(prompt)
        
        # Parse response
        action = self.parse_action(resp)
        logger.agent_action(f"[SWEBenchSubAgent] Action: {action}")
        
        # Extract reasoning for memory
        reasoning = action.get("reasoning", "")
        
        # Update memory
        if self.memory:
            await self.memory.add_memory(
                obs=obs_str,
                action=action,
                thinking=reasoning,
                raw_response=resp
            )
        
        return action, resp or "", prompt

    async def run(self, request: Optional[str] = None) -> str:
        """Main run method (not used in benchmark loop)."""
        return ""
