"""SWE-bench executor - based on official swebench harness implementation."""
import asyncio
import json
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from base.engine.logs import logger
from benchmark.swebench.data_loader import SWEBenchInstance

# ============================================================================
# Constants from official swebench (swebench/harness/constants.py)
# ============================================================================

START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"

NON_TEST_EXTS = [
    ".json", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".ico",
    ".txt", ".md", ".rst", ".csv", ".tsv", ".xml", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".conf", ".lock", ".log",
]

# Compatibility for older Verified rows with no eval_script. Keep the
# per-instance script authoritative, including any version-specific setup.
DEFAULT_TEST_CMD = "pytest -rA {tests}"
REPO_TEST_CMDS = {
    "django/django": "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 {tests}",
    "mwaskom/seaborn": "pytest --no-header -rA {tests}",
    "sphinx-doc/sphinx": "tox --current-env -epy39 -v -- {tests}",
    "sympy/sympy": "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose {tests}",
}


# ============================================================================
# Utility functions from official swebench
# ============================================================================

def get_modified_files(patch: str) -> List[str]:
    """Extract list of modified files from a patch (from swebench/harness/utils.py)."""
    diff_pat = r"diff --git a/.* b/(.*)"
    return re.findall(diff_pat, patch)


def get_test_directives(repo: str, test_patch: str) -> List[str]:
    """
    Get test directives from the test_patch of a task instance.
    Based on swebench/harness/test_spec/python.py:get_test_directives
    """
    diff_pat = r"diff --git a/.* b/(.*)"
    directives = re.findall(diff_pat, test_patch)
    directives = [
        d for d in directives
        if (repo == "sphinx-doc/sphinx" and d.endswith(".rst"))
        or not any(d.endswith(ext) for ext in NON_TEST_EXTS)
    ]
    
    # For Django tests, remove extension + "tests/" prefix and convert slashes to dots
    if repo == "django/django":
        directives_transformed = []
        for d in directives:
            d = d[: -len(".py")] if d.endswith(".py") else d
            d = d[len("tests/") :] if d.startswith("tests/") else d
            d = d.replace("/", ".")
            directives_transformed.append(d)
        directives = directives_transformed
    
    return directives


def make_eval_script(
    repo: str,
    base_commit: str,
    test_patch: str,
    repo_directory: str = "/testbed",
    env_name: str = "testbed",
    version: str = "",
) -> str:
    """
    Generate evaluation script based on official swebench implementation.
    Based on swebench/harness/test_spec/python.py:make_eval_script_list_py
    """
    HEREDOC_DELIMITER = "EOF_114329324912"
    
    # Get test files and directives
    test_files = get_modified_files(test_patch) if test_patch else []
    test_files_str = " ".join(test_files) if test_files else ""
    
    test_directives = get_test_directives(repo, test_patch) if test_patch else []
    directives_str = " ".join(test_directives) if test_directives else ""
    
    # Get test command for repo
    test_cmd_template = REPO_TEST_CMDS.get(repo, DEFAULT_TEST_CMD)
    if repo == "astropy/astropy" and version == "1.3":
        test_cmd_template = "pytest -rA -vv -o console_output_style=classic --tb=no {tests}"
    test_cmd = test_cmd_template.format(tests=directives_str).rstrip()
    
    # Reset test files command
    reset_tests_command = f"git checkout {base_commit} -- {test_files_str}" if test_files_str else ":"
    
    # Apply test patch command
    apply_test_patch_command = (
        f"git apply -v - <<'{HEREDOC_DELIMITER}'\n{test_patch}\n{HEREDOC_DELIMITER}"
        if test_patch else ":"
    )
    
    # Build eval script following official pattern
    eval_commands = [
        "#!/bin/bash",
        "set -uxo pipefail",  # Don't use -e to allow tests to fail
        "",
        "# Activate conda environment",
        "source /opt/miniconda3/bin/activate",
        f"conda activate {env_name}",
        f"cd {repo_directory}",
        "",
        f"git config --global --add safe.directory {repo_directory}",
        f"cd {repo_directory}",
        "",
        "# Informational output",
        "git status",
        "git show --stat",
        f"git -c core.fileMode=false diff {base_commit}",
        "",
        "# Re-activate environment",
        "source /opt/miniconda3/bin/activate",
        f"conda activate {env_name}",
        "",
        "# Reset test files to base commit state",
        reset_tests_command,
        "",
        "# Apply test patch",
        apply_test_patch_command,
        "",
        "# Run tests",
        f": '{START_TEST_OUTPUT}'",
        test_cmd,
        f": '{END_TEST_OUTPUT}'",
        "",
        "# Revert test files",
        reset_tests_command,
    ]
    
    return "\n".join(eval_commands) + "\n"


# Parser names in SWE-bench/SWE-bench_Verified. The older princeton-nlp
# dataset does not contain log_parser or eval_script metadata.
PARSERS = {
    "astropy/astropy": "parse_log_astropy",
    "django/django": "parse_log_django",
    "matplotlib/matplotlib": "parse_log_matplotlib",
    "mwaskom/seaborn": "parse_log_seaborn",
    "pallets/flask": "parse_log_flask",
    "psf/requests": "parse_log_requests",
    "pydata/xarray": "parse_log_xarray",
    "pylint-dev/pylint": "parse_log_pylint",
    "pytest-dev/pytest": "parse_log_pytest",
    "scikit-learn/scikit-learn": "parse_log_scikit",
    "sphinx-doc/sphinx": "parse_log_sphinx",
    "sympy/sympy": "parse_log_sympy",
}


def get_eval_tests_report(
    test_output: str,
    repo: str,
    fail_to_pass: List[str],
    pass_to_pass: List[str],
    *,
    instance_id: str = "",
    version: str = "",
    log_parser: str | None = None,
) -> Dict[str, Any]:
    """Grade only named tests inside a complete, single evaluation region.

    Use the pinned SWE-bench parser and per-test semantics, including its
    handling of truncated parameter IDs, XFAIL, and skipped regression tests.
    Do not infer missing outcomes from aggregate counts, OK, or other tests.
    """
    from swebench.harness.constants import (
        APPLY_PATCH_FAIL,
        RESET_FAILED,
        TESTS_ERROR,
        TESTS_TIMEOUT,
    )
    from swebench.harness.grading import get_eval_tests_report as grade_cases
    from swebench.harness.grading import parse_test_exit_code
    from swebench.harness.log_parsers import PARSER_REGISTRY
    from swebench.types import TestSpec

    def invalid(reason):
        return {
            "FAIL_TO_PASS": {"success": [], "failure": list(fail_to_pass or [])},
            "PASS_TO_PASS": {"success": [], "failure": list(pass_to_pass or [])},
            "error": reason,
        }

    if not fail_to_pass or pass_to_pass is None:
        return invalid("missing test targets")
    parser_name = PARSERS.get(repo)
    if parser_name is None or (log_parser and log_parser != parser_name):
        return invalid("unsupported or mismatched repository parser")
    if any(flag in test_output for flag in
           (APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT)):
        return invalid("test setup or execution failed")
    if (test_output.count(START_TEST_OUTPUT) != 1
            or test_output.count(END_TEST_OUTPUT) != 1
            or test_output.index(START_TEST_OUTPUT) >= test_output.index(END_TEST_OUTPUT)):
        return invalid("missing, repeated or reversed test output markers")

    test_log = test_output.split(START_TEST_OUTPUT, 1)[1].split(END_TEST_OUTPUT, 1)[0]
    spec = TestSpec(
        instance_id=instance_id, image="", eval_script_list=[], repo=repo,
        version=version, FAIL_TO_PASS=fail_to_pass, PASS_TO_PASS=pass_to_pass,
        log_parser=parser_name, eval_type="pass_and_fail",
    )
    statuses = PARSER_REGISTRY[parser_name](test_log, spec)
    if not statuses:
        return invalid("no individual test statuses parsed")
    if parse_test_exit_code(test_output) not in (None, 0) and not any(
            status in ("FAILED", "ERROR") for status in statuses.values()):
        return invalid("nonzero test exit without a parsed failure")
    gold = {"FAIL_TO_PASS": fail_to_pass, "PASS_TO_PASS": pass_to_pass}
    report = grade_cases(statuses, gold)
    return {key: report[key] for key in gold}


def _prepare_eval_lines(script: str, instance: SWEBenchInstance) -> list[str]:
    """Retain per-test output and restore only paths present in the base tree."""
    from swebench.harness.constants import APPLY_PATCH_FAIL, RESET_FAILED
    from swebench.harness.utils import parse_eval_script, record_test_exit_code

    # eval.sh deliberately omits set -e so failing tests can be reported.
    # A later successful command must not mask a failed reset or patch.
    def guard(command: str, failure: str) -> str:
        return f"{command} || {{ echo '{failure}'; exit 1; }}"

    lines = record_test_exit_code(parse_eval_script(script))
    if instance.repo == "sphinx-doc/sphinx":
        # The base checkout removes the image's -rA change to tox.ini.
        # Keep the same tests and require named results, even on an all-pass run.
        lines.insert(0, 'export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -rA"')
    added = set(re.findall(r"^--- /dev/null\n\+\+\+ b/([^\n\t]+)",
                           getattr(instance, "test_patch", "") or "", re.MULTILINE))
    applied = finished = False
    for idx, line in enumerate(lines):
        if line.startswith("git apply -v - <<"):
            lines[idx] = guard(line, APPLY_PATCH_FAIL)
            applied = True
        elif line == f": '{END_TEST_OUTPUT}'":
            finished = True
        elif line.startswith(f"git checkout {instance.base_commit} "):
            # One missing path makes git reject the entire checkout. New test
            # files must first be created by git apply, never by a candidate.
            paths = shlex.split(line)[3:]
            if paths[:1] == ["--"]:
                paths = paths[1:]
            new = [p for p in paths if p in added]
            if not new:
                lines[idx] = guard(line, RESET_FAILED)
                continue
            existing = [p for p in paths if p not in added]
            restore = ["git", "--literal-pathspecs", "checkout", instance.base_commit, "--"]
            lines[idx] = guard(shlex.join(restore + existing), RESET_FAILED) if existing else ":"
            if applied and finished:
                # Only clean the exact paths introduced by a successful test
                # patch. A pre-existing collision aborts at git apply above.
                clean = ["git", "--literal-pathspecs", "clean", "-f", "--"]
                lines[idx] += "\n" + guard(shlex.join(clean + new), RESET_FAILED)
    return lines


class SWEBenchExecutor:
    """Executes SWE-bench tasks using Docker containers."""

    def __init__(
        self,
        instance: SWEBenchInstance,
        logs_dir: Path,
        timeout: int = 1800,
        env_init: Optional[Dict[str, str]] = None,
    ):
        self.instance = instance
        self.logs_dir = logs_dir
        self.timeout = timeout
        self.env_init = env_init or {}
        
        self.container_id: Optional[str] = None
        self._temp_dir: Optional[Path] = None
        self._repo_path: Optional[str] = None  # Linux path in container, use str not Path
        
        # Create logs directory
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    async def start_container(self):
        """Start Docker container for the SWE-bench instance."""
        # Create temporary directory for workspace
        self._temp_dir = Path(tempfile.mkdtemp(prefix=f"swebench_{self.instance.instance_id}_"))
        
        # Determine image name based on instance_id
        # SWE-bench official images use format: swebench/sweb.eval.x86_64.{owner}_1776_{owner}-{issue}
        # Example: astropy__astropy-12907 -> swebench/sweb.eval.x86_64.astropy_1776_astropy-12907
        # Parse instance_id: "astropy__astropy-12907" -> owner="astropy", issue="12907"
        parts = self.instance.instance_id.split("__")
        owner = parts[0]  # "astropy"
        repo_issue = parts[1] if len(parts) > 1 else self.instance.instance_id  # "astropy-12907"
        image_name = f"swebench/sweb.eval.x86_64.{owner}_1776_{repo_issue}"
        
        logger.info(f"Starting container for {self.instance.instance_id}")
        logger.info(f"Image: {image_name}")
        
        try:
            # Check if image exists locally
            check_result = await asyncio.to_thread(
                subprocess.run,
                ["docker", "images", "-q", image_name],
                capture_output=True,
                text=True,
                timeout=10,
            )
            
            if not check_result.stdout.strip():
                # Pull image
                logger.info(f"Pulling image: {image_name}")
                result = await asyncio.to_thread(
                    subprocess.run,
                    ["docker", "pull", image_name],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"Failed to pull image: {result.stderr}")
            
            # Remove any existing container with the same name (cleanup from previous runs)
            container_name = f"swebench_{self.instance.instance_id}"
            await asyncio.to_thread(
                subprocess.run,
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=30,
            )
            
            # Run container
            env_args = []
            for key, value in self.env_init.items():
                env_args.extend(["-e", f"{key}={value}"])
            
            cmd = [
                "docker", "run", "-d",
                "--name", container_name,
                "-v", f"{self._temp_dir}:/workspace",
                *env_args,
                image_name,
                "tail", "-f", "/dev/null",  # Keep container running
            ]
            
            result = await asyncio.to_thread(
                subprocess.run,
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"Failed to start container: {result.stderr}")
            
            self.container_id = result.stdout.strip()
            logger.info(f"Container started: {self.container_id[:12]}")
            
            # Setup repository in container
            await self._setup_repo()
            
        except Exception as e:
            await self.cleanup()
            raise RuntimeError(f"Failed to start container: {e}") from e

    async def _setup_repo(self):
        """Setup repository at base commit in container."""
        if not self.container_id:
            raise RuntimeError("Container not started")
        
        # SWE-bench official images always place the repository at /testbed
        self._repo_path = "/testbed"
        
        # Never grade a previous checkout after a failed base reset.
        logger.info(f"Checking out base commit: {self.instance.base_commit}")
        for command in (
            f"git checkout -f {self.instance.base_commit}",
            "git reset --hard HEAD",
            "git clean -fd",
        ):
            output, exit_code = await self.execute_command(f"cd {self._repo_path} && {command}")
            if exit_code != 0:
                raise RuntimeError(f"Repository setup failed ({command}): {output}")

    async def execute_command(
        self, 
        command: str, 
        timeout: Optional[int] = None,
        workdir: Optional[str] = None,
    ) -> Tuple[str, int]:
        """Execute command in container.
        
        Uses stdin to pass command to avoid Windows command line length limit (~8191 chars).
        This allows executing commands with large content (e.g., base64 encoded files).
        """
        if not self.container_id:
            raise RuntimeError("Container not started")

        exec_timeout = timeout if timeout is not None else self.timeout
        
        try:
            # Use -i (interactive) to read command from stdin
            # This bypasses Windows command line length limits
            cmd = ["docker", "exec", "-i"]
            if workdir:
                cmd.extend(["-w", workdir])
            cmd.extend([self.container_id, "bash"])
            
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )

            # Pass command through stdin
            stdout, _ = await asyncio.wait_for(
                proc.communicate(input=command.encode('utf-8')),
                timeout=exec_timeout
            )

            output = stdout.decode("utf-8", errors="replace")
            exit_code = proc.returncode or 0

            return output, exit_code

        except asyncio.TimeoutError:
            return "Command timed out", -1
        except Exception as e:
            return f"Error executing command: {e}", -1

    async def apply_patch(self, patch_content: str) -> Tuple[bool, str]:
        """Apply a patch to the repository."""
        if not self.container_id:
            raise RuntimeError("Container not started")
        
        # Write patch to temp file in container
        patch_path = "/tmp/agent_patch.diff"
        
        # Escape patch content for shell
        escaped_patch = patch_content.replace("'", "'\\''")
        output, exit_code = await self.execute_command(
            f"echo '{escaped_patch}' > {patch_path}"
        )
        
        if exit_code != 0:
            return False, f"Failed to write patch: {output}"
        
        # Apply patch
        output, exit_code = await self.execute_command(
            f"cd {self._repo_path} && git apply --check {patch_path}"
        )
        
        if exit_code != 0:
            return False, f"Patch check failed: {output}"
        
        output, exit_code = await self.execute_command(
            f"cd {self._repo_path} && git apply {patch_path}"
        )
        
        if exit_code != 0:
            return False, f"Failed to apply patch: {output}"
        
        return True, "Patch applied successfully"

    async def run_tests(self) -> Tuple[float, Dict[str, Any]]:
        """Run tests and return reward and details.
        
        Based on official swebench harness implementation.
        """
        if not self.container_id:
            raise RuntimeError("Container not started")
        
        # Use the dataset's version-specific setup and test command when present.
        # Retain the original generator for older Verified records.
        script = self.instance.eval_script or make_eval_script(
            repo=self.instance.repo, base_commit=self.instance.base_commit,
            test_patch=self.instance.test_patch or "", repo_directory=self._repo_path,
            version=self.instance.version,
        )
        lines = _prepare_eval_lines(script, self.instance)
        eval_script = "\n".join(["#!/bin/bash", "set -uxo pipefail", *lines, ""])

        # Save eval script to log for debugging
        eval_script_log = self.logs_dir / "eval.sh"
        with eval_script_log.open("w", encoding="utf-8") as f:
            f.write(eval_script)
        
        # Write eval script to container and execute
        setup_log, setup_code = await self.execute_command(
            f"cat > /eval.sh << 'EOF_EVAL_SCRIPT'\n{eval_script}\nEOF_EVAL_SCRIPT"
        )
        if setup_code != 0:
            test_output, exit_code = setup_log, setup_code
        else:
            test_output, exit_code = await self.execute_command(
                "/bin/bash /eval.sh", timeout=self.timeout,
            )

        # Save test output to log
        test_output_log = self.logs_dir / "test_output.txt"
        with test_output_log.open("w", encoding="utf-8") as f:
            f.write(test_output)
        
        # Score the named targets with the repository's SWE-bench parser.
        test_results = get_eval_tests_report(
            test_output=test_output,
            repo=self.instance.repo,
            fail_to_pass=self.instance.FAIL_TO_PASS,
            pass_to_pass=self.instance.PASS_TO_PASS,
            instance_id=self.instance.instance_id,
            version=self.instance.version,
            log_parser=self.instance.log_parser,
        )
        
        # Build results dict
        results = {
            "fail_to_pass": {
                "passed": test_results["FAIL_TO_PASS"]["success"],
                "failed": test_results["FAIL_TO_PASS"]["failure"],
            },
            "pass_to_pass": {
                "passed": test_results["PASS_TO_PASS"]["success"],
                "failed": test_results["PASS_TO_PASS"]["failure"],
            },
        }
        
        # Calculate reward
        fail_to_pass_total = len(self.instance.FAIL_TO_PASS) if self.instance.FAIL_TO_PASS else 0
        fail_to_pass_success = len(results["fail_to_pass"]["passed"])
        pass_to_pass_total = len(self.instance.PASS_TO_PASS) if self.instance.PASS_TO_PASS else 0
        pass_to_pass_success = len(results["pass_to_pass"]["passed"])
        
        all_f2p_pass = fail_to_pass_success == fail_to_pass_total if fail_to_pass_total > 0 else True
        all_p2p_pass = pass_to_pass_success == pass_to_pass_total if pass_to_pass_total > 0 else True
        if exit_code != 0:
            results["error"] = f"evaluation script failed (exit {exit_code})"
        elif "error" in test_results:
            results["error"] = test_results["error"]
        resolved = all_f2p_pass and all_p2p_pass and "error" not in results
        reward = 1.0 if resolved else 0.0
        
        results["reward"] = reward
        results["summary"] = {
            "fail_to_pass": f"{fail_to_pass_success}/{fail_to_pass_total}",
            "pass_to_pass": f"{pass_to_pass_success}/{pass_to_pass_total}",
        }
        
        (self.logs_dir / "test_results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8",
        )
        # Save test results to log
        test_log = self.logs_dir / "test_results.log"
        with test_log.open("w", encoding="utf-8") as f:
            f.write(f"Instance: {self.instance.instance_id}\n")
            f.write(f"Resolved: {resolved}\n")
            if "error" in results:
                f.write(f"Error: {results['error']}\n")
            f.write(f"Reward: {reward}\n")
            f.write(f"FAIL_TO_PASS: {fail_to_pass_success}/{fail_to_pass_total}\n")
            f.write(f"PASS_TO_PASS: {pass_to_pass_success}/{pass_to_pass_total}\n")
            f.write(f"\nDetailed results:\n")
            f.write(f"F2P passed: {results['fail_to_pass']['passed']}\n")
            f.write(f"F2P failed: {results['fail_to_pass']['failed']}\n")
            f.write(f"P2P passed: {results['pass_to_pass']['passed']}\n")
            f.write(f"P2P failed: {results['pass_to_pass']['failed']}\n")
        
        return reward, results

    async def get_file_content(self, file_path: str) -> Tuple[str, int]:
        """Read file content from container."""
        return await self.execute_command(f"cat {file_path}")

    async def write_file(self, file_path: str, content: str) -> Tuple[bool, str]:
        """Write content to file in container."""
        # Escape content for shell
        escaped_content = content.replace("'", "'\\''")
        output, exit_code = await self.execute_command(
            f"cat > {file_path} << 'EOFMARKER'\n{content}\nEOFMARKER"
        )
        if exit_code != 0:
            return False, f"Failed to write file: {output}"
        return True, "File written successfully"

    async def list_files(self, directory: str = ".") -> Tuple[str, int]:
        """List files in directory."""
        return await self.execute_command(f"find {directory} -type f -name '*.py' | head -100")

    def get_container_id(self) -> Optional[str]:
        """Get the container ID."""
        return self.container_id

    async def cleanup(self):
        """Clean up container and temporary files."""
        if self.container_id:
            try:
                # Stop and remove container
                await asyncio.to_thread(
                    subprocess.run,
                    ["docker", "rm", "-f", self.container_id],
                    capture_output=True,
                    timeout=30,
                )
                logger.info(f"Container removed: {self.container_id[:12]}")
            except Exception as e:
                logger.warning(f"Failed to remove container: {e}")
            finally:
                self.container_id = None
        
        if self._temp_dir and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir)
            except Exception as e:
                logger.warning(f"Failed to remove temp dir: {e}")
            finally:
                self._temp_dir = None

