"""The agent, with a workspace and a trajectory.

``ov.Agent`` is the loop. It takes a request and an AnnData and returns the
modified object, which is the right shape for a notebook and the wrong shape
for anything that has to be audited afterwards: there is no workspace it is
working *in*, and when the call returns, how it got there is gone.

This adds the two things an auditable run needs and nothing else:

* a **workspace** — every run happens inside one directory, and the agent's
  outputs, figures and tables land there rather than in the caller's cwd;
* a **trajectory** — ``history.jsonl`` beside the outputs, one JSON object per
  step, with the same field names the hosted runtime writes, so one reader
  works on both.

Deliberately not here: provider routing, OAuth, channel plumbing, session
resumption. Those live in OmicClaw's gateway, and a benchmark arm or a script
should not have to start a web server to get an answer.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class RunRecord:
    """What one `ask` did, in the shape the hosted runtime records it."""

    final_text: str = ""
    tool_calls: int = 0
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    error: Optional[str] = None
    history_path: Optional[str] = None
    artifacts: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class Agent:
    """An OmicVerse agent bound to a workspace.

    Parameters
    ----------
    model, api_key, endpoint
        Passed through to ``ov.Agent``. With no ``api_key``, the provider's
        usual environment variable is used.
    workspace
        Directory the run happens in. Created if absent; defaults to the
        current directory, which is the one case where the caller has clearly
        already chosen.
    record
        Write ``history.jsonl``. On by default — a run nobody can read
        afterwards is the thing this package exists to avoid.
    """

    def __init__(
        self,
        model: str = "gpt-5.2",
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        *,
        workspace: "str | Path | None" = None,
        record: bool = True,
        **kwargs: Any,
    ) -> None:
        self.workspace = Path(workspace or ".").resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.record = record
        self._model = model
        self._history = self.workspace / "history.jsonl"
        self._seq = 0

        import omicverse as ov  # heavy; deferred to construction, not import

        # The agent computes the directories Bash may run in ONCE, at
        # construction, from its filesystem context plus `os.getcwd()`. Chdir
        # afterwards and every shell call is refused with "Bash cwd rejected:
        # ... is outside allowed workspace roots", naming the directory the
        # process happened to start in. So enter the workspace first and tell
        # the agent about it explicitly, rather than relying on cwd alone.
        kwargs.setdefault("enable_filesystem_context", True)
        kwargs.setdefault("context_storage_dir", str(self.workspace))

        # `ov.Agent.__init__` takes no **kwargs, so an unknown option is a hard
        # TypeError rather than something quietly ignored. Two consequences:
        # the cap is named `max_agent_turns`, not `max_tool_iterations`, and a
        # caller who passes the latter deserves to be told which name to use
        # instead of having the budget dropped.
        if "max_tool_iterations" in kwargs:
            kwargs["max_agent_turns"] = kwargs.pop("max_tool_iterations")

        # Passing `max_agent_turns` is not enough. The loop reads
        # `config.execution.max_agent_turns if config else 15`
        # (`ovagent/turn_controller.py`), and the constructor argument never
        # reaches that config, so with no `config=` the cap is the hard-coded
        # 15 whatever was asked for — a run then stops at 15 turns and reports
        # "Reached max turns (15)", which is indistinguishable from an agent
        # that genuinely ran out of ideas. Build the config so the number
        # applies.
        turns = kwargs.get("max_agent_turns")
        if turns and kwargs.get("config") is None:
            try:
                from omicverse.utils.agent_config import AgentConfig

                # `from_flat_kwargs` is the upstream translation from flat
                # arguments to the nested config the loop reads. Hand it only
                # the keys it should decide: give it `model` as well and the
                # LLMConfig default — gemini-2.5-flash — overrides the model
                # the caller asked for, and the run dies asking for
                # GOOGLE_API_KEY while `deepseek-chat` was requested.
                cfg = AgentConfig.from_flat_kwargs(max_agent_turns=int(turns))
                # Passing a config at all makes it authoritative, and its
                # LLMConfig default is gemini-2.5-flash — so the model and
                # endpoint have to be written into it too, or the run asks for
                # GOOGLE_API_KEY while `deepseek-chat` was requested.
                for attr, value in (("model", model), ("endpoint", endpoint),
                                    ("api_key", api_key)):
                    if value and hasattr(cfg.llm, attr):
                        setattr(cfg.llm, attr, value)
                kwargs["config"] = cfg
            except Exception:                          # noqa: BLE001
                pass            # upstream moved it; the kwarg still goes out
        _prev = Path.cwd()
        try:
            os.chdir(self.workspace)
            self._agent = ov.Agent(
                model=model, api_key=api_key, endpoint=endpoint, **kwargs
            )
        finally:
            os.chdir(_prev)

        if turns:
            self._force_turn_cap(int(turns))

        # `FilesystemContextManager._get_workspace_dir` returns
        # `base_dir / session_<timestamp>_<uuid>`, so the directory the agent
        # actually works in is one level BELOW the one handed to
        # `context_storage_dir`. Files staged in the caller's workspace are
        # invisible from there: a 60-turn run spent every turn searching `/`,
        # `/data`, `/mnt`, `~`, `/lscratch`, `/oak` and `/tmp` for data that
        # was sitting in its own parent directory.
        #
        # `effective_workspace` is where the agent is; `link_inputs()` puts the
        # caller's files there. Resolved after construction because the session
        # id does not exist until then.
        self.effective_workspace = self._resolve_effective_workspace()

    def _resolve_effective_workspace(self) -> Path:
        fs_ctx = getattr(self._agent, "_filesystem_context", None)
        ws = getattr(fs_ctx, "workspace_dir", None)
        return Path(ws) if ws else self.workspace

    def link_inputs(self, *paths: "str | Path") -> list:
        """Make *paths* visible where the agent actually works.

        Symlinks, not copies: a benchmark cell's inputs can be tens of
        megabytes and copying them per run is how an inode quota dies.
        """
        landed = []
        target = self.effective_workspace
        target.mkdir(parents=True, exist_ok=True)
        for src in paths:
            src = Path(src).resolve()
            dst = target / src.name
            if dst.exists() or dst.is_symlink():
                landed.append(dst)
                continue
            try:
                dst.symlink_to(src)
            except OSError:
                import shutil

                shutil.copy2(src, dst)
            landed.append(dst)
        return landed

    def _force_turn_cap(self, turns: int) -> None:
        """Make the turn cap stick, against two layers that each override it.

        `turn_controller.run_agentic_loop` resolves the cap as::

            max_turns = config.execution.max_agent_turns if config else 15
            workflow_config = ctx._ov_runtime.workflow.config
            if workflow_config and workflow_config.max_turns:
                max_turns = int(workflow_config.max_turns)

        The second assignment wins, and `ovagent/workflow.py` defaults
        `max_turns: int = 15`. So a constructor argument of 60 is read, then
        discarded, and the run stops at 15 reporting "Reached max turns (15)"
        — a sentence that reads like an agent out of ideas rather than a
        budget that never applied. Set both, and check afterwards rather than
        assuming the attribute exists.
        """
        cfg = getattr(self._agent, "_config", None)
        if cfg is not None and hasattr(getattr(cfg, "execution", None),
                                       "max_agent_turns"):
            cfg.execution.max_agent_turns = turns
        workflow = getattr(
            getattr(self._agent, "_ov_runtime", None), "workflow", None)
        wf = getattr(workflow, "config", None)
        if wf is not None and hasattr(wf, "max_turns"):
            # The workflow config is a frozen dataclass — assigning to it
            # raises FrozenInstanceError — so replace the object instead of
            # mutating it.
            try:
                import dataclasses

                workflow.config = dataclasses.replace(wf, max_turns=turns)
                wf = workflow.config
            except Exception:                          # noqa: BLE001
                pass
        self._turn_cap_applied = {
            "config.execution.max_agent_turns":
                getattr(getattr(cfg, "execution", None), "max_agent_turns", None),
            "workflow.config.max_turns": getattr(wf, "max_turns", None),
        }

    #: What `ov.Agent` accepts, so a caller can check before constructing.
    #: Kept as a method rather than a constant because the upstream signature
    #: is the source of truth and moves between releases.
    @staticmethod
    def accepted_options() -> set:
        import inspect

        import omicverse as ov

        # `ov.Agent` is a factory FUNCTION, not a class, so `.__init__` is
        # the function object's own and tells you nothing. Signature of the
        # callable itself is the right question either way.
        target = ov.Agent.__init__ if inspect.isclass(ov.Agent) else ov.Agent
        sig = inspect.signature(target)
        return ({p for p in sig.parameters if p != "self"}
                | {"max_tool_iterations"})

    # ------------------------------------------------------------------
    # the loop

    def ask(self, request: str, adata: Any = None, *,
            literal_code: bool = False) -> RunRecord:
        """Run one request to completion inside the workspace.

        ``adata`` is optional: ``ov.Agent`` treats ``None`` as a knowledge
        query and still runs the tool-calling loop, which is what a benchmark
        task that starts from files on disk needs.
        """
        rec = RunRecord(history_path=str(self._history) if self.record else None)
        self._write({"role": "user", "content": request,
                     "timestamp": _now(), "model": self._model})

        cwd = Path.cwd()
        t0 = time.monotonic()
        try:
            os.chdir(self.workspace)
            if not literal_code:
                self._disable_direct_python()
            result = self._agent.run(request, adata)
            rec.final_text = _text_of(result)
        except Exception as exc:                       # noqa: BLE001
            rec.error = f"{type(exc).__name__}: {exc}"
        finally:
            os.chdir(cwd)
            rec.elapsed_s = round(time.monotonic() - t0, 2)

        usage = getattr(self._agent, "last_usage", None)
        if isinstance(usage, dict):
            rec.input_tokens = int(usage.get("prompt_tokens") or 0)
            rec.output_tokens = int(usage.get("completion_tokens") or 0)

        rec.artifacts = sorted(
            str(p.relative_to(self.workspace))
            for p in self.workspace.rglob("*")
            if p.is_file() and p.name != "history.jsonl"
        )[:500]

        self._write({"role": "assistant", "content": rec.final_text,
                     "timestamp": _now(), "is_error": bool(rec.error),
                     **({"error": rec.error} if rec.error else {})})
        rec.steps = self._seq
        return rec

    # ------------------------------------------------------------------

    def _disable_direct_python(self) -> None:
        """Stop a task description being mistaken for code to run verbatim.

        `ov.Agent` looks for Python in the request and, on a hit, executes it
        and never calls the model. The markers are "```", "import ", "from ",
        "def ", "class ", "adata", "ov.", "sc.", "pd.", "np." — so any Markdown
        brief with a fenced example, or the word "from" in a sentence, is
        treated as code the user wants run.

        Measured on BiomniBench-DA: **49 of 49 instructions trip it**, every one
        on the code fence and on "from ", 21 of them additionally on "adata".
        A task brief is a description of work, not a literal program, so `ask`
        turns the heuristic off unless the caller says otherwise with
        `literal_code=True` — which is the right default for a notebook, where
        pasting a snippet and having it run is the point.
        """
        try:
            self._agent._detect_direct_python_request = lambda _request: None
        except Exception:                              # noqa: BLE001
            pass                                       # upstream renamed it

    def capabilities(self) -> dict:
        from .capabilities import capability_summary

        return capability_summary()

    def _write(self, obj: dict) -> None:
        if not self.record:
            return
        obj["step_seq"] = self._seq
        self._seq += 1
        with self._history.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _text_of(result: Any) -> str:
    """`ov.Agent.run` returns the modified object, not a message."""
    for attr in ("final_text", "text", "message"):
        v = getattr(result, attr, None)
        if isinstance(v, str) and v.strip():
            return v
    if isinstance(result, str):
        return result
    if result is None:
        return ""
    shape = getattr(result, "shape", None)
    return f"returned {type(result).__name__}" + (f" {shape}" if shape else "")
