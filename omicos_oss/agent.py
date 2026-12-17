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

        self._agent = ov.Agent(
            model=model, api_key=api_key, endpoint=endpoint, **kwargs
        )

    # ------------------------------------------------------------------
    # the loop

    def ask(self, request: str, adata: Any = None) -> RunRecord:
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
