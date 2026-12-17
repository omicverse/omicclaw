"""OmicOS-OSS — the open-source distribution of the OmicOS agent stack.

Three layers, all of them public:

* **capabilities** — ``omicverse``'s function registry, 1,344 registered
  entry points across 32 categories, each reachable by name or alias;
* **the agent loop** — ``omicverse.utils.smart_agent.OmicVerseAgent``
  (exported as ``ov.Agent``), a tool-calling loop over those capabilities;
* **the workspace** — this package's parent, OmicClaw: web UI, notebooks and
  chat channels around the same agent.

What this is *not*: the hosted OmicOS runtime. That is a separate, closed
system, and results produced with it are reported as such. This distribution
is the part a third party can install, read and re-run — see ``PROVENANCE.md``
for which published numbers come from which.

    >>> from omicos_oss import Agent
    >>> agent = Agent(model="gpt-5.2")
    >>> agent.ask("how many spots are in this section?", adata)

Nothing here requires a licence key, a hosted endpoint, or the ``omicos``
binary. It needs an LLM API key of your own, and it runs with your own
privileges in your own process.
"""

from __future__ import annotations

__all__ = ["Agent", "available_capabilities", "capability_summary", "__version__"]

__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy: importing omicverse pulls in scanpy, torch and friends, which is
    # seconds of import time nobody asked for when they only wanted
    # `omicos_oss.__version__` or the CLI's `--help`.
    if name == "Agent":
        from .agent import Agent

        return Agent
    if name in ("available_capabilities", "capability_summary"):
        from . import capabilities as _c

        return getattr(_c, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
