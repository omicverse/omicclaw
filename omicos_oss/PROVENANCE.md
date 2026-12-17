# Which system produced which number

OmicOS exists in two forms, and a paper that reports results from both has to
say which is which. Biomni states the same thing in one sentence — its GitHub
release is frozen and "differs from the current web platform" — and that is
the standard this follows.

## The two forms

| | **omicos-oss** (this) | **OmicOS runtime** |
|---|---|---|
| source | public, GPL-3.0, in this repository | closed |
| install | `pip install omicclaw` | not distributed as source |
| agent loop | `omicverse.utils.smart_agent` (`ov.Agent`) | a separate Rust runtime |
| capability surface | the same `omicverse` registry | the same `omicverse` registry |
| agent and skill definitions | the public catalog | includes proprietary bodies |
| sandbox | none — your privileges, your process | hosted |
| benchmark arm | `kind: omicos_oss`, in-process | `kind: omicos`, over HTTP |

Both drive the **same** capability surface. They differ in what executes the
loop and in which catalog is loaded, which is precisely why running both as
separate arms is a measurement rather than a duplicate.

## What the capability counts are, and are not

`omicos-oss capabilities` reports the installed registry by walking the AST:

```
decorators               1344    registration calls
resolvable               1330    distinct (category, name) pairs a lookup can return
duplicate_registrations    14    collisions — same name twice in one category
categories                 32
aliases                  6157    search strings, several per registration
```

Three different quantities. Any published sentence of the form "*N capability
objects exposing M methods*" has to say which one it means. `grep -c
'@register_function'` returns **1,370** on the same tree: the extra 26 are the
codebase documenting its own decorator, five of them in `_registry.py`. Counts
also move between releases — the figures that appeared in print (231 / 694 /
788) match no current release, so anything published from here carries the
`omicverse_version` the command reports beside it.

## Reporting rule

Every benchmark number states its arm. A result from the closed runtime is not
evidence about this distribution, and a result from this distribution is not
evidence about the closed runtime. Where both were run on the same tasks, the
difference is reported as a result in its own right.

The closed runtime is a commercial product and is **not** part of any
reproducibility claim: it carries no release tag or archived DOI, and nothing
in a published figure should depend on a reader being able to obtain it.
