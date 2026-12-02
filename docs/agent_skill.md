(agent-skill)=

# Agent skill

pertpy ships a skill for coding agents such as Claude Code and Codex.
It tells an agent which tool answers which question, what input each tool expects, in which order its steps run and where the results are stored.
The skill is part of the package, so it matches the installed version of pertpy.

## Install the skill

Copy the bundled skill into the skills directory of your agent:

::::{tab-set}

:::{tab-item} Claude Code

```console
pertpy-install-skills --agent claude
```

Installs to `$CLAUDE_CONFIG_DIR/skills/pertpy`, which defaults to `~/.claude/skills/pertpy`.
:::

:::{tab-item} Codex

```console
pertpy-install-skills --agent codex
```

Installs to `~/.agents/skills/pertpy`.
:::

:::{tab-item} Claude Science

```console
pertpy-install-skills --agent claude-science
```

Installs into the active organization from `~/.claude-science/active-org.json`.
:::

:::{tab-item} Other agents

```console
pertpy-install-skills --agent agents
pertpy-install-skills --dest /path/to/skills/pertpy
```

`--agent agents` installs to `~/.agents/skills/pertpy`, and `--dest` installs into any directory.
:::

::::

  | Option         | Effect                                                              |
  | -------------- | ------------------------------------------------------------------- |
  | `--check`      | Report whether the installed copy matches the one in the package    |
  | `--force`      | Replace an installed copy that differs, for example after upgrading |
  | `--print-path` | Print the location of the skill inside the package                  |

## What the skill covers

The entry point `SKILL.md` routes a question to a tool and states the rules that hold across tools.
Details live in one reference per topic, which the agent only reads when it needs them:

- differential expression with {class}`~pertpy.tools.PyDESeq2`, {class}`~pertpy.tools.EdgeR` and the tests on cells
- differential abundance and composition with {class}`~pertpy.tools.Milo`, {class}`~pertpy.tools.Sccoda` and {class}`~pertpy.tools.Tasccoda`
- pooled CRISPR screens with {class}`~pertpy.preprocessing.GuideAssignment`, {class}`~pertpy.tools.Mixscape` and {class}`~pertpy.tools.Mixscale`
- perturbation distances, tests and spaces with {class}`~pertpy.tools.Distance`, {class}`~pertpy.tools.DistanceTest` and {class}`~pertpy.tools.PseudobulkSpace`
- {class}`~pertpy.tools.Augur`, {class}`~pertpy.tools.Dialogue`, {class}`~pertpy.tools.Enrichment`, {class}`~pertpy.tools.Cinemaot` and {class}`~pertpy.tools.Scgen`
- datasets and metadata annotation
