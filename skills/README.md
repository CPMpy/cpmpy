# Agent Skills

This directory holds **Agent Skills** for CPMpy. They follow the open
[Agent Skills specification](https://agentskills.io/specification).

## Using skills in a project

Skills are **created here** (`skills/<name>/`). This is the directory location that
[`npx skills add`](https://github.com/vercel-labs/skills) looks at when auto-discovering.

The same directories are **copied into the installed package** at
`cpmpy/.agents/skills/` when you build or `pip install` CPMpy (including
editable installs), via [`sync_into_package.py`](sync_into_package.py).
[library-skills](https://library-skills.io/) only discovers
`.agents/skills/*/SKILL.md` inside the installed package.

To link the installed package's skills into a consuming project's
`.agents/skills/` (so Cursor, Claude Code, etc. can load them):

```bash
pip install 'cpmpy[skills]'    # CPMpy plus library-skills
cpmpy skills                   # interactive install into the current project
```

After upgrading CPMpy, refresh the project's links to the newly installed content:

```bash
pip install -U 'cpmpy[skills]'
cpmpy skills update
```

Any other arguments are forwarded to library-skills.