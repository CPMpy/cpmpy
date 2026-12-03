# Agent Skills

This directory holds **Agent Skills** for CPMpy. They follow the open
[Agent Skills specification](https://agentskills.io/specification).

## Using skills in a project

Skills are **authored here** (`skills/<name>/`). That tree is what
[`npx skills add`](https://github.com/vercel-labs/skills) looks at in this git
repo.

The same directories are **copied into the installed package** at
`cpmpy/.agents/skills/` when you build or `pip install` CPMpy (including
editable installs), via [`sync_into_package.py`](sync_into_package.py).
[library-skills](https://library-skills.io/) only discovers
`.agents/skills/*/SKILL.md` inside the installed package. That copy is
gitignored; do not edit it by hand.

To link the installed package's skills into a consuming project's
`.agents/skills/` (so Cursor, Claude Code, etc. can load them):

```bash
pip install 'cpmpy[skills]'    # CPMpy plus library-skills
cpmpy skills                   # interactive install into the current project
```

After upgrading CPMpy, refresh the project's links to the newly installed content
(this does not run `pip` itself):

```bash
pip install -U 'cpmpy[skills]'
cpmpy skills update
```

`cpmpy skills update` is `library-skills --yes`. Any other arguments are forwarded
to library-skills, e.g. `cpmpy skills install -y --claude` or `cpmpy skills list`.
Without the extra, `cpmpy skills` tells you to `pip install 'cpmpy[skills]'`.
