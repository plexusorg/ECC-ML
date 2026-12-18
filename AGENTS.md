# Working in ECC-ML

ECC-ML trains the chat-safety classifier that ECC-Server runs for Module-ECC. The repository is public
(github.com/plexusorg/ECC-ML); its data, policy, and models are private. README.md describes the pipeline, the
configuration, and the folder layout.

## Where things go

- `data/` holds everything that cannot be rebuilt or must stay private (README: Data folder). `uv run backup` copies
  it to the backup repository, all but `data/models/base/`. Run the backup only when the owner asks for one; each
  backup adds its changed archives to the backup repository for good.
- The work folder (`[paths] work` in `data/local.toml`, outside the repository) holds what the pipeline rebuilds:
  runs, exports, bundles, logs. Nothing in it is backed up. Put experiment scripts and scratch output there, and
  delete them when the experiment ends.
- Never work in a session scratchpad or temp folder; it has been wiped mid-task more than once.
- Code goes in `src/ecc/`. Code reads data files through the paths in `ecc.toml` (`cfg.path(cfg[section][key])`),
  never through a path it builds under `cfg.data`. Configuration names folders, not lists of files.
- Name folders and files for what they hold, never for a version (`v6/`, `tf-v6.parquet`). A read or a run gets a
  name once and keeps it; `ecc.toml` names the ones in use.
- A model ships through W&B: `uv run export RUN_DIR --upload`, then `uv run promote`. A model on disk is a working
  copy.
- Anything that would help someone evade or reproduce the filter stays in `data/`: the policy, the readers'
  questions, the judge's texts and cases, the owner's rulings, thresholds, and measured model gaps. Code and the
  README are public.
- Specs and working documents are not kept in the repository. README.md and the code describe the system. `docs/`
  is gitignored and holds only the public web pages (the welfare and safety pages).

## Data and experiments

- The labels (`data/batches/*/reads/`, `data/train/verify/`) are the most valuable thing the project has; everything
  else can be rebuilt from them and the raw logs. Write a relabel as a new read beside the old ones, never over them.
- Ask the owner before deleting anything in `data/` you did not create. Move what no command reads any more to
  `data/archive/`.
- A training input lives in `data/` and is named in `ecc.toml` or passed as a flag. An input that exists only in the
  work folder makes a run that cannot be reproduced.
- Every model that ships must come from a command in this repository, so its `eval_summary.json` records how it was
  made.
- Choose checkpoints and settings on validation only. Read test and red-team results once, at the end.

## Working rules

- `data/policy.md` is the only rulebook; a rule changes only by the owner's ruling.
- Recall comes first: tune thresholds, rules, labels, and ship gates so the classifier catches every offender. The
  slow check (Kimi on Bedrock) clears the false positives.
- Fix a problem where it starts, and change whatever the fix needs: data formats, labels, the data layout, prompts,
  bundles, interfaces. The project keeps no backwards compatibility. When a fix breaks something downstream, fix
  that too.
- The text and input rules are mirrored byte for byte in ECC-Server, and the bundle's rules hash ties them together.
  A change to `text.py` or `inputs.py` needs the matching change in ECC-Server.
- One heavy job at a time on this machine. Check free RAM and the GPU (`nvidia-smi`) before training, export, or
  evaluation.
- Commit verified code on master as you go.
- Do not read `.env`.

## Testing

- Unit tests are banned. Do not write or add them.
- Use the smallest check that can catch a real regression. For edits to messages, documentation, or configuration,
  review the diff, and build only if the change calls for it.
- When a change affects behavior that lighter checks cannot verify, run the real command on real data, for example
  `uv run train --limit 2000` or `uv run transcript BATCH --check`. Stop when the relevant checks pass, and repeat
  a check only to verify a fix or investigate a specific failure.
