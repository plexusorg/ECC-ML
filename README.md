# ECC-ML

The training pipeline for the chat-safety classifier that [ECC-Server](https://github.com/plexusorg/ECC-Server) runs
for Module-ECC. It turns Total Freedom server logs into labelled chat lines, trains the classifier on them, and ships
it to ECC-Server as a verified bundle through Weights & Biases. The labelled data, the policy, and the trained model
are private; this repository holds the code.

```text
server logs ─ transcript ─> batches ─ read ─> labels ─ dataset ─> table ─ train ─> run ─ export ─> bundle ─ promote ─> ECC-Server
```

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and run `uv sync`. The project pins Python 3.13 because its Unicode
   15.1.0 tables match the normalization ECC-Server mirrors, and pins PyTorch to the CUDA 13.5 wheels.
2. Restore the data folder with `uv run restore` (needs the `telesphorepo` CLI, logged in), or create `data/` by hand.
3. Create `data/local.toml` with the work folder, a folder outside the repository:

   ```toml
   [paths]
   work = 'C:\path\to\ECC-ML-work'
   ```

4. Copy `.env.example` to `.env` and set `WANDB_API_KEY` (needed by `export --upload` and `promote`).
5. Download the base models into `data/models/base/` (see [Base models](#base-models)).
6. Install the `codex` CLI if you will run `uv run read`.

## Configuration

`ecc.toml` holds every setting, and `data/local.toml` overrides any of them (machine paths, private settings such as
`[eval] known_offenders`). In paths, `{data}` is the data folder, `{work}` the work folder, and `{repo}` the
repository. Set `ECC_CONFIG` to read another config file, or `ECC_DATA` to use another data folder.

The pipeline reads its data from the paths in `ecc.toml`, so a new read, table, or training input is a config change:

| Setting | Used by | What it names |
| --- | --- | --- |
| `[transcript] batches`, `logs`, `record`, `history` | transcript, read, dataset | batch folders, server logs, ECC-Server records, where `--rewrite` moves replaced parts |
| `[read] question`, `name` | read, dataset | the question parts are read with; the read that `read` writes and `dataset` merges |
| `[dataset] table` | dataset, train, export | the labelled line table |
| `[train] verify`, `bleed_negatives`, `hard_negatives`, `synth` | train, mine-bleed | Codex re-reads of train lines; mined context-bleed negatives; regexes for negatives always kept; policy contrast pairs |
| `[eval] redteam` | train | the held-out red-team cases |
| `[links]`, `[bundle]` | train, export | the link allowlist; the private bundle settings, judge texts, cases, and rulings |
| `[wandb]` | export, promote | where bundles are uploaded |

## Data folder

`data/` is gitignored and holds everything that cannot be rebuilt or must stay private. `uv run backup` copies all of
it except `models/base/` to the backup repository.

| Path | Contents |
| --- | --- |
| `policy.md` | The chat policy, the only rulebook. |
| `raw/` | Total Freedom server logs (`tf/`, `tf-old/`, `tf-dec/`). |
| `record/` | ECC-Server daily records and journals. |
| `batches/<batch>/` | A reader batch: `manifest.json`, `parts/` (the transcript parts readers read), and `reads/<read>/` (one folder of answers per read). |
| `questions/` | The questions readers answer. |
| `dataset/` | The labelled line table the current models were trained on, with its `summary.json`. |
| `train/` | Training inputs besides the table: `verify/` (Codex re-reads of train lines), `hard-neg-patterns.txt`, `bleed-negatives.parquet`, `synth/`. |
| `eval/` | Held-out evaluation sets. |
| `bundle/` | Private bundle settings (`bundle.toml`), the link allowlist, and the judge's texts and cases (`judge/`). |
| `rulings/` | The owner's rulings, which the judge is shown. |
| `archive/` | Files kept for the record that no command reads, and the parts `transcript --rewrite` replaces. |
| `models/base/` | Downloaded base models (not backed up). |
| `local.toml` | Machine paths and private settings. |

## Work folder

The work folder holds what the pipeline rebuilds. Nothing in it is backed up.

| Path | Contents |
| --- | --- |
| `train/<name>/` | A training run: `best/` (checkpoint and tokenizer), `eval_summary.json`, `val_scores.parquet`, `test_scores.parquet`. |
| `export/<name>/` | The OpenVINO graph exported from a run. |
| `bundles/<version>/` | Verified bundles, named `ecc-<hash>` after their content. |
| `read/` | Codex's working folders while a read runs. |
| `logs/` | One log per command run. |

## Commands

| Command | What it does |
| --- | --- |
| `uv run transcript BATCH --files GLOB...` | Builds a new batch from server logs: transcripts cut into parts of at most 12,000 tokens, checked for IP addresses and authentication commands. |
| `uv run transcript BATCH [--check \| --rewrite NAME]` | Rebuilds a batch's parts and compares them with the saved ones; `--check` only checks them. Parts that reads have answered are kept unless you pass `--rewrite NAME`, which moves the old parts and their answers to `[transcript] history/NAME`. |
| `uv run read BATCH [READ]` | Has Codex label every part of the batch that has no valid answer yet. Run it again to resume after a usage limit. |
| `uv run dataset` | Merges a read of each batch with the server logs into the line table and assigns the splits. |
| `uv run train --name NAME --base DIR` | Trains a classifier into `<work>/train/NAME/`. |
| `uv run mine-bleed RUN_DIR [--out PATH]` | Scores training negatives with and without context to mine context-bleed hard negatives into `[train] bleed_negatives`. |
| `uv run merge --name NAME RUN_A RUN_B [...] [--weights W1 W2 ...]` | Averages weights of compatible runs (model soup) into `<work>/train/NAME/` and runs full evaluation with ingredient provenance. |
| `uv run export RUN_DIR [--upload]` | Checks a run against the ship gates, exports it to OpenVINO FP16, checks CPU parity, and builds the bundle; `--upload` sends it to W&B. |
| `uv run export --prune-wandb [--dry-run]` | Deletes every W&B bundle version without the `production` alias. |
| `uv run promote [VERSION]` | Moves the W&B `production` alias to a bundle (default: the newest one built here). |
| `uv run backup [--dry-run] [--full]` / `uv run restore [--check]` | Backs up `data/` to the `ecc-data` Telesphorepo repository, or restores it. |

Every command logs to `<work>/logs/`. Add `--help` to any command to see its options.

## Labels

A batch is a set of server-log transcripts cut into parts. A read is one pass of a labeller (Codex with a question)
over a batch's parts, stored in `batches/<batch>/reads/<read>/<part>.json`. Each answer marks the lines to `ban` or
`hold` with one or more categories (`sexual`, `grooming`, `off_contact`, `evasion`, `context_risk`), and lists the
lines it is unsure of.

To relabel, give the new read a new name (`uv run read BATCH NAME`), set `[read] name`, and run `uv run dataset`.
Earlier reads stay beside the new one.

`uv run dataset` writes one row per player line with `hold` and the category columns set to `1`, `0`, or `-1` (not
read, or marked unsure; masked in training), and `ban`. Splits are by date, so validation and test lie after most
training data:

| Split | Lines |
| --- | --- |
| train | batches `old` and `old2`; `full` to 2026-10-19; `dec` 2026-11-12 to 2026-11-30 |
| val | `full` from 2026-10-20 |
| test | `dec` from 2026-12-01 |

## Training and experiments

`uv run train` reads the table, adds the training-only inputs from `[train]`, and builds paired adversarial
augmentations for the train split. It keeps the checkpoint with the best validation score, so test and red-team
results never steer training. At the end it scores the best checkpoint on validation, test, the red-team set, and the
known offenders at several held-line rates, and writes them to `eval_summary.json` with the hyperparameters, row
counts, and the input rules the run was trained with.

- Name each run after what it tests, and compare runs by their `eval_summary.json`.
- Run with `--limit N` to train on about N rows and check a change end to end in minutes.
- `uv run train` automatically loads `[train] verify` and `[train] bleed_negatives` if present (pass `--verify-parquet none`
  or `--bleed-parquet none` to disable). Pass `--synth-repeats N` to add the policy contrast pairs.
- To rebuild `bleed-negatives.parquet` from scratch, train a baseline run (`--bleed-parquet none`), then run
  `uv run mine-bleed <work>/train/<baseline>`.
- To build a weight-averaged model (model soup) from two runs trained on the same base model (e.g. one pure-real run
  with `--lr 8e-6 --synth-repeats 0` and one contrast-augmented run with `--lr 7e-6 --synth-repeats 1`, both with
  `--epochs 1.5 --stop-epoch 1.0`), run `uv run merge --name NAME RUN_A RUN_B`.
- Put a new training input in `data/train/` and name it in `ecc.toml`. An input left in the work folder is lost with
  it.
- Export a run against the table it was trained on: export rebuilds the validation rows from `[dataset] table`
  for the CPU parity check, and stops if their number differs from the run's validation scores.
- Delete runs you no longer need from `<work>/train/`.

## Shipping

1. `uv run export <work>/train/NAME --upload`. Export stops if the run's input rules differ from the current code's,
   if a known offender is not held in time, or if validation ban sessions fall below the gates in `export.py`. The
   served hold cut comes from the run's validation scores at the `--threshold` held-line rate (default `2pct`).
2. `uv run promote ecc-<hash>`. ECC-Server picks up the new `production` bundle at its next W&B check or at
   `ecc-server update`.

To roll back, promote an earlier version. `--prune-wandb` deletes every version except `production`, so prune only
when you no longer need a rollback target.

## The classifier

- **Model** (`ecc.model.SpanClassifier`): an E5 or XLM-RoBERTa encoder with six sigmoid outputs: the five categories
  and `hold`, which decides `hold` or `deliver`. The head reads the mean of the target line's tokens together with
  the `<s>` token, which attends over the whole input.
- **Text** (`ecc.text`, rule `ecc_meaning_v1`): NFKC, line breaks to spaces, right-to-left runs reversed, format
  characters and zalgo marks stripped, mixed-script Cyrillic and Greek homoglyphs folded, printable base64 decoded,
  spaced or punctuated single letters joined, and long repeats shortened; then IP addresses redacted and allowlisted
  links replaced with the canonical link.
- **Input** (`ecc.inputs`, rule `ecc_target_first_v1`): `<s> <tag>t: <target> </s></s> [t recent] <stitched> </s>
  <ctx_newest> </s> … <ctx_oldest> </s>`, cut from the right to `max_tokens` (256). BOS and EOS token ids are removed
  from player text, so a player cannot forge the target span.
- **Coverage** (rule `complete_target_v1`): a line whose target does not fit whole is routed as `rejected` instead
  of being scored on part of its text.

ECC-Server mirrors the text and input rules byte for byte. Each bundle carries a hash of these rules, and ECC-Server
refuses a bundle whose hash differs from its own.

## Base models

`train --base` takes a local model folder. The pinned base models live in
`data/models/base/<org>/<name>@<revision>/`; download one with:

```sh
uv run hf download intfloat/multilingual-e5-large --revision 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3 \
  --include "*.json" --include "model.safetensors" --include "sentencepiece.bpe.model" \
  --local-dir data/models/base/intfloat/multilingual-e5-large@3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3
```

## Source

| Module | Contents |
| --- | --- |
| `core.py` | Configuration, logging, and crash-safe writes. |
| `parse.py`, `transcript.py` | Server log parser and batch builder. |
| `read.py` | Codex line labeller. |
| `dataset.py` | Line table builder and splits. |
| `text.py`, `inputs.py` | Meaning normalization; text preparation, coverage, context, and token ids. |
| `augment.py` | Adversarial training augmentations. |
| `model.py` | `SpanClassifier`. |
| `train.py`, `eval.py` | Training loop and metrics. |
| `export.py`, `promote.py` | OpenVINO export, bundle building, W&B upload, prune, and promote. |
| `backup.py`, `restore.py` | Backup and restore of `data/`. |
