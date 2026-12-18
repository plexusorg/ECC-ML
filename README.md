# Module-ECC ML Pipeline

Training, evaluation, and OpenVINO FP16 export pipeline for the chat-safety fast classifier served by
[ECC-Server](https://github.com/plexusorg/ECC-Server) for Module-ECC.

```text
raw server logs -> transcript -> read -> dataset -> train -> export -> promote
```

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and run `uv sync`. Python 3.13 (Unicode 15.1.0 tables) is required to match
   ECC-Server's normalization parity.
2. Private data lives in `data/` (gitignored, backed up via `uv run backup`): raw Total Freedom server logs (`data/raw/`),
   ECC-Server daily records (`data/record/`), labeled batches and reads, the chat policy, private judge texts/rulings,
   and `data/local.toml`.
   Rebuilt outputs (trained checkpoints, OpenVINO exports, bundles, logs) go to `[paths] work` in `data/local.toml`,
   outside the repository:

   ```toml
   [paths]
   work = 'C:\path\to\ECC-ML-work'
   ```

3. Copy `.env.example` to `.env` (gitignored) and set `WANDB_API_KEY` for `export --upload` and `promote`.
4. `uv run read` uses the `codex` CLI; `uv run backup` and `uv run restore` use the `telesphorepo` CLI.

Every pipeline setting lives in `ecc.toml`, overridden by `data/local.toml`. Each command logs to `<work>/logs/`.

## Architecture

- **Classifier**: Target-span sequence classifier (`ecc.model.SpanClassifier`) over an E5 / XLM-RoBERTa encoder with
  six sigmoid outputs (`sexual`, `grooming`, `off_contact`, `evasion`, `context_risk`, and primary `hold`). Pools
  `[target_mean, cls]` strictly over the target span while preserving full cross-attention with recent speaker history
  and surrounding chat context.
- **Input contract (`ecc.text`, `ecc.inputs`)**:
  - Deterministic meaning normalization (`ecc_meaning_v1`): NFKC, line-break folding, RTL bidi reversal, `Cf` stripping,
    zalgo combining-mark stripping, mixed-script Cyrillic/Greek homoglyph folding, printable ASCII base64 decoding,
    spaced/punctuated single-letter collapse, and long-repeat squeezing, followed by IP redaction and allowlisted-link
    canonicalization. Mirrored byte-for-byte in ECC-Server (`core/model_text.go`).
  - Target-first sequence layout (`ecc_target_first_v1`):
    `<s> <tag>t: <target> </s></s> [t recent] <stitched> </s> <ctx_newest> </s> ... <ctx_oldest> </s>`
    truncated from the right to `max_tokens` (`256`), with literal `BOS`/`EOS` token IDs stripped from user text so
    structural span boundaries cannot be forged.
  - Complete-target coverage (`complete_target_v1`): lines shortened during preparation or whose rendered target exceeds
    the token budget are routed as `rejected` rather than scored on partial text.
- **Slow check**: Lines held by the fast classifier are escalated by ECC-Server to the Bedrock Kimi judge, which clears
  false positives and confirms bans using the owner's ruled examples packed into the bundle.

## Commands

| Command | Purpose |
| --- | --- |
| `uv run transcript BATCH --files GLOB...` | Parse Total Freedom server logs and ECC-Server records into reader dossier parts and run secret/IP leak checks. |
| `uv run read BATCH [READ_NAME]` | Run the Codex line labeler on unread/invalid dossier parts. |
| `uv run dataset` | Merge validated Codex reads and raw logs into the unified chronological parquet table. |
| `uv run train --name NAME --base DIR` | Train the classifier with paired adversarial augmentation, Val-only checkpoint selection, and full provenance recording. |
| `uv run export RUN_DIR [--upload]` | Verify provenance and ship gates, export to OpenVINO FP16 IR, verify Torch/CPU parity on real validation data, build the manifest-verified bundle in `<work>/bundles/`, and optionally upload to W&B. Use `--prune-wandb` to clean up unpromoted W&B versions. |
| `uv run promote [VERSION]` | Move the W&B `production` alias to an uploaded bundle so ECC-Server picks it up. |
| `uv run backup` / `uv run restore` | Back up or restore `data/` (excluding downloaded base models in `data/models/base/`) via Telesphorepo. |

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/ecc/text.py` | Meaning normalization (`ecc_meaning_v1`). |
| `src/ecc/inputs.py` | Text preparation, coverage routing, causal context, `[t recent]` stitching, target-first token IDs. |
| `src/ecc/model.py` | `SpanClassifier` and CUDA memory helper. |
| `src/ecc/parse.py`, `src/ecc/transcript.py` | Server log parser and dossier builder. |
| `src/ecc/read.py`, `src/ecc/dataset.py` | Codex line labeler and dataset table builder. |
| `src/ecc/augment.py` | Paired adversarial training augmentations. |
| `src/ecc/eval.py` | Metrics, in-time session catch rates, known-offender checks, benchmark harness. |
| `src/ecc/train.py` | Training loop, Val-only checkpoint selection, score export. |
| `src/ecc/export.py`, `src/ecc/promote.py` | OpenVINO FP16 export, CPU parity, bundle verification, W&B upload/prune/promote. |
| `src/ecc/backup.py`, `src/ecc/restore.py` | Private `data/` backup and restore. |
| `data/` | Private folder (gitignored): raw logs, records, labels, policy, judge texts, base models, `local.toml`. |
| `<work>/` | Machine-local scratch space (`[paths] work`): trained runs, exports, bundles, logs. |
