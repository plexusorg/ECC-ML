"""uv run promote [VERSION]: move the W&B `production` alias to an uploaded bundle.

ECC-Server checks the alias on a schedule and at `ecc-server update`, verifies the bundle,
and swaps it in. Promoting an earlier version rolls back the same way.
"""
import argparse

from .core import log, run
from .export import uploaded, wandb_api, wandb_path


def last_built(cfg):
    """Newest verified bundle folder under <work>/bundles/."""
    built = sorted(
        (p.stat().st_mtime, p.parent.name)
        for p in (cfg.work / "bundles").glob("*/manifest.json")
        if not p.parent.name.endswith(".tmp")
    )
    if not built:
        raise SystemExit(f"no bundle in {cfg.work / 'bundles'}; run `uv run export` first")
    return built[-1][1]


def body(cfg, args):
    version = args.version or last_built(cfg)
    if not uploaded(cfg, version):
        raise SystemExit(f"W&B has no bundle {version}; run `uv run export --upload` first")
    wandb = wandb_api(cfg)
    api = wandb.Api()
    art = api.artifact(wandb_path(cfg, version))
    if "production" in art.aliases:
        log.info("bundle %s is already production", version)
        return
    try:
        previous = api.artifact(wandb_path(cfg, "production"))
        before = next(
            (a for a in previous.aliases if a not in ("production", "latest") and ("-" in a or not a[1:].isdigit())),
            previous.version,
        )
    except wandb.errors.CommError:
        before = None
    art.aliases.append("production")
    art.save()
    now = api.artifact(wandb_path(cfg, "production"))
    if version not in now.aliases:
        raise SystemExit(f"W&B production is {now.aliases} after the move, not {version}")
    log.info("production is now bundle %s%s; model hosts pick it up at their next check or `ecc-server update`",
             version, f" (was {before})" if before else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", nargs="?", help="bundle version (default: newest built in <work>/bundles)")
    run("promote", body, ap)
