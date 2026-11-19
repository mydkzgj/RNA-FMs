# PyCharm Remote Debug Skill

This directory records the remote-run workflow used for this project.

It mirrors the Codex `pycharm-remote-run` skill:

1. Read the selected PyCharm run configuration from `.idea/workspace.xml`.
2. Read the remote SDK and deployment mapping from `.idea` and JetBrains settings.
3. Sync the local project to the configured remote root when requested.
4. Run the selected script with the configured remote interpreter and `PYTHONPATH`.

## Current Snapshot

The latest detected configuration is saved at:

```text
pycharm-skill/config/current-pycharm-remote.txt
```

This file is a snapshot only. Re-run `--show` after changing PyCharm run configs,
SSH settings, SDKs, or deployment mappings.

## Commands

Show the currently selected PyCharm remote configuration:

```bash
python3 pycharm-skill/run.py --show
```

Sync local files to the configured remote root and run the selected config:

```bash
python3 pycharm-skill/run.py --sync --run
```

Run the selected remote config without syncing:

```bash
python3 pycharm-skill/run.py --run
```

Preview the sync/run commands:

```bash
python3 pycharm-skill/run.py --sync --run --dry-run
```

## Notes

- Prefer `--sync --run` after local edits.
- Prefer `--run` when sync already succeeded but the remote SSH command failed.
- Nonfatal rsync warnings about old remote-only directories can appear, for example
  `cannot delete non-empty directory`; the validation result matters more than those
  cleanup warnings.
- The copied implementation is in `pycharm-skill/scripts/pycharm_remote_run.py`.
