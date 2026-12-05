# Agent guide

## Authority & workflow

- `FOUNDATION.md` is the design authority. Code that departs from it needs the
  doc updated in the same change, after agreement with the user.
- Environment: `pixi run test`, `pixi run lint`, `pixi run format`, `pixi run marimo check notebooks/molab.py`.
- `sqlite3` CLI is not installed locally; query `log.sqlite` with `pixi run python` (`import sqlite3`) or `scripts/review.py`.
- Every §3 behaviour (gradient routing) has a test in `tests/test_codec.py`.
  A change to `codec.py` must keep these tests passing or update them together
  with `FOUNDATION.md` §3.
- One test module per source module. jaxtyping shapes on tensor APIs.
- No backward compatibility: regenerate artifacts when a schema changes.
- Commits carry `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.

## Repo layout (do not guess paths)

- Core modules: `src/lpap/{codec,data,decoder,experiments,flow,gallery,geometry,losses,lpap,lpap_triton,surrogate,transformer}.py`
- Configs (all under `src/lpap/configs/`, not repo root): `src/lpap/configs/{ae,bank,decoder,flow,model,storage,surrogate}.toml`
- Training stages: `src/lpap/stages/{ae,bank,decoder,flow,surrogate}.py`
- Runtime utilities: `src/lpap/runtime/{checkpoint,config,hub,log,notify,plot,run}.py`
- Notebook & scripts: `notebooks/molab.py`, `scripts/{review,footprints}.py`, `scripts/molab/{exec,inject-secrets,lib,press,status,sync,toast,watch}.sh`
- Tests: `tests/test_*.py`

## Molab & pairing

- Never start background processes on molab (`nohup`, `&`, threads that outlive a
  cell, detached subprocesses). The account has been banned for it before.
  All training runs in a visible notebook cell with a step target and a
  wall-clock budget (`budget_minutes` well under 12h, fresh session per long run).
- `marimo-pair` is a personal Copilot skill at `~/.copilot/skills/marimo-pair/SKILL.md`.
  Use it for pairing and live kernel work. Do not patch the **remote** notebook
  file directly; edit local git-tracked `notebooks/molab.py` and push changes to
  the live runtime through `scripts/molab/sync.sh` (which uses `marimo._code_mode`).
- The host pairing scripts prefer the native `pixi run marimo pair execute`
  CLI (the project's Marimo 0.25.1 build) and use the deprecated
  `execute-code.sh` only as a compatibility fallback. Note that Marimo 0.25.1
  uses `marimo pair notebook list` and `marimo pair execute --file/--session -c/--code-file`
  (not the newer `--notebook`/`--code`/`marimo pair list` flags shown in `SKILL.md`).
- Pairing scripts (export `MOLAB_URL` and `MOLAB_TOKEN` first):
  - `scripts/molab/toast.sh [title] <description>` — send a toast. Note marimo's
    signature is `mo.status.toast(title: str, description: str = "", kind=None)`:
    the first positional argument IS `title`, so `mo.status.toast("msg", title=...)`
    raises `TypeError`.
  - `scripts/molab/exec.sh` — kernel scratchpad (stdin heredoc `<<'PY'`, `-c`, or file).
    Never exec into the kernel while a run cell trains (`exec.sh` refuses based on `status.json`).
  - `scripts/molab/inject-secrets.sh` — export `secrets.toml` into kernel env (no files on molab).
  - `scripts/molab/sync.sh [--reinstall | --hot [cell ...]]` — push changed cells from `notebooks/molab.py`.
  - `scripts/molab/press.sh <element> [json_value] [cell_name]` — click a UI button like a human.
  - `scripts/molab/status.sh [--json]` — file-API heartbeat, safe while training. Prefer a tocsin notification over polling.
- Keep big files out of `/marimo`: run root and data in `/tmp/lpap`, persistence on HF, derived data in memory.

## Verified schemas (avoid ad-hoc probe errors)

- `Arm` (`src/lpap/experiments.py`): fields are `run: str`, `overrides: dict`, `model_overrides: dict` (no `.name`).
- `log.sqlite` (`src/lpap/runtime/log.py`):
  - `sessions(session, started, start_step, config_json)`
  - `metrics(session, step, split, name, value)` where `split` is `'train'` or `'validation'`.
- Checkpoints (`src/lpap/runtime/run.py`, AE in `src/lpap/stages/ae.py`):
  - `last.pt`: `{"task": {"modules", "optimizer", "generator", "step"}, "rng", "step", "best", "config"}`
  - `best.pt`: `{"weights": {"modules": state_dict}, "step", "value", "config"}`
- Local probes: inspect object attributes/keys or source before writing one-liners,
  use heredocs (`<< 'PY'`) instead of fragile shell line continuations, and use CPU
  or tiny batches (`B <= 4`) locally to avoid CUDA OOM and device mismatches.

## Tool & editing hygiene

- Scope `glob` to `src/`, `tests/`, `scripts/`, or `notebooks/` before viewing unfamiliar paths (never repo-root `**/*`, as `.pixi/` holds ~60k files).
- Re-`view` the exact target lines immediately before every `edit` (especially after context compaction); never reuse stale line ranges or `old_str`.
- Always check both the bash exit code and any nested JSON `success` field (e.g. `exec.sh` / `execute-code.sh`) before claiming an operation succeeded.
- For `ask_user`: pass `requestedSchema` as a JSON object (never a JSON string), use `type: "boolean"` for yes/no fields (never `type: "string"` with `oneOf: [true, false]`), and use `enum` or `oneOf: [{const, title}]` for choices. On schema rejection, fix the schema rather than rewording text.

