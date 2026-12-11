"""Sarcasm labeling with a Claude subscription, through Claude Code's headless mode.

Same prompt, JSON schema, columns and resume logic as label_sarcasm_claude.py
(they are imported from it), but every text is sent with `claude -p` using the
Claude Code login of this machine (a Pro/Max/Team subscription) instead of an
API key. Use it for small experiments; the API script is the better choice for
large runs and for the paper (see the notes at the end of this docstring).

How each call is isolated from Claude Code's normal setup
- --system-prompt replaces Claude Code's system prompt with the annotation prompt.
- --json-schema enforces {"sarcastic": 0|1, "sarcastic_sentences": [...]}.
- --restricted plus --disallowedTools: no tools (no Bash, files, web, agents).
- --strict-mcp-config, --disable-slash-commands, --no-chrome: no MCP servers,
  skills or browser.
- --no-session-persistence: nothing is saved as a session.
- The call runs in an empty temporary folder, so no CLAUDE.md is read.
- ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN are removed from the environment of
  the call. Otherwise Claude Code would bill that API key instead of using the
  subscription.

Usage limits: a subscription has usage limits that reset over time. When they
are reached, calls fail; after MAX_CONSECUTIVE_ERRORS failures in a row the
script saves and stops. Run it again later and it continues where it stopped.

Parallel workers: with workers > 1, that many `claude -p` calls run at the same
time, each on a different row. Prompt, model and output are the same as with
one worker; only the wall-clock time changes. Workers share one subscription
usage limit, so they reach it sooner. Only the main thread writes the table
and the CSV.

Settings (.env or environment): CLAUDE_MODEL (default claude-sonnet-5-5),
CLAUDE_EFFORT (default medium), CLAUDE_BIN (default: `claude` on PATH),
CLAUDE_CLI_TIMEOUT (seconds per call, default 600), SAVE_EVERY_SUBSCRIPTION
(default 25), MAX_CONSECUTIVE_ERRORS (default 5), CLAUDE_WORKERS (parallel
`claude -p` calls, default 1), BACKUP_EVERY_SUBSCRIPTION (labeled rows between
copies to <output>.bak, default 1000).

Extra columns compared with the API script:
  llm_backend          "subscription" (the API script writes "api")
  api_equivalent_usd   what the call would cost on the API (not charged)

Notes for the paper: each call goes through Claude Code's harness, which adds
about 5,000 tokens of its own context per call, and model behavior can change
with Claude Code versions. Record `claude --version` with the results
(`llm_cli_version` column) and keep subscription and API labels in separate
files.

Example (from the repository root):
  python scripts/label_sarcasm_claude_subscription.py data/flossk_passages_v2.csv \
      data/flossk_passages_v2_labeled_claude_subscription.csv --id-col passage_id --limit 20
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

_spec = importlib.util.spec_from_file_location("label_sarcasm_claude", Path(__file__).with_name("label_sarcasm_claude.py"))
_api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_api)
SYSTEM_PROMPT = _api.SYSTEM_PROMPT        # identical prompt
OUTPUT_SCHEMA = _api.OUTPUT_SCHEMA        # identical JSON schema
all_verbatim = _api.all_verbatim
read_csv_robust = _api.read_csv_robust

DENIED_TOOLS = "Read Write Edit Glob Grep WebSearch WebFetch Agent Task NotebookEdit TodoWrite"
COLUMNS = _api.NEW_COLUMNS + ("llm_backend", "llm_cli_version", "api_equivalent_usd")


class UsageLimitReached(RuntimeError):
    pass


def cli_version(claude_bin: str) -> str:
    try:
        return subprocess.run([claude_bin, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def label_one_cli(text: str, model: str, effort: str, claude_bin: str, workdir: str, timeout: int) -> dict:
    cmd = [claude_bin, "-p",
           "--model", model, "--effort", effort,
           "--system-prompt", SYSTEM_PROMPT,
           "--json-schema", json.dumps(OUTPUT_SCHEMA),
           "--output-format", "json",
           "--restricted", "--disallowedTools", DENIED_TOOLS,
           "--strict-mcp-config", "--disable-slash-commands", "--no-chrome",
           "--no-session-persistence"]
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    proc = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=timeout, cwd=workdir, env=env)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        msg = (proc.stdout or proc.stderr or "").strip()[:500]
        return {"answer": None, "raw": f"ERROR: {msg}", "model": model, "stop_reason": "error",
                "input_tokens": 0, "output_tokens": 0, "cost": None}

    usage = out.get("usage") or {}
    tokens_in = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    used_model = next(iter(out.get("modelUsage") or {}), model)
    base = {"model": used_model, "input_tokens": tokens_in, "output_tokens": int(usage.get("output_tokens") or 0),
            "cost": out.get("total_cost_usd")}
    if out.get("is_error"):
        return {"answer": None, "raw": f"ERROR: {str(out.get('result'))[:500]}", "stop_reason": "error", **base}
    answer = out.get("structured_output")
    if answer is None:
        try:
            answer = json.loads(out.get("result") or "")
        except json.JSONDecodeError:
            return {"answer": None, "raw": str(out.get("result"))[:2000], "stop_reason": "no_json", **base}
    return {"answer": answer, "raw": json.dumps(answer, ensure_ascii=False), "stop_reason": "end_turn", **base}


BACKUP_EVERY = int(os.getenv("BACKUP_EVERY_SUBSCRIPTION", "1000"))   # labeled rows between backups


def save_atomic(df: pd.DataFrame, output_file: Path) -> None:
    """Write to a temporary file, then rename it over the output. A crash, sleep or a
    second writer can never leave a half-written output file behind."""
    tmp = output_file.with_name(output_file.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, output_file)


def backup(output_file: Path) -> None:
    """Copy the (complete) output file to <output>.bak, replaced each time."""
    if output_file.exists():
        bak = output_file.with_name(output_file.name + ".bak")
        shutil.copyfile(output_file, bak.with_name(bak.name + ".tmp"))
        os.replace(bak.with_name(bak.name + ".tmp"), bak)


def label_file(input_file: Path, output_file: Path, text_col: str = "content",
               id_col: str | None = None, limit: int | None = None,
               workers: int | None = None) -> pd.DataFrame:
    load_dotenv(override=True)
    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    effort = os.getenv("CLAUDE_EFFORT", "medium")
    claude_bin = os.getenv("CLAUDE_BIN") or shutil.which("claude")
    timeout = int(os.getenv("CLAUDE_CLI_TIMEOUT", "600"))
    save_every = int(os.getenv("SAVE_EVERY_SUBSCRIPTION", "25"))
    max_errors = int(os.getenv("MAX_CONSECUTIVE_ERRORS", "5"))
    workers = max(1, int(workers or os.getenv("CLAUDE_WORKERS", "1")))
    if not claude_bin:
        raise SystemExit("Claude Code (`claude`) not found. Install it and log in with your subscription.")
    version = cli_version(claude_bin)

    # 1) Load progress or input (resume-friendly), with the same guard as the API script
    if output_file.exists():
        df = read_csv_robust(output_file)
        print("Resuming existing progress file:", output_file)
        done = df["is_sarcasm"].isin([0, 1, "0", "1", 0.0, 1.0]) if "is_sarcasm" in df else pd.Series(False, index=df.index)
        backends = set(df.loc[done, "llm_backend"].dropna().astype(str)) if "llm_backend" in df else set()
        models = set(df.loc[done, "llm_model"].dropna().astype(str)) if "llm_model" in df else set()
        if backends - {"subscription"} or {m for m in models if not m.startswith("claude")}:
            raise SystemExit(f"{output_file} already has labels from another backend or model "
                             f"({sorted(backends | models)}). Use a separate output file.")
        # Guard: the reader skips unparsable lines, so a damaged progress file would load
        # with fewer rows and then be saved over the full file. Refuse instead.
        n_input = len(read_csv_robust(input_file))
        if len(df) < n_input:
            raise SystemExit(f"{output_file} has {len(df):,} rows but {input_file} has {n_input:,}. "
                             "The progress file looks damaged; not overwriting it. "
                             f"Check {output_file.name}.bak.")
        backup(output_file)
    else:
        df = read_csv_robust(input_file)
        print("Starting from input file:", input_file)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found. Columns: {list(df.columns)}")
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    for col in ("sarcastic_sentences", "llm_model", "llm_effort", "llm_stop_reason", "llm_raw",
                "llm_backend", "llm_cli_version"):
        df[col] = df[col].astype("object")
    df[text_col] = df[text_col].fillna("").astype(str).str.strip()
    labeled = df["is_sarcasm"].isin([0, 1, "0", "1", 0.0, 1.0])
    df.loc[labeled, "is_sarcasm"] = df.loc[labeled, "is_sarcasm"].astype(int)

    todo = df.index[~df["is_sarcasm"].isin([0, 1])].tolist()
    if limit is not None:
        todo = todo[:limit]
    print(f"Rows to label in this run: {len(todo)} | model: {model} | effort: {effort} | workers: {workers} | {version}")

    def call(text: str, workdir: str) -> dict:
        """Runs in a worker thread: only the CLI call, no access to df."""
        if not text:
            return {"answer": {"sarcastic": 0, "sarcastic_sentences": []}, "raw": "", "model": "",
                    "stop_reason": "empty_text", "input_tokens": 0, "output_tokens": 0, "cost": None}
        try:
            return label_one_cli(text, model, effort, claude_bin, workdir, timeout)
        except subprocess.TimeoutExpired:
            return {"answer": None, "raw": "ERROR: timeout", "model": model, "stop_reason": "error",
                    "input_tokens": 0, "output_tokens": 0, "cost": None}

    # One empty folder per worker: no CLAUDE.md, and parallel calls never share a cwd.
    workdirs = [tempfile.mkdtemp(prefix="sarcasm-label-") for _ in range(workers)]
    free_dirs = list(workdirs)
    pool = ThreadPoolExecutor(max_workers=workers)
    running: dict = {}            # future -> (row index, workdir)
    queue = iter(todo)
    processed: list = []
    errors_in_a_row, since_save, n = 0, 0, 0
    stop = False
    try:
        while True:
            # Keep exactly `workers` calls in flight; stop submitting after a usage-limit stop.
            while not stop and free_dirs:
                i = next(queue, None)
                if i is None:
                    break
                wd = free_dirs.pop()
                running[pool.submit(call, df.at[i, text_col], wd)] = (i, wd)
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                i, wd = running.pop(fut)
                free_dirs.append(wd)
                result = fut.result()
                rid = df.at[i, id_col] if id_col else i
                n += 1
                processed.append(i)

                answer = result["answer"]
                if answer is not None:
                    sentences = [str(s) for s in answer.get("sarcastic_sentences", [])]
                    df.at[i, "is_sarcasm"] = 1 if int(answer.get("sarcastic", 0)) == 1 else 0
                    df.at[i, "sarcastic_sentences"] = json.dumps(sentences, ensure_ascii=False)
                    df.at[i, "sentences_verbatim"] = all_verbatim(sentences, df.at[i, text_col])
                    errors_in_a_row = 0
                else:
                    errors_in_a_row += 1
                    print(f"Error at row {rid}: {result['raw'][:200]}")
                for col, key in (("llm_model", "model"), ("llm_stop_reason", "stop_reason"), ("llm_raw", "raw"),
                                 ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                                 ("api_equivalent_usd", "cost")):
                    df.at[i, col] = result[key]
                df.at[i, "llm_effort"] = effort
                df.at[i, "llm_backend"] = "subscription"
                df.at[i, "llm_cli_version"] = version

                since_save += 1
                if since_save >= save_every:
                    save_atomic(df, output_file)
                    print(f"Saved | labeled_in_run:{n} | 1s:{int((df['is_sarcasm'] == 1).sum())}")
                    if n % BACKUP_EVERY < save_every:
                        backup(output_file)
                    since_save = 0
                if errors_in_a_row >= max_errors and not stop:
                    stop = True
                    print(f"STOPPED: {errors_in_a_row} calls failed in a row (last: {result['raw'][:200]}). "
                          "This is usually the subscription usage limit. Waiting for the calls still running, "
                          "then saving; run the cell again later to continue.")
    except KeyboardInterrupt:
        print(f"Interrupted. Saving; {len(running)} call(s) still running are dropped and retried next run.")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        save_atomic(df, output_file)
        for wd in workdirs:
            shutil.rmtree(wd, ignore_errors=True)

    print("Progress saved:", output_file)
    print("Counts:", df["is_sarcasm"].value_counts(dropna=False).to_dict())
    run = df.loc[processed] if processed else df.iloc[0:0]
    if len(run):
        print(f"This run: {len(run)} rows | average tokens per row {int(run['input_tokens'].astype(float).mean()):,} in / "
              f"{int(run['output_tokens'].astype(float).mean()):,} out | API-equivalent cost "
              f"${run['api_equivalent_usd'].astype(float).sum():.2f} (not charged with a subscription)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--text-col", default="content")
    p.add_argument("--id-col", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=None, help="parallel claude -p calls (default CLAUDE_WORKERS or 1)")
    a = p.parse_args()
    label_file(a.input, a.output, a.text_col, a.id_col, a.limit, a.workers)


if __name__ == "__main__":
    main()
