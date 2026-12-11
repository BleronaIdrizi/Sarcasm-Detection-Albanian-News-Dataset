"""Sarcasm labeling with the Claude API for any data source (v2).

Labels news articles and FLOSSK passages with the same model and prompt, so
both sources are labeled the same way. The resume-friendly loop is the same as
in the "OpenAI Labeling Pipeline" of 03a_sarcasm_prepare_dataset.ipynb.

Model: Claude Sonnet 5.5 (`claude-sonnet-5-5`) with effort `medium`.
- The answer format is enforced with structured outputs, so every reply is
  valid JSON: {"sarcastic": 0|1, "sarcastic_sentences": [...]}.
- Refusals: server-side fallback (`fallbacks: "default"`) is on, as recommended
  for this model. If a safety classifier declines a request, the API re-runs it
  on a fallback model; the column `llm_model` records the model that actually
  answered, so such rows can be checked or dropped. Set CLAUDE_FALLBACKS=0 in
  .env to turn this off (a declined row is then marked in `llm_stop_reason`).

Settings (.env, override=True): ANTHROPIC_API_KEY (required), CLAUDE_MODEL
(default claude-sonnet-5-5), CLAUDE_EFFORT (default medium), MAX_CHARS_CLAUDE
(default 0 = send the whole text; the model has a 1M-token context. The v1
MAX_CHARS=2500 is deliberately NOT used), CLAUDE_MAX_RETRIES (default 5; the
SDK retries 429/5xx), SAVE_EVERY (100), SLEEP_BETWEEN_CLAUDE (0.0),
CLAUDE_FALLBACKS (1).

Columns added to the output:
  is_sarcasm            0/1  (the model's "sarcastic")
  sarcastic_sentences   JSON list of the sarcastic sentence(s), verbatim
  sentences_verbatim    True if every returned sentence occurs in the text
  llm_model             model that answered (fallbacks can change it)
  llm_effort            effort setting used
  llm_stop_reason       end_turn, refusal, max_tokens or error
  llm_raw               raw JSON reply, for auditing
  input_tokens, output_tokens   usage, to estimate cost before a full run

Examples (from the repository root):

  # try 20 rows first, then look at the results and the token usage
  python scripts/label_sarcasm_claude.py data/flossk_passages_v2.csv \
      data/flossk_passages_v2_labeled.csv --id-col passage_id --limit 20

  # full run (run the same command again to resume)
  python scripts/label_sarcasm_claude.py data/flossk_passages_v2.csv \
      data/flossk_passages_v2_labeled.csv --id-col passage_id

  # check the pipeline without calling the API
  python scripts/label_sarcasm_claude.py IN.csv OUT.csv --dry-run --limit 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

csv.field_size_limit(sys.maxsize)

SYSTEM_PROMPT = """You are an expert annotator for sarcasm detection in Albanian news texts.

You will receive one text in Albanian. The text may come from scanned newspapers, so it can contain OCR errors (e.g. "c" instead of "e") and sometimes fragments of unrelated articles. Ignore the OCR noise and judge the meaning.

Task: decide whether the text contains sarcasm.

Rules:
- Sarcasm = saying the opposite of what is meant, mocking praise, ironic comparison, or ridicule meant to criticize.
- Strong criticism, harsh language, or metaphors that are meant literally are NOT sarcasm.
- Label at document level: sarcastic = 1 if ANY sentence in the text is sarcastic, including sarcasm inside quotes from people. Otherwise sarcastic = 0.
- If sarcastic = 1, return the exact sentence(s) from the text where sarcasm appears, copied verbatim from the input. Do not fix, translate, or change them.
- If sarcastic = 0, return an empty list.

Respond with ONLY valid JSON, no explanation, no markdown, in this exact format:
{"sarcastic": 0 or 1, "sarcastic_sentences": ["sentence 1", "sentence 2"]}"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sarcastic": {"type": "integer", "enum": [0, 1]},
        "sarcastic_sentences": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sarcastic", "sarcastic_sentences"],
    "additionalProperties": False,
}

NEW_COLUMNS = ("is_sarcasm", "sarcastic_sentences", "sentences_verbatim", "llm_model", "llm_effort",
               "llm_stop_reason", "llm_raw", "input_tokens", "output_tokens")


def read_csv_robust(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, engine="python", on_bad_lines="skip", encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, engine="python", on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def all_verbatim(sentences: list[str], text: str) -> bool:
    """True if every returned sentence occurs in the text (ignoring whitespace)."""
    t = _norm(text)
    return all(_norm(s) in t for s in sentences)


def label_one(client, text: str, model: str, effort: str, fallbacks: bool) -> dict:
    """One request. Returns the parsed answer plus model, stop reason and usage."""
    params = dict(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    )
    if fallbacks:
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **params)
    else:
        resp = client.messages.create(**params)

    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    if resp.stop_reason == "refusal":
        category = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        return {"answer": None, "raw": f"REFUSAL category={category}", "model": resp.model,
                "stop_reason": "refusal", **usage}
    raw = next((b.text for b in resp.content if b.type == "text"), "")
    answer = json.loads(raw) if resp.stop_reason == "end_turn" else None
    return {"answer": answer, "raw": raw, "model": resp.model, "stop_reason": resp.stop_reason, **usage}


def label_file(input_file: Path, output_file: Path, text_col: str = "content",
               id_col: str | None = None, limit: int | None = None,
               dry_run: bool = False) -> pd.DataFrame:
    load_dotenv(override=True)
    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    effort = os.getenv("CLAUDE_EFFORT", "medium")
    max_chars = int(os.getenv("MAX_CHARS_CLAUDE", "0"))
    max_retries = int(os.getenv("CLAUDE_MAX_RETRIES", "5"))
    save_every = int(os.getenv("SAVE_EVERY", "100"))
    sleep_between = float(os.getenv("SLEEP_BETWEEN_CLAUDE", "0.0"))
    fallbacks = os.getenv("CLAUDE_FALLBACKS", "1") != "0"

    client = None
    if not dry_run:
        import anthropic
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("Missing ANTHROPIC_API_KEY. Put it in .env.")
        client = anthropic.Anthropic(max_retries=max_retries)

    # 1) Load progress or input (resume-friendly)
    if output_file.exists():
        df = read_csv_robust(output_file)
        print("Resuming existing progress file:", output_file)
    else:
        df = read_csv_robust(input_file)
        print("Starting from input file:", input_file)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found. Columns: {list(df.columns)}")
    if id_col and id_col not in df.columns:
        raise ValueError(f"Column '{id_col}' not found.")
    if output_file.exists() and "llm_model" in df.columns:
        done_models = set(df.loc[df["is_sarcasm"].isin([0, 1, "0", "1", 0.0, 1.0]), "llm_model"].dropna().astype(str))
        foreign = {m for m in done_models if not m.startswith("claude") and m != "dry-run"}
        if foreign:
            raise SystemExit(f"{output_file} already has labels from {sorted(foreign)}. Resuming would mix "
                             "models in one dataset. Use a new output file (e.g. with a _claude suffix).")
    for col in NEW_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    for col in ("sarcastic_sentences", "llm_model", "llm_effort", "llm_stop_reason", "llm_raw"):
        df[col] = df[col].astype("object")

    df[text_col] = df[text_col].fillna("").astype(str).str.strip()
    labeled = df["is_sarcasm"].isin([0, 1, "0", "1", 0.0, 1.0])
    df.loc[labeled, "is_sarcasm"] = df.loc[labeled, "is_sarcasm"].astype(int)
    print(f"Already labeled -> 1s:{int((df['is_sarcasm'] == 1).sum())}, "
          f"0s:{int((df['is_sarcasm'] == 0).sum())}, total:{len(df)}")

    # 2) Only rows without a label. Refused/failed rows keep is_sarcasm empty,
    #    so a later run retries them.
    todo = df.index[~df["is_sarcasm"].isin([0, 1])].tolist()
    if limit is not None:
        todo = todo[:limit]
    print("Rows to label in this run:", len(todo), "| model:", model, "| effort:", effort,
          "| fallbacks:", fallbacks, "| dry run" if dry_run else "")

    processed_since_save, tokens_in, tokens_out = 0, 0, 0
    for n, i in enumerate(todo, start=1):
        text = df.at[i, text_col]
        if max_chars and len(text) > max_chars:
            text = text[:max_chars]
        rid = df.at[i, id_col] if id_col else i
        if not text:
            result = {"answer": {"sarcastic": 0, "sarcastic_sentences": []}, "raw": "", "model": "",
                      "stop_reason": "empty_text", "input_tokens": 0, "output_tokens": 0}
        elif dry_run:
            result = {"answer": {"sarcastic": 0, "sarcastic_sentences": []}, "raw": "DRY RUN",
                      "model": "dry-run", "stop_reason": "dry_run", "input_tokens": 0, "output_tokens": 0}
        else:
            try:
                result = label_one(client, text, model, effort, fallbacks)
            except Exception as e:  # SDK already retried 429/5xx; leave the row for the next run
                print(f"Error at row {rid}: {type(e).__name__}: {e}")
                result = {"answer": None, "raw": f"ERROR: {type(e).__name__}: {e}", "model": model,
                          "stop_reason": "error", "input_tokens": 0, "output_tokens": 0}

        answer = result["answer"]
        if answer is not None:
            sentences = [str(s) for s in answer.get("sarcastic_sentences", [])]
            df.at[i, "is_sarcasm"] = 1 if int(answer.get("sarcastic", 0)) == 1 else 0
            df.at[i, "sarcastic_sentences"] = json.dumps(sentences, ensure_ascii=False)
            df.at[i, "sentences_verbatim"] = all_verbatim(sentences, df.at[i, text_col])
        df.at[i, "llm_model"] = result["model"]
        df.at[i, "llm_effort"] = effort
        df.at[i, "llm_stop_reason"] = result["stop_reason"]
        df.at[i, "llm_raw"] = result["raw"]
        df.at[i, "input_tokens"] = result["input_tokens"]
        df.at[i, "output_tokens"] = result["output_tokens"]
        tokens_in += result["input_tokens"]
        tokens_out += result["output_tokens"]

        processed_since_save += 1
        if processed_since_save >= save_every:
            df.to_csv(output_file, index=False, encoding="utf-8-sig")
            print(f"Saved | labeled_in_run:{n} | 1s:{int((df['is_sarcasm'] == 1).sum())} "
                  f"| tokens in/out so far: {tokens_in:,}/{tokens_out:,}")
            processed_since_save = 0
        if n % 50 == 0:
            print(f"Labeled {n}/{len(todo)}")
        if sleep_between and not dry_run:
            time.sleep(sleep_between)

    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print("Progress saved:", output_file)
    print("Counts:", df["is_sarcasm"].value_counts(dropna=False).to_dict())
    if todo:
        print(f"This run: {len(todo)} rows, {tokens_in:,} input and {tokens_out:,} output tokens "
              f"(average {tokens_in // len(todo):,} in / {tokens_out // len(todo):,} out per row)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="CSV to label")
    p.add_argument("output", type=Path, help="labeled CSV (also the progress file)")
    p.add_argument("--text-col", default="content")
    p.add_argument("--id-col", default=None, help="column shown in error messages, e.g. passage_id")
    p.add_argument("--limit", type=int, default=None, help="label at most N new rows in this run")
    p.add_argument("--dry-run", action="store_true", help="do not call the API")
    a = p.parse_args()
    label_file(a.input, a.output, a.text_col, a.id_col, a.limit, a.dry_run)


if __name__ == "__main__":
    main()
