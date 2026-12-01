"""
Step 1 - Candidate list of 100 everyday foods and drinks in Vietnam

LLM: Gemini Flash 3.5

The model is asked for the most commonly consumed foods and drinks across the whole
population, with each age group weighted by its population share (UN World
Population Prospects 2024, 2026 projection).

Output: data/01_dish_candidates.csv  (columns: rank, dish, english_name, type, runs_present, model)
        The `dish` column is the input for Steps 2 and 3.

Reproducibility: LLM output is not exactly reproducible, even at temperature 0.
Two reruns (data/01_dish_candidates_rerun_1.csv and _rerun_2.csv) differed by about
30% of dishes. The committed file data/01_dish_candidates.csv is the fixed input
for all later steps.

Setup:  pip install openai pandas
        Set the GEMINI_API_KEY environment variable.
"""

import json
import os
import re
import time
import unicodedata

import pandas as pd
from openai import OpenAI, RateLimitError
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent.parent   
except NameError:                                     
    ROOT = Path.cwd().parent 

# ======================= CONFIG =======================
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
API_KEY = os.environ.get("GEMINI_API_KEY", "PASTE_KEY_HERE")
MODEL_NAME = "models/gemini-3.5-flash"   
TEMPERATURE = 0
RUNS = 3
LIST_SIZE = 100
ASK_FOR = 110                          
OUT_PATH = ROOT / "data" / "01_dish_candidates.csv"

# Population share by age group: UN World Population Prospects 2024, projection for 1 July 2026
AGE_SHARES = {
    "children aged 0-14": 22.4,
    "aged 15-24": 13.9,
    "aged 25-39": 22.3,
    "aged 40-59": 26.4,
    "aged 60 and over": 15.0,
}

TIMEOUT = 180
SLEEP_BETWEEN = 15
RETRIES = 3
RATE_LIMIT_WAIT = 65
# ======================= END CONFIG =======================

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=TIMEOUT, max_retries=0)

SYSTEM_PROMPT = "You are an expert on everyday food and drink consumption in Vietnam. You output only valid JSON."


def build_prompt():
    shares = "\n".join(f"- {group}: {pct}%" for group, pct in AGE_SHARES.items())
    return f"""List the {ASK_FOR} foods and drinks most commonly consumed in everyday life in Vietnam today, ordered from most to least commonly consumed.

The list should represent the whole population. Weigh each age group by its share of the population:
{shares}

Rules:
- Include foods and drinks consumed as they are, not only prepared dishes. Exclude cooking ingredients and condiments that are not eaten on their own, plain water, breast milk and infant formula.
- Use generic names, not brand names.
- Use the common Vietnamese name with diacritics, and give a short English name.
- No duplicates or near-duplicates.

Return one JSON object: {{"items": [{{"dish": "...", "english_name": "...", "type": "food or drink"}}, ...]}}. No other text."""


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip().casefold()


def call_model(prompt):
    """One API call. Returns (items, model that answered), or (None, None) after repeated failures."""
    for attempt in range(1, RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
            )
            text = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                raise ValueError("no JSON in response")
            return json.loads(m.group(0)).get("items", []), getattr(resp, "model", None) or MODEL_NAME
        except Exception as e:
            msg, status = str(e), getattr(e, "status_code", None)
            limited = isinstance(e, RateLimitError) or status == 429 or "RESOURCE_EXHAUSTED" in msg
            transient = status in (500, 502, 503, 504) or re.search(r"\b50[234]\b|UNAVAILABLE|overloaded", msg)
            if status in (400, 401, 403, 404) and not limited and not transient:
                raise RuntimeError(f"Request rejected (HTTP {status}), not retrying: {msg}")
            print(f"  ! attempt {attempt}/{RETRIES}: {msg[:200]}")
            time.sleep(RATE_LIMIT_WAIT if limited else 15 * attempt)
    return None, None


def clean(items):
    """Keep well-formed, non-duplicate items in the model's order."""
    seen, out = set(), []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        name = str(it.get("dish", "") or "").strip()
        if name and norm(name) not in seen:
            seen.add(norm(name))
            kind = str(it.get("type", "") or "").strip().lower()
            out.append({"dish": name,
                        "english_name": str(it.get("english_name", "") or "").strip(),
                        "type": kind if kind in ("food", "drink") else ""})
    return out


def generate_candidates():
    if API_KEY.startswith("PASTE") or MODEL_NAME.startswith("PASTE"):
        print("Set GEMINI_API_KEY and MODEL_NAME first (no request sent).")
        return None

    prompt, runs, models = build_prompt(), [], set()
    for r in range(1, RUNS + 1):
        print(f"Run {r}/{RUNS} (model: {MODEL_NAME}, temperature={TEMPERATURE})")
        items, model = call_model(prompt)
        if items is None:
            print("   failed, skipping this run")
            continue
        runs.append(clean(items))
        models.add(model)
        print(f"   {len(runs[-1])} items")
        if r < RUNS:
            time.sleep(SLEEP_BETWEEN)
    if not runs:
        return None

    # rank: number of runs that included the item, then average position in the list
    stats = {}
    for run in runs:
        for pos, it in enumerate(run):
            s = stats.setdefault(norm(it["dish"]), {**it, "runs_present": 0, "_pos": []})
            s["runs_present"] += 1
            s["_pos"].append(pos)
    ranked = sorted(stats.values(), key=lambda s: (-s["runs_present"], sum(s["_pos"]) / len(s["_pos"])))

    df = pd.DataFrame(ranked[:LIST_SIZE]).drop(columns="_pos")
    df.insert(0, "rank", range(1, len(df) + 1))
    df["model"] = ", ".join(sorted(models))
    df.to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(df)} items to {OUT_PATH}")
    print("food/drink:", df["type"].value_counts().to_dict())
    print("items found in every run:", int((df["runs_present"] == len(runs)).sum()), "of", len(df))
    if len(df) < LIST_SIZE:
        print(f"Note: only {len(df)} distinct items; rerun or raise ASK_FOR.")
    return df


if __name__ == "__main__":
    generate_candidates()