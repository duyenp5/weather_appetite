"""
Step 3 - Estimate nutrient values (per 100 g) and serving features for each dish
with Gemini, through its OpenAI-compatible API. Other OpenAI-compatible providers
(e.g. Groq) can be used by changing BASE_URL, API_KEY and MODEL_NAME.
Dishes come from Step 1.

Default model: Gemini Flash 3.5. Other available models are listed by list_models().

Features extracted: 14 nutrients, serving_temperature_c, liquid_pct, is_soup_based.
Estimates are validated against the VDD and USDA reference values from Step 2 (H1).

Setup
    pip install openai pandas numpy
    Get a key: https://aistudio.google.com/apikey
    Set the GEMINI_API_KEY environment variable. Do not paste a key into this file.

Workflow (in a notebook, run this file's cell first, then):
    list_models()                       # find the exact model name -> MODEL_NAME
    probe()                             # optional: one cheap call to confirm key/model
    main(only=benchmark_dishes())       # dishes with a VDD or USDA reference first
    compare_with_vdd(show_matches=True) # accuracy vs VDD (prints which VDD rows were used)
    compare_with_usda()                 # accuracy vs USDA
    main()                              # then the rest; resumes automatically
    sanity_checks(pd.read_csv(OUT_PATH))

Behavior notes
    - Progress is saved after every batch; rerunning resumes where it stopped.
    - Dishes whose row has no nutrient values are retried on the next run.
    - A 429 (rate limit) is NOT hammered: after MAX_CONSECUTIVE_429 hits the
      run stops cleanly. Rerun later (daily quotas reset ~midnight Pacific).
    - Each row records the model that actually answered (column `model`).
"""

import json
import os
import re
import shutil
import time
import unicodedata

import numpy as np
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
# MODEL_NAME = "PASTE_MODEL_NAME_HERE"  # from list_models()
REASONING_EFFORT = None               # "low" to cut thinking time/tokens; None = don't send
TIMEOUT = 120                         # seconds per request

DISHES_CSV = ROOT / "data" / "01_dish_candidates.csv"            # Step 1 output; any CSV with a 'dish' column
DISHES_FALLBACK = ["phở", "bún bò huế", "bánh mì", "trà sữa trân châu"]
OUT_PATH = ROOT / "data" / "03_nutrition_results_gem35.csv"
VDD_PATH = ROOT / "data" / "02_nutrition_results_vdd_ocr.csv"
USDA_PATH = ROOT / "data" / "02_nutrition_results_usda.csv"     # values already per 100 g

BATCH_SIZE = 10               # dishes per request (fewer requests = less daily quota)
SLEEP_BETWEEN = 15            # seconds between requests (>= 60 / your RPM)
RETRIES = 4                   # attempts per batch for non-429 errors
RATE_LIMIT_WAIT = 65          # seconds to wait after a 429
MAX_CONSECUTIVE_429 = 2       # stop the run after this many 429s in one batch

# Numeric columns, per 100 g of the prepared dish (per 100 ml for drinks). null = unknown.
NUTRIENTS = [
    "calories_kcal", "protein_g", "fat_g", "carbohydrates_g",
    "fiber_g", "sugar_g", "sodium_mg", "potassium_mg", "calcium_mg",
    "iron_mg", "zinc_mg", "magnesium_mg", "vitamin_a_mcg", "vitamin_c_mg",
]
TEMP_FIELD = "serving_temperature_c"   # typical temperature when eaten/drunk
LIQUID_FIELD = "liquid_pct"            # % of served weight that is free liquid (broth/drink)
BOOL_FIELDS = ["is_soup_based"]
NUM_FIELDS = NUTRIENTS + [TEMP_FIELD, LIQUID_FIELD]
VALUE_FIELDS = NUM_FIELDS + BOOL_FIELDS
COLUMNS = ["dish"] + VALUE_FIELDS + ["model"]

# Few-shot anchors (per 100 g). Nutrients: medians of the VDD rows matched to each dish
# (only nutrients VDD measures, so no fiber/sugar). serving_temperature_c and liquid_pct
# are rough approximations (VDD has neither). These dishes are excluded from validation.
FEWSHOT = {
    "phở bò": dict(calories_kcal=70, protein_g=4.0, fat_g=1.6, carbohydrates_g=10.6,
                   sodium_mg=288, potassium_mg=54, calcium_mg=14, iron_mg=0.64, zinc_mg=0.40,
                   magnesium_mg=5.5, vitamin_a_mcg=4.8, vitamin_c_mg=4.2,
                   serving_temperature_c=75, liquid_pct=60, is_soup_based=True),
    "bún chả": dict(calories_kcal=123, protein_g=4.7, fat_g=4.5, carbohydrates_g=14.6,
                    sodium_mg=389, potassium_mg=93, calcium_mg=25, iron_mg=0.61, zinc_mg=0.51,
                    magnesium_mg=15, vitamin_a_mcg=22.9, vitamin_c_mg=9.1,
                    serving_temperature_c=35, liquid_pct=20, is_soup_based=False),
    "xôi": dict(calories_kcal=231, protein_g=6.2, fat_g=3.6, carbohydrates_g=40.0,
                sodium_mg=75, potassium_mg=228, calcium_mg=23, iron_mg=1.13, zinc_mg=1.37,
                magnesium_mg=34.8, vitamin_a_mcg=0.3, vitamin_c_mg=0.7,
                serving_temperature_c=45, liquid_pct=0, is_soup_based=False),
    "nước mía": dict(calories_kcal=61, protein_g=0.05, fat_g=0.02, carbohydrates_g=15.4,
                     sodium_mg=0.8, potassium_mg=9.7, calcium_mg=1.0, iron_mg=0.05,
                     magnesium_mg=0.8, vitamin_a_mcg=1.0, vitamin_c_mg=0.6,
                     serving_temperature_c=5, liquid_pct=100, is_soup_based=False),
}

# --- VDD validation ---
# VDD column(s) for each nutrient. Where VDD has duplicate columns (Vietnamese/English
# labels, or OCR unit variants on the same scale), the first non-empty one is used.
VDD_COLS = {
    "calories_kcal":   ["Năng lượng (Kcal) per 100g"],
    "protein_g":       ["Chất đạm (g) per 100g"],
    "fat_g":           ["Chất béo (g) per 100g"],
    "carbohydrates_g": ["Chất bột đường (g) per 100g"],
    "sodium_mg":       ["Natri (mg) per 100g"],
    "potassium_mg":    ["Potassium (mg) per 100g", "Potassium (μg) per 100g"],
    "calcium_mg":      ["Canxi (mg) per 100g", "Calcium (mg) per 100g"],
    "iron_mg":         ["Sắt (mg) per 100g", "Iron (mg) per 100g"],
    "zinc_mg":         ["Kẽm (mg) per 100g", "Zinc (mg) per 100g"],
    "magnesium_mg":    ["Magie (mg) per 100g", "Magnesium (mg) per 100g"],
    "vitamin_a_mcg":   ["Vitamin A (μg) per 100g"],
    "vitamin_c_mg":    ["Vitamin C (mg) per 100g", "Vitamin C (g) per 100g"],
}
# Row-level match rule: a VDD row counts for a dish only if its name IS the dish or
# STARTS WITH the dish name as whole words ("phở gà trộn" -> "phở gà": kept;
# "chè xoài" -> "xoài": dropped). Exceptions by VDD row name:
VDD_ROW_BLOCK = ["sữa tươi trân châu", "nước chanh leo"]        # pass the rule but are other drinks
VDD_ROW_ALLOW = {"gà chiên": ["set cánh, đùi gà chiên mắm"]}     # fail the rule but are the dish

# --- USDA validation (rows with status "ok") ---
# Hand-checked "ok" rows whose USDA match is a different food:
USDA_EXCLUDE = [
    "sữa tươi",       # matched mashed potato made with milk
    "gà chiên",       # matched fried rice with chicken
    "bánh flan",      # matched dry flan mix (powder)
    "chè đậu đen",    # matched savory black bean soup
    "cà phê sữa đá",  # matched iced latte with non-dairy milk
    "bánh chưng",     # matched a sweet glutinous rice cake
    "trà đá",         # matched sweetened bottled green tea
    "chôm chôm",      # matched with canned, syrup pack
    "măng cụt",       # matched with canned, syrup pack
]
# ======================= END CONFIG =======================

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=TIMEOUT, max_retries=0)

SYSTEM_PROMPT = (
    "You are a nutrition database assistant with expert knowledge of Vietnamese "
    "street food, home cooking and drinks. You output only valid JSON."
)

USER_TEMPLATE = """Estimate nutrition per 100 g of the PREPARED dish or drink as typically served in Vietnam (for drinks, per 100 ml). Think about the typical recipe and ingredients first, then give realistic values.

Rules:
- Values must differ between dishes according to their real ingredients. Do not reuse the same numbers for different dishes.
- Use null (not 0) for any nutrient you are not reasonably sure about. Use 0 only when the true value is essentially zero.
- Keys per dish: {keys}
- "serving_temperature_c": typical temperature in degrees Celsius of the dish at the moment it is eaten or drunk (NOT the cooking temperature). Scale guide: hot soup ~75, warm dish ~50, room temperature ~28, chilled ~8, iced drink ~4, frozen dessert ~-5. Use null if unsure.
- "liquid_pct": percentage (0-100) of the served weight that is free liquid (broth, soup, drink) as opposed to solids. Examples: iced tea ~100, phở ~60, cháo ~80, bánh mì 0. Use null if unsure.
- "is_soup_based": true only if the dish is served mainly in broth or liquid (e.g. phở, cháo, canh). Dry noodles with a side of broth, rice dishes, drinks, desserts and snacks are false.
- The "dish" field must repeat the input name exactly.

Reference examples (per 100 g, nutrients from a Vietnamese food composition database; they show only the nutrients that database measures; use them to calibrate scale, not to copy):
{examples}

Dishes to estimate:
{dishes}

Return one JSON object: {{"results": [ {{"dish": "...", ...}}, ... ]}} with exactly one entry per dish, in the same order. No other text."""


class QuotaStop(Exception):
    """Raised when repeated 429s mean we should stop and retry later 
    as API key exceeds rate limit."""


class FatalAPIError(Exception):
    """Raised for 400/401/403/404: the request is rejected and retrying cannot fix it."""


# ---------------------- helpers ----------------------
def norm(s):
    """Normalize a dish name for matching (unicode form, case, whitespace)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip().casefold()


def to_num(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def to_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return {"true": True, "false": False}.get(x.strip().lower())
    return None


def list_models():
    """Print model IDs available to your key; copy one into MODEL_NAME."""
    for m in client.models.list().data:
        print(m.id)


def probe():
    """One cheap call to confirm key + model work and see which model answers."""
    r = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        max_tokens=200,  # thinking models need headroom, or content comes back empty
    )
    print("model:", r.model, "| finish:", r.choices[0].finish_reason,
          "| content:", repr(r.choices[0].message.content))


def build_prompt(batch):
    keys = ", ".join(["dish"] + VALUE_FIELDS)
    examples = json.dumps([{"dish": k, **v} for k, v in FEWSHOT.items()], ensure_ascii=False)
    return USER_TEMPLATE.format(
        keys=keys, examples=examples, dishes=json.dumps(batch, ensure_ascii=False)
    )


def parse_results(text):
    if not text:
        raise ValueError("empty response (model may have spent its budget on thinking)")
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in response")
    data = json.loads(m.group(0))
    return data["results"] if isinstance(data, dict) and "results" in data else data


def align_rows(batch, rows, model_used):
    """Match model output to input dishes (tolerant of case/accent-form changes)."""
    rows = [r for r in rows if isinstance(r, dict)]
    by_name = {norm(r.get("dish", "")): r for r in rows}
    out = []
    for i, d in enumerate(batch):
        r = by_name.get(norm(d))
        if r is None and len(rows) == len(batch):  # fall back to position
            r = rows[i]
        r = r or {}
        row = {"dish": d, "model": model_used}
        for k in NUM_FIELDS:
            row[k] = to_num(r.get(k))
        for k in BOOL_FIELDS:
            row[k] = to_bool(r.get(k))
        out.append(row)
    return out


def call_batch(batch):
    """Return rows for the batch, or None if it failed. Raises QuotaStop on repeated 429."""
    kwargs = dict(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(batch)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    if REASONING_EFFORT:
        kwargs["reasoning_effort"] = REASONING_EFFORT

    n429 = 0
    for attempt in range(1, RETRIES + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            rows = parse_results(resp.choices[0].message.content)
            return align_rows(batch, rows, getattr(resp, "model", None) or MODEL_NAME)
        except Exception as e:
            msg = str(e)
            status = getattr(e, "status_code", None)
            # Gemini's OpenAI-compatible layer can wrap a real 429/503 inside another
            # HTTP status, so classify by message text as well as by status code.
            rate_limited = (isinstance(e, RateLimitError) or status == 429
                            or re.search(r"\b429\b|RESOURCE_EXHAUSTED", msg) is not None)
            transient = (status in (500, 502, 503, 504)
                         or re.search(r"\b(502|503|504)\b|UNAVAILABLE|overloaded|"
                                      r"DEADLINE_EXCEEDED|high demand", msg, re.I) is not None)
            if status in (400, 401, 403, 404) and not rate_limited and not transient:
                raise FatalAPIError(f"HTTP {status}: {msg}")
            if rate_limited:
                n429 += 1
                print(f"  ! 429 rate limit ({n429}/{MAX_CONSECUTIVE_429}): {msg[:300]}")
                if n429 >= MAX_CONSECUTIVE_429:
                    raise QuotaStop(msg)
                time.sleep(RATE_LIMIT_WAIT)
            else:
                print(f"  ! attempt {attempt}/{RETRIES}: {type(e).__name__}: {msg[:200]}")
                time.sleep(15 * attempt)
    return None


def load_dishes():
    if DISHES_CSV and os.path.exists(DISHES_CSV):
        return list(dict.fromkeys(pd.read_csv(DISHES_CSV)["dish"].dropna().astype(str)))
    return DISHES_FALLBACK


def has_values(df):
    return df[NUTRIENTS].notna().any(axis=1)


# ------------------------ main ------------------------
def main(dishes=None, only=None):
    """
    Extract nutrition for dishes (default: load_dishes()). Resumes from OUT_PATH.
    only: restrict to a subset, e.g. the VDD overlap set for benchmarking.
    """
    dishes = list(dishes) if dishes is not None else load_dishes()
    if only is not None:
        keep = {norm(d) for d in only}
        dishes = [d for d in dishes if norm(d) in keep]

    if os.path.exists(OUT_PATH):
        shutil.copy(OUT_PATH, OUT_PATH + ".bak")
        old = pd.read_csv(OUT_PATH).reindex(columns=COLUMNS)
        results = old[has_values(old)].to_dict("records")
    else:
        results = []
    done = {norm(r["dish"]) for r in results}

    todo = [d for d in dishes if norm(d) not in done]
    print(f"{len(dishes) - len(todo)} done, {len(todo)} to go (model: {MODEL_NAME})")

    n_batches = -(-len(todo) // BATCH_SIZE)
    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i:i + BATCH_SIZE]
        print(f"Batch {i // BATCH_SIZE + 1}/{n_batches}: {batch}")
        try:
            rows = call_batch(batch)
        except QuotaStop:
            print("Stopping: quota/rate limit. Progress is saved; rerun later.")
            break
        except FatalAPIError as e:
            print(f"Stopping: request rejected, retrying will not help.\n{e}")
            break
        if rows is not None:
            results.extend(rows)
            pd.DataFrame(results, columns=COLUMNS).to_csv(OUT_PATH, index=False)
        time.sleep(SLEEP_BETWEEN)

    out = pd.DataFrame(results, columns=COLUMNS)
    out.to_csv(OUT_PATH, index=False)
    got = {norm(r["dish"]) for r in results if any(pd.notna(r.get(k)) for k in NUTRIENTS)}
    missing = [d for d in dishes if norm(d) not in got]
    print(f"Saved {len(out)} rows to {OUT_PATH}. Still missing: {missing if missing else 'none'}")
    return out


# --------------------- quality checks ---------------------
def sanity_checks(df):
    """Flag duplicate profiles, calories vs macros mismatch, odd temperatures, odd liquid_pct."""
    d = df.copy()
    d = d[has_values(d)]
    dup = d.duplicated(subset=NUTRIENTS, keep=False)
    est = 4 * d["protein_g"] + 4 * d["carbohydrates_g"] + 9 * d["fat_g"]
    off = (abs(est - d["calories_kcal"]) / d["calories_kcal"]) > 0.35
    temp = d[TEMP_FIELD]
    odd_t = (temp < -25) | (temp > 100) if TEMP_FIELD in d else pd.Series(False, index=d.index)
    liq = d[LIQUID_FIELD] if LIQUID_FIELD in d else pd.Series(np.nan, index=d.index)
    odd_l = (liq < 0) | (liq > 100) | ((d["is_soup_based"] == True) & (liq < 30))  # noqa: E712
    print(f"Rows with values: {len(d)}")
    print(f"Duplicate nutrient profiles: {int(dup.sum())}")
    print(f"Calories vs macros off by >35%: {int(off.sum())}")
    print(f"Implausible serving temperature: {int(odd_t.sum())}")
    print(f"liquid_pct out of range, or soup with <30% liquid: {int(odd_l.sum())}")
    print("Null share per column:", d[VALUE_FIELDS].isna().mean().round(2).to_dict())
    return d[dup | off | odd_t | odd_l]


# --------------------- validation ---------------------
def vdd_row_matches(query, dish_vi):
    """True if a VDD row (dish_vi) is the dish `query` or a variant of it."""
    q, name = norm(query), norm(dish_vi)
    if name in {norm(b) for b in VDD_ROW_BLOCK}:
        return False
    if name in {norm(a) for a in VDD_ROW_ALLOW.get(q, [])}:
        return True
    return name == q or name.startswith(q + " ")


def load_vdd_reference(show=False):
    """Per-dish VDD median/min/max per 100 g, using only rows that match the dish."""
    vdd = pd.read_csv(VDD_PATH)
    vdd["_keep"] = [vdd_row_matches(q, d) for q, d in zip(vdd["query"], vdd["dish_vi"])]
    if show:
        for q, g in vdd.groupby("query"):
            kept = sorted(set(g.loc[g["_keep"], "dish_vi"]))
            dropped = sorted(set(g.loc[~g["_keep"], "dish_vi"]))
            print(f"{q:18s} kept {len(kept)}: {kept}" + (f"  | dropped: {dropped}" if dropped else ""))
    vdd = vdd[vdd["_keep"]]
    vals = pd.DataFrame({k: vdd[[c for c in cols if c in vdd]].bfill(axis=1).iloc[:, 0]
                         for k, cols in VDD_COLS.items()})
    vals["_q"] = vdd["query"].map(norm)
    grp = vals.groupby("_q")
    return grp.median(), grp.min(), grp.max()


def load_usda_reference(exclude=None):
    """USDA rows with status 'ok' minus hand-checked mismatches, indexed by normalized dish name."""
    exclude = USDA_EXCLUDE if exclude is None else exclude
    usda = pd.read_csv(USDA_PATH)
    usda = usda[(usda["status"] == "ok")
                & ~usda["vietnamese_name"].map(norm).isin({norm(x) for x in exclude})]
    return usda.assign(_k=usda["vietnamese_name"].map(norm)).drop_duplicates("_k").set_index("_k")


def benchmark_dishes():
    """Dishes from the candidate list that have a VDD or USDA reference (few-shot excluded)."""
    refs = set(load_vdd_reference()[0].index) | set(load_usda_reference().index)
    refs -= {norm(f) for f in FEWSHOT}
    return [d for d in load_dishes() if norm(d) in refs]


def _validation_subset(df, ref_index):
    sub = df[has_values(df)].assign(_k=lambda d: d["dish"].map(norm))
    sub = sub[sub["_k"].isin(ref_index) & ~sub["_k"].isin({norm(f) for f in FEWSHOT})]
    return sub.drop_duplicates("_k").set_index("_k")


def compare_with_vdd(df=None, margin=0.25, show_matches=False, details=False):
    """
    Benchmark against VDD per-100g values (row-level matching, few-shot dishes excluded).
    Prints correlation, median abs % error vs the VDD median, and the share of dishes
    inside VDD's min-max range (+/- margin). Returns the printed summary as a table;
    with details=True returns (summary, per-dish table).
    """
    df = df if df is not None else pd.read_csv(OUT_PATH)
    med, lo, hi = load_vdd_reference(show=show_matches)
    sub = _validation_subset(df, med.index)
    print(f"\nVDD: compared on {len(sub)} dishes (few-shot dishes excluded)\n")

    summary = []
    for k in VDD_COLS:
        x, ref = sub[k].astype(float), med.loc[sub.index, k]
        ok = x.notna().values & ref.notna().values & (ref.values != 0)
        if ok.sum() < 3:
            continue
        corr = np.corrcoef(x.values[ok], ref.values[ok])[0, 1]
        mape = np.median(np.abs(x.values[ok] - ref.values[ok]) / ref.values[ok])
        inside = ((x.values >= lo.loc[sub.index, k].values * (1 - margin)) &
                  (x.values <= hi.loc[sub.index, k].values * (1 + margin)))[ok].mean()
        print(f"{k:16s} n={ok.sum():2d}  corr={corr:5.2f}  median abs % err={mape:5.0%}  in VDD range={inside:4.0%}")
        summary.append({"nutrient": k, "n": int(ok.sum()), "corr": f"{corr:.2f}",
                        "median abs % err": f"{mape:.0%}", "in VDD range": f"{inside:.0%}"})

    summary = pd.DataFrame(summary)

    if not details:
        return summary
    out = sub[["dish"] + NUTRIENTS].copy()
    for k in VDD_COLS:
        out[k + "_vdd"] = med.loc[sub.index, k].values
    return summary, out.reset_index(drop=True)


def compare_with_usda(df=None, exclude=None, details=False):
    """
    Benchmark against USDA values (already per 100 g) for rows with status 'ok', minus
    hand-checked mismatches. Prints Pearson and Spearman correlation, median absolute
    % error and median absolute error in the nutrient's own unit. Returns the printed
    summary as a table; with details=True returns (summary, per-dish table).
    """
    df = df if df is not None else pd.read_csv(OUT_PATH)
    ref = load_usda_reference(exclude)
    sub = _validation_subset(df, ref.index)
    print(f"USDA: compared on {len(sub)} dishes\n")

    summary = []
    for k in NUTRIENTS:
        if k not in ref.columns:
            continue
        x, r = sub[k].astype(float), ref.loc[sub.index, k].astype(float)
        ok = x.notna() & r.notna()
        if ok.sum() < 3:
            continue
        x, r = x[ok], r[ok]
        pearson = np.corrcoef(x, r)[0, 1]
        spearman = x.rank().corr(r.rank())
        nz = r != 0
        mape = np.median(np.abs(x[nz] - r[nz]) / r[nz]) if nz.any() else np.nan
        mae = np.median(np.abs(x - r))
        print(f"{k:16s} n={ok.sum():2d}  pearson={pearson:5.2f}  spearman={spearman:5.2f}  "
              f"median abs % err={mape:6.0%}  median abs err={mae:8.2f}")
        summary.append({"nutrient": k, "n": int(ok.sum()), "pearson": f"{pearson:.2f}",
                        "spearman": f"{spearman:.2f}", "median abs % err": f"{mape:.0%}",
                        "median abs err": f"{mae:.2f}"})

    summary = pd.DataFrame(summary)

    if not details:
        return summary
    out = sub[["dish"] + NUTRIENTS].copy()
    for k in NUTRIENTS:
        if k in ref.columns:
            out[k + "_usda"] = ref.loc[sub.index, k].values
    out["usda_food"] = ref.loc[sub.index, "matched_food"].values
    return summary, out.reset_index(drop=True)