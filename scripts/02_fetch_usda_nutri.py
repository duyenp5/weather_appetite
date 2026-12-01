"""
Step 2 - Fetch reference nutrient values from USDA FoodData Central for the candidate dishes.

Matching logic per dish:
    1. If the row has an fdc_id, fetch that exact USDA food (no search).
    2. Otherwise, search USDA with the Vietnamese name (accents removed).
    3. If nothing relevant is found, search with the English name.
Only generic USDA foods are searched (Foundation, SR Legacy, Survey/FNDDS); branded
products are excluded (see ALLOW_BRANDED).

Setup:
    Free API key: https://fdc.nal.usda.gov/api-key-signup.html
    export USDA_API_KEY="your_key"   (falls back to DEMO_KEY, which is heavily rate-limited)
"""

import os
import re
import time
import unicodedata

import pandas as pd
import requests
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent.parent   
except NameError:                                     
    ROOT = Path.cwd().parent 

# ======================= CONFIG =======================
IN_PATH = ROOT / "data" / "01_dish_candidates.csv"     # path to your input CSV
OUT_PATH = ROOT / "data" / "02_nutrition_results_usda.csv"   # where results will be saved

# Input column names. None = 1st column is Vietnamese, 2nd is English.
# An optional column named "fdc_id" pins an exact USDA food (skips the search).
VI_COL = "dish"
EN_COL = "english_name"


# Due to frequent rate limits, set RESUME = True to retry only the "error" searches
# while keeping the "ok"/"no_match" rows already in OUTPUT_PATH.
# Keep it False after changing matching settings, so every row is recomputed.
RESUME = False

# The key is read from the USDA_API_KEY environment variable. Do not paste a key here.
API_KEY = os.getenv("USDA_API_KEY", "DEMO_KEY")
# ======================= END CONFIG ===================

SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"

# Fraction of query words that must appear (as whole words) in the USDA food name.
# Vietnamese: strict, because USDA rarely knows Vietnamese words and fuzzy hits are junk.
VI_MIN_COVERAGE = 1.0
EN_MIN_COVERAGE = 0.8
# Accent-free Vietnamese words collide with other languages ("Du du" -> "Port du Salut"),
# so a Vietnamese query must have at least this many words to be trusted. Set to 1 to disable.
VI_MIN_TOKENS = 2
# Branded = supermarket products (often junk for generic dishes). Off by default.
ALLOW_BRANDED = False

# FDC nutrient ID -> output column name (values are per 100 g)
NUTRIENTS = {
    1008: "calories_kcal",
    1003: "protein_g",
    1004: "fat_g",
    1005: "carbohydrates_g",
    1079: "fiber_g",
    2000: "sugar_g",
    1093: "sodium_mg",
    1092: "potassium_mg",
    1087: "calcium_mg",
    1089: "iron_mg",
    1095: "zinc_mg",
    1090: "magnesium_mg",
    1106: "vitamin_a_mcg",   # Vitamin A, RAE
    1162: "vitamin_c_mg",
}
OUTPUT_NUTRIENT_COLS = list(NUTRIENTS.values())

# Some Foundation foods report energy under Atwater IDs instead of 1008
ENERGY_FALLBACK_IDS = (2047, 2048)

# Best sources for prepared dishes first, Branded as last resort
# Tie-breaker only: the best-scoring name match wins first, then this order decides.
DATA_TYPE_PRIORITY = ["Foundation", "SR Legacy", "Survey (FNDDS)", "Branded"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def remove_accents(text: str) -> str:
    """'Phở bò Đà Lạt' -> 'Pho bo Da Lat'. Handles đ/Đ, which NFD doesn't decompose."""
    if not isinstance(text, str):
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())  # collapse whitespace


STOPWORDS = {"with", "and", "in", "of", "the", "a", "an", "or", "w", "ns", "nfs",
             "fresh", "hot", "cold", "vietnamese", "style", "homemade"}  # words USDA names rarely carry


def word_list(text: str) -> list[str]:
    """Ordered, lowercase, accent-free words with filler removed and naive plural strip."""
    words = re.findall(r"[a-z0-9]+", remove_accents(text).lower())
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w
            for w in words if w not in STOPWORDS]


def tokens(text: str) -> set[str]:
    return set(word_list(text))


def score_match(query: str, description: str) -> tuple[float, int]:
    """(coverage of query words found in the USDA name, number of extra words in the USDA name)."""
    q_words, d_words = word_list(query), word_list(description)
    q, d = set(q_words), set(d_words)
    if not q or not d_words:
        return 0.0, 99
    # USDA names start with the main food ("Rice, fried, with chicken", "Potato, mashed, ...").
    # If that first word isn't in our query, it's a different food that merely shares words.
    if d_words[0] not in q:
        return 0.0, 99
    extra = len(d - q)
    # plain produce: prefer the raw item over baked/candied/nectar versions
    if "raw" in d and len(q) <= 2:
        extra -= 2
    return len(q & d) / len(q), extra


def search_food(query: str, data_types: list[str], page_size: int = 25) -> list[dict]:
    """One API call covering several data types. Raises on persistent failure."""
    params = {
        "api_key": API_KEY,
        "query": query,
        "dataType": ",".join(data_types),
        "pageSize": page_size,
    }
    for attempt in range(4):
        resp = requests.get(SEARCH_URL, params=params, timeout=30)
        if resp.status_code == 429:  # rate limited: back off and retry
            wait = 2 ** attempt * 15
            print(f"   (rate limited, waiting {wait}s...)")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        remaining = resp.headers.get("X-RateLimit-Remaining")
        if remaining is not None and int(remaining) < 10:
            print(f"   (only {remaining} API requests left this hour)")
        return resp.json().get("foods", [])
    raise RuntimeError("Rate limited by USDA API (use your own API key / retry later)")


def fetch_by_id(fdc_id: int) -> dict:
    """Fetch one food directly by FDC ID (used when the input CSV pins an exact ID)."""
    url = f"https://api.nal.usda.gov/fdc/v1/food/{int(fdc_id)}"
    for attempt in range(4):
        resp = requests.get(url, params={"api_key": API_KEY}, timeout=30)
        if resp.status_code == 429:
            time.sleep(2 ** attempt * 15)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Rate limited by USDA API (use your own API key / retry later)")


def find_best_match(query: str, delay: float, allow_branded: bool, min_coverage: float):
    """
    Returns (food, coverage) or (None, 0). Among results whose names contain enough of the
    query words, picks the closest name (highest coverage, fewest extra words), then uses
    DATA_TYPE_PRIORITY as the tie-breaker. Fuzzy junk hits are rejected.
    """
    if not query:
        return None, 0.0

    groups = [[t for t in DATA_TYPE_PRIORITY if t != "Branded"]]
    if allow_branded:
        groups.append(["Branded"])

    for group in groups:
        foods = search_food(query, group)
        time.sleep(delay)
        scored = []
        for f in foods:
            cov, extra = score_match(query, f.get("description", ""))
            if cov >= min_coverage:
                dt = f.get("dataType")
                rank = DATA_TYPE_PRIORITY.index(dt) if dt in DATA_TYPE_PRIORITY else 99
                scored.append((-cov, extra, rank, f, cov))
        if scored:
            scored.sort(key=lambda s: s[:3])
            return scored[0][3], scored[0][4]
    return None, 0.0


def extract_nutrients(food: dict) -> dict:
    by_id = {}
    for n in food.get("foodNutrients", []):
        nid = n.get("nutrientId") or (n.get("nutrient") or {}).get("id")   # search vs detail format
        val = n.get("value") if n.get("value") is not None else n.get("amount")
        by_id[nid] = val
    values = {col: by_id.get(nid) for nid, col in NUTRIENTS.items()}

    if values["calories_kcal"] is None:
        for nid in ENERGY_FALLBACK_IDS:
            if by_id.get(nid) is not None:
                values["calories_kcal"] = by_id[nid]
                break
    return values


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def lookup_dish(vi_name: str, en_name: str, delay: float, fdc_id=None) -> dict:
    """Vietnamese (accent-free) first, then English. Errors never skip the English attempt."""
    food, matched_with, query_used, had_error, score = None, None, None, False, 0.0

    if fdc_id is not None and pd.notna(fdc_id) and str(fdc_id).strip():
        try:
            food = fetch_by_id(fdc_id)
            matched_with, query_used, score = "manual_fdc_id", str(int(float(fdc_id))), 1.0
        except Exception as e:
            had_error = True
            print(f"   [error] fdc_id {fdc_id}: {e}")
        attempts_skip = True
    else:
        attempts_skip = False

    vi_query = remove_accents(vi_name)
    if len(tokens(vi_query)) < VI_MIN_TOKENS:
        vi_query = ""  # too short/ambiguous to trust against USDA's fuzzy search
    attempts = [
        ("vietnamese", vi_query, False, VI_MIN_COVERAGE),
        ("english", remove_accents(en_name), ALLOW_BRANDED, EN_MIN_COVERAGE),
    ]
    for lang, query, allow_branded, coverage in attempts:
        if attempts_skip or not query:
            continue
        try:
            food, score = find_best_match(query, delay, allow_branded, coverage)
        except Exception as e:
            had_error = True
            print(f"   [error] {lang} query {query!r}: {e}")
            continue
        if food:
            matched_with, query_used = lang, query
            break

    status = "ok" if food else ("error" if had_error else "no_match")
    record = {
        "vietnamese_name": vi_name,
        "english_name": en_name,
        "status": status,
        "query_used": query_used,
        "matched_with": matched_with,
        "matched_food": food.get("description") if food else None,
        "match_score": round(score, 2) if food else None,   # 1.0 = every query word found
        "needs_review": bool(food) and (score < 1.0 or matched_with == "vietnamese"),
        "fdc_id": (food.get("fdcId") if food else None),
        "data_type": food.get("dataType") if food else None,
    }
    record.update(extract_nutrients(food) if food else {c: None for c in OUTPUT_NUTRIENT_COLS})
    return record


def process_dishes(input_csv: str, delay: float = 0.4) -> pd.DataFrame:
    df_in = pd.read_csv(input_csv, encoding="utf-8-sig")  # utf-8-sig handles Excel BOM

    vi_col = VI_COL or df_in.columns[0]
    en_col = EN_COL or df_in.columns[1]
    id_col = next((c for c in df_in.columns if c.strip().lower() == "fdc_id"), None)
    print(f"Using Vietnamese column: {vi_col!r} | English column: {en_col!r} | fdc_id column: {id_col!r}")
    if API_KEY == "DEMO_KEY":
        print("WARNING: using DEMO_KEY (30 requests/hour, 50/day). Most rows will error; use your own key.\n")

    # Resume: reuse finished rows from a previous run, only redo errors
    previous = {}
    if RESUME and os.path.exists(OUT_PATH):
        old = pd.read_csv(OUT_PATH, encoding="utf-8-sig")
        old = old[old["status"].isin(["ok", "no_match"])]
        previous = {(r["vietnamese_name"], r["english_name"]): r.to_dict() for _, r in old.iterrows()}
        print(f"RESUME: reusing {len(previous)} finished rows from {OUT_PATH}\n")

    records = []
    for i, row in df_in.iterrows():
        vi_name = row[vi_col] if pd.notna(row[vi_col]) else ""
        en_name = row[en_col] if pd.notna(row[en_col]) else ""
        fdc_id = row[id_col] if id_col else None

        if (vi_name, en_name) in previous:
            rec = previous[(vi_name, en_name)]
            print(f"[{i + 1}/{len(df_in)}] {vi_name} -> (kept from previous run)")
        else:
            rec = lookup_dish(vi_name, en_name, delay, fdc_id)
            shown = f"{rec['matched_with']}: {rec['matched_food']}" if rec["status"] == "ok" else rec["status"].upper()
            print(f"[{i + 1}/{len(df_in)}] {vi_name} / {en_name} -> {shown}")
        records.append(rec)

        if (i + 1) % 10 == 0:  # save progress as we go
            pd.DataFrame(records).to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    return pd.DataFrame(records)


if __name__ == "__main__":
    result = process_dishes(IN_PATH)
    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(result)} rows to {OUT_PATH}")
    print(result['status'].value_counts().to_string())