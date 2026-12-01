"""
Step 5 - Fetch monthly Google Trends interest for a list of dish names.

Edit the SETTINGS block below, then run:
    pip install pytrends pandas

Each keyword is requested on its own, once per region, over the whole period. Google picks
the resolution itself (monthly or weekly for long ranges); either way the script turns
it into one value per calendar month, weighting by days.

Keywords come from KEYWORDS_FILE plus anything typed into EXTRA_KEYWORDS or
REGIONAL_KEYWORDS. The CSV can also carry per-dish settings, so long lists stay out of
this script. Optional columns (blank cell = use the default):
    category      a Google Trends category number for that dish, e.g. 908 for fruits
    group         a label such as fruit / drink / dish, mapped through CATEGORY_BY_GROUP
    VN-HN, VN-SG  the term to search in that region, e.g. "bắp luộc" under VN-SG
Priority for the category: CATEGORY_BY_DISH > category column > group > CATEGORY. Already-fetched keywords are read from raw/ (same period only), so
adding a few keywords and re-running only sends requests for the new ones.

Category filter: CATEGORY limits a search to what Google classifies under that topic
(71 = Food & Drink). The purpose of filtering category is to handle irrelevant search results,
often caused by ambiguous (usually one-word) keywords in Vietnamese. Some examples: 
"táo"/"apple" may include "táo quân"/"Kitchen Gods", and "bưởi"/"pomelo" 
may include "dầu gội bưởi"/"pomelo shampoo". It also lowers volume, so expect more zero months. 
Changing the category rescales the series, so every dish needs a fresh pull (old cache isn't reused).

Automatic fallback (AUTO_FALLBACK): every dish is first searched under CATEGORY. A dish
that comes back too sparse in ANY region (more than SPARSE_ZERO_SHARE of months at zero)
is searched again with FALLBACK_CATEGORY (0 = no filter) in every region, and the fallback
is kept for that dish in all regions if it is less sparse. So one rule decides, the same
for every dish, and both cities always use the same category for a dish. Exceptions:
  * names shorter than FALLBACK_MIN_WORDS words (táo, cam, bia) are ambiguous without the
    filter, so they keep CATEGORY even when sparse;
  * categories set manually (CATEGORY_BY_DISH, CSV category column, group) are
    never changed automatically.
google_trends_coverage.csv records which category each dish ended with and why.

Outputs in OUT_DIR:
    google_trends_monthly.csv    dish, keyword, geo, category, category_rule, month, interest,
                          interest_in_year
                          dish    = the name from your list (the same in every region)
                          keyword = the term actually searched in that region
                          interest_in_year = interest / that year's average month x 100
                                    (100 = an average month for that dish in that year;
                                    empty for incomplete years or years with no searches)
    google_trends_coverage.csv   per dish x region: keyword, category used and why (category_rule),
                          months, zero_share (of the series kept), zero_share under the
                          default and the fallback category, usable (zero_share <= threshold)
    raw/                  every raw response, so a blocked run can be restarted

Reading the numbers
  * Interest is an index, not a count: 100 = that keyword's own peak in that region
    and period. Levels are NOT comparable between dishes or regions; compare each dish
    with itself over time.
  * Changing START_DATE / END_DATE / YEARS rescales every series, so pull all dishes
    with the same settings.
  * Low-volume dishes come back as mostly zeros. Check google_trends_coverage.csv first.
  * pytrends is unofficial and archived; Google often answers with HTTP 429. The script
    waits and retries. If it keeps failing, wait a few hours or raise SLEEP_SECONDS.
"""

# =========================== SETTINGS ===========================
import datetime as dt
import pathlib
import random
import re
import time
import unicodedata

import pandas as pd

from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent.parent     
except NameError:
    ROOT = Path.cwd().parent

KEYWORDS_FILE   = ROOT / "data" / "01_dish_candidates.csv"   # CSV with one dish name per row; None = use only the lists below
KEYWORD_COLUMN  = "dish"              # column holding the search terms
GEOS            = ["VN-HN", "VN-SG"]     # VN = whole country, VN-HN = Ha Noi, VN-SG = Ho Chi Minh City

# Extra dishes typed by hand, searched with the same word in every region.
EXTRA_KEYWORDS  = [
    # "bánh đúc",
]

# Regional names. Key = dish name (as in KEYWORDS_FILE, or a new one); value = the term
# to search in each region. A region not listed keeps the dish name. Matching is not
# case-sensitive. "a + b" asks Google for searches of a OR b, combined.
REGIONAL_KEYWORDS = {
     "Ngô luộc":        {"VN-HN": "ngô luộc",       "VN-SG": "bắp luộc"},
     "Đậu lạc luộc":    {"VN-HN": "lạc luộc",       "VN-SG": "đậu phộng luộc"},
     "Thịt heo luộc":   {"VN-HN": "thịt lợn luộc"},
     "Hột vịt lộn":     {"VN-HN": "trứng vịt lộn"},
     "Cà phê sữa đá":   {"VN-HN": "cà phê nâu + cà phê sữa đá"},
}

# Period: set END_DATE, then EITHER set START_DATE OR leave it None and use YEARS.
END_DATE        = "2025-12-31"           # "YYYY-MM-DD"; None = today
START_DATE      = "2016-01-01"           # "YYYY-MM-DD"; None = END_DATE minus YEARS
YEARS           = 10                      # length used when START_DATE is None

# Google Trends category. 0 = all searches (no filter). Food & Drink subcategories include
# 122 Cooking & Recipes, 276 Restaurants, 560 Non-Alcoholic Beverages, 916 Coffee & Tea,
# 908 Fruits & Vegetables, 906 Candy & Sweets, 277 Alcoholic Beverages, 404 Beer.
CATEGORY        = 71                     # 71 = Food & Drink
GROUP_COLUMN    = "group"                # CSV column with a dish group (optional)
CATEGORY_BY_GROUP = {                    # group label -> category; labels are not case-sensitive
    # "fruit": 908,                      # Fruits & Vegetables
    # "drink": 560,                      # Non-Alcoholic Beverages
}
CATEGORY_BY_DISH = {                     # optional per-dish override, e.g. a narrower category
    # "Táo": 908,
    # "Bia": 0,
}

# Automatic fallback for dishes that are too sparse under CATEGORY (see top of file).
AUTO_FALLBACK   = True
SPARSE_ZERO_SHARE = 0.30                 # "too sparse" = more than 30% of months at zero
FALLBACK_CATEGORY = 0                    # 0 = no filter
FALLBACK_MIN_WORDS = 2                   # one-word names keep CATEGORY (too ambiguous unfiltered)

DROP_PARTIAL_MONTHS = True               # drop first/last month if the period cuts through it
MIN_MONTHS_FOR_YEAR = 12                 # interest_in_year is left empty for years with fewer months
SLEEP_SECONDS   = 8                      # pause between requests (raise if you get 429s)
MAX_TRIES       = 6                      # retries per request before giving up
LANGUAGE        = "vi-VN"
TZ_OFFSET_MIN   = -420                   # minutes WEST of UTC; Vietnam (UTC+7) = -420
OUT_DIR         = ROOT / "data/trends"
# ================================================================


def period():
    end = dt.date.fromisoformat(END_DATE) if END_DATE else dt.date.today()
    if START_DATE:
        start = dt.date.fromisoformat(START_DATE)
    else:
        try:
            start = end.replace(year=end.year - YEARS)
        except ValueError:                           # 29 Feb
            start = end.replace(year=end.year - YEARS, day=28)
    if start >= end:
        raise ValueError(f"START_DATE {start} must be before END_DATE {end}")
    return start, end


def slug(s):
    s = unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    s = s.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()


def fetch(client, kw, geo, start, end, cache_dir, cat=0):
    """One request for one keyword, cached on disk. Returns a Series indexed by date."""
    tag = f"_cat{cat}" if cat else ""                # cat 0 keeps the old file names
    f = cache_dir / geo / f"{slug(kw)}_{start}_{end}{tag}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)["interest"]

    for attempt in range(1, MAX_TRIES + 1):
        try:
            client.build_payload([kw], cat=cat, timeframe=f"{start} {end}", geo=geo)
            df = client.interest_over_time()
            break
        except Exception as e:                       # 429s, resets, bad responses
            wait = 60 * attempt + random.uniform(0, 30)
            print(f"    {type(e).__name__}: waiting {wait:.0f}s (try {attempt}/{MAX_TRIES})")
            time.sleep(wait)
    else:
        raise RuntimeError(f"Gave up on '{kw}' in {geo}. Re-run later; finished requests are cached.")

    if df.empty:
        s = pd.Series(dtype=float, name="interest")
    else:
        if "isPartial" in df.columns:                # last point still being filled in
            df = df[~df["isPartial"].astype(bool)]
        s = df[kw].astype(float).rename("interest")
    s.index.name = "date"
    f.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(f)
    time.sleep(SLEEP_SECONDS + random.uniform(0, SLEEP_SECONDS / 2))
    return s


def to_monthly(s, start, end):
    """Any Google resolution -> one value per calendar month, weighted by days."""
    if s.empty:
        return s
    step = int(pd.Series(s.index).diff().dt.days.median()) if len(s) > 1 else 1
    if step >= 28:                                   # already monthly
        m = s.copy()
        m.index = m.index.to_period("M").to_timestamp()
    else:                                            # weekly or daily: spread over days, then average
        days = pd.date_range(s.index[0], s.index[-1] + pd.Timedelta(days=step - 1), freq="D")
        m = s.reindex(days).ffill(limit=step - 1).resample("MS").mean()
    if DROP_PARTIAL_MONTHS:
        first = pd.Timestamp(start).to_period("M").to_timestamp()
        last = pd.Timestamp(end).to_period("M").to_timestamp()
        if pd.Timestamp(start).day != 1:
            m = m[m.index > first]
        if pd.Timestamp(end) != last + pd.offsets.MonthEnd(0):
            m = m[m.index < last]
    return m.round(2)


def _cell(row, col):
    """A CSV cell as clean text, or None when the column is missing or the cell blank."""
    if col not in row or pd.isna(row[col]) or str(row[col]).strip() == "":
        return None
    return str(row[col]).strip()


def build_tasks():
    """-> list of (dish, geo, keyword, category, set_by_user) to fetch."""
    dishes, csv_cat, csv_geo = [], {}, {}
    if KEYWORDS_FILE:
        groups = {str(k).lower(): int(v) for k, v in CATEGORY_BY_GROUP.items()}
        for _, row in pd.read_csv(KEYWORDS_FILE, dtype=str).iterrows():
            d = _cell(row, KEYWORD_COLUMN)
            if not d:
                continue
            dishes.append(d)
            cat, grp = _cell(row, "category"), _cell(row, GROUP_COLUMN)
            if cat is not None:
                csv_cat[d.lower()] = int(float(cat))
            elif grp is not None and grp.lower() in groups:
                csv_cat[d.lower()] = groups[grp.lower()]
            for geo in GEOS:
                term = _cell(row, geo)
                if term:
                    csv_geo.setdefault(d.lower(), {})[geo] = term
    dishes += [str(k).strip() for k in EXTRA_KEYWORDS]
    dishes += list(REGIONAL_KEYWORDS)
    seen, unique = set(), []
    for d in dishes:                                 # de-duplicate, ignoring case
        if d and d.lower() not in seen:
            seen.add(d.lower())
            unique.append(d)
    regional = {k.lower(): v for k, v in REGIONAL_KEYWORDS.items()}
    by_dish = {k.lower(): int(v) for k, v in CATEGORY_BY_DISH.items()}
    tasks = []
    for geo in GEOS:
        for d in unique:
            k = d.lower()
            term = regional.get(k, {}).get(geo) or csv_geo.get(k, {}).get(geo) or d
            cat = by_dish.get(k, csv_cat.get(k, int(CATEGORY)))
            tasks.append((d, geo, term, cat, k in by_dish or k in csv_cat))
    return tasks


def zero_share(m):
    return round(float((m == 0).mean()), 2) if len(m) else 1.0


def add_interest_in_year(df):
    """interest / mean of that dish x region x year, x 100. Empty for incomplete or all-zero years."""
    year = df["month"].str[:4]
    g = df.groupby(["dish", "geo", year])["interest"]
    year_mean, n = g.transform("mean"), g.transform("size")
    df["interest_in_year"] = (df["interest"] / year_mean * 100).where(
        (n >= MIN_MONTHS_FOR_YEAR) & (year_mean > 0)).round(2)
    return df


def main():
    from pytrends.request import TrendReq
    client = TrendReq(hl=LANGUAGE, tz=TZ_OFFSET_MIN)

    start, end = period()
    tasks = build_tasks()
    out = pathlib.Path(OUT_DIR)
    n_dishes = len({t[0] for t in tasks})
    print(f"{n_dishes} dishes x {len(GEOS)} regions, {start} -> {end}: {len(tasks)} series "
          f"(already-cached ones are not re-requested)")

    # Pass 1: every dish x region with its own category.
    first = {}                                       # (dish, geo) -> monthly series
    for i, (dish, geo, kw, cat, _) in enumerate(tasks, 1):
        label = kw if kw == dish else f"{kw}  (for {dish})"
        print(f"[{geo}] {i}/{len(tasks)} {label}  [cat {cat}]")
        first[dish, geo] = to_monthly(fetch(client, kw, geo, start, end, out / "raw", cat), start, end)
        if first[dish, geo].empty:
            print("    no data (search volume too low)")

    # Pass 2: dishes too sparse in any region -> try FALLBACK_CATEGORY in every region.
    by_dish = {}
    for t in tasks:
        by_dish.setdefault(t[0], []).append(t)
    chosen = {}                                      # dish -> (category, rule, series per geo)
    fallback_zero = {}
    for dish, ts in by_dish.items():
        cat, user_set = ts[0][3], ts[0][4]
        worst = max(zero_share(first[dish, t[1]]) for t in ts)
        rule = "set by you" if user_set else "default"
        series = {t[1]: first[dish, t[1]] for t in ts}
        short = min(len(t[2].split()) for t in ts) < FALLBACK_MIN_WORDS
        if (AUTO_FALLBACK and worst > SPARSE_ZERO_SHARE and not user_set
                and cat != FALLBACK_CATEGORY):
            if short:
                rule = "default (sparse, name too short for fallback)"
            else:
                print(f"fallback: {dish} is sparse under cat {cat} "
                      f"(worst region {worst:.0%} zero months), trying cat {FALLBACK_CATEGORY}")
                fb = {t[1]: to_monthly(fetch(client, t[2], t[1], start, end, out / "raw",
                                             FALLBACK_CATEGORY), start, end) for t in ts}
                for g, m in fb.items():
                    fallback_zero[dish, g] = zero_share(m)
                if max(fallback_zero[dish, g] for g in fb) < worst:
                    cat, series = FALLBACK_CATEGORY, fb
                    rule = f"fallback (sparse under {ts[0][3]})"
                else:
                    rule = "default (fallback not better)"
        chosen[dish] = (cat, rule, series)

    rows, report = [], []
    for dish, ts in by_dish.items():
        cat, rule, series = chosen[dish]
        for _, geo, kw, first_cat, _ in ts:
            m = series[geo]
            z = zero_share(m)
            report.append({"dish": dish, "geo": geo, "keyword": kw, "category": cat,
                           "category_rule": rule, "months": len(m), "zero_share": z,
                           "zero_share_default": zero_share(first[dish, geo]),
                           "zero_share_fallback": fallback_zero.get((dish, geo)),
                           "usable": z <= SPARSE_ZERO_SHARE})
            if not m.empty:
                rows.append(pd.DataFrame({"dish": dish, "keyword": kw, "geo": geo, "category": cat,
                                          "category_rule": rule,
                                          "month": m.index.strftime("%Y-%m"), "interest": m.values}))

    out.mkdir(parents=True, exist_ok=True)
    if rows:
        monthly = add_interest_in_year(pd.concat(rows, ignore_index=True))
        monthly.to_csv(out / "google_trends_monthly.csv", index=False)
        print("wrote", out / "google_trends_monthly.csv")
    rep = pd.DataFrame(report)
    rep.to_csv(out / "google_trends_coverage.csv", index=False)
    print("\nCategory used per dish:")
    print(rep.drop_duplicates("dish")["category_rule"].value_counts().to_string())
    print(f"\nNot usable (more than {SPARSE_ZERO_SHARE:.0%} zero months):")
    print(rep[~rep["usable"]].sort_values("zero_share", ascending=False)
          [["dish", "geo", "keyword", "category", "zero_share"]].to_string(index=False))


if __name__ == "__main__":
    main()