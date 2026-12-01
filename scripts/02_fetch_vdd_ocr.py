"""
Step 2 - Fetch nutrient tables for Vietnamese dishes from the National Institute
of Nutrition (Viện Dinh Dưỡng, VDD):
https://viendinhduong.vn/vi/cong-cu-va-tien-ich/gia-tri-dinh-duong-mon-an

For each dish name: search, open each result, and read
  (a) the "Thành phần dinh dưỡng (Nutrients)" table -> one column per nutrient;
  (b) the serving size printed inside the dish image (ingredient weights, read
      with OCR) -> serving_g, plus optional per-100 g columns.

Setup:  pip install playwright pandas openpyxl rapidocr-onnxruntime pillow
        python -m playwright install chromium
"""

import asyncio
import io
import itertools
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from playwright.sync_api import sync_playwright

try:
    ROOT = Path(__file__).resolve().parent.parent     
except NameError:
    ROOT = Path.cwd().parent                          

URL = "https://viendinhduong.vn/vi/cong-cu-va-tien-ich/gia-tri-dinh-duong-mon-an"

# ======================= CONFIG =======================
# 1) DISH NAMES TO SEARCH  (one entry per dish; Vietnamese with accents works best)
#    These are searched IN ADDITION to the names in DISH_FILE.
#    Use DISHES = [] to search only the names from the file.
DISHES = []

# 2) (optional) read more dish names from a file: .csv, .xlsx or .txt (one name per line).
#    Set to None to use only the DISHES list above.
DISH_FILE = ROOT / "data" / "01_dish_candidates.csv"
#    For .csv / .xlsx only: which column holds the dish names?
#      a number -> column position, 0 = first column, file has NO header row
#      a text   -> column name from the header row, e.g. "dish"
DISH_FILE_COLUMN = "dish"

# 3) SITE FILTERS  -- text must match (part of) the option label on the site.
#    Leave "" for "Tất cả" (all).
GROUP  = ""                 # Nhóm/Group,  e.g. "Món canh", "Bánh đa, bún, phở"
ENERGY = ""                 # Energy,      e.g. "0 - 500", "500 - 1000", "Hơn 1000"
REGION = ""                 # Region,      e.g. "Hà Nội", "Hải Phòng", "Miền Bắc", "Chung toàn quốc"

# 4) HOW MANY RESULTS TO KEEP PER DISH (results skipped for having no serving
#    size do not count).  None = keep all; 1 = only the first.
MAX_RESULTS_PER_DISH = None

# 5) NAME FILTER (case-insensitive).
#    "off"      = keep every result the site returns
#    "contains" = result name must contain the search text  ("miến gà" keeps "Miến gà trộn")
#    "equals"   = result name must be exactly the search text
NAME_MATCH = "contains"

# 6) SERVING SIZE (read from the picture)
ONLY_WITH_SERVING_SIZE = True   # True = skip results whose picture shows no readable serving size
ADD_PER_100G = True             # add "<nutrient> per 100g" columns (value x 100 / serving_g)
SAVE_IMAGES = False             # True = save each dish picture to SERVING_IMAGE_DIR to check the OCR
SERVING_IMAGE_DIR = ROOT / "data" / "serving_images"

# 7) OUTPUT
OUTPUT_FILE = ROOT / "data" / "02_nutrition_results_vdd_ocr.csv"   # ".csv" or ".xlsx"
ERROR_SCREENSHOT_DIR = ROOT / "data" / "errors"                 # screenshots of failed searches
SAVE_PROGRESS = True        # True = rewrite OUTPUT_FILE after every dish, so a crash never loses results
CONVERT_NUMBERS = True      # "9,5" -> 9.5 and "1.364" -> 1364 (Vietnamese number format)

# 8) BROWSER / TIMING
HEADLESS = True             # set False to watch the browser (useful for debugging)
DELAY_SECONDS = 1.0         # pause between requests -- please keep it polite
TIMEOUT_MS = 20000
# ======================= END CONFIG ===================


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def safe_name(text):
    return re.sub(r"\W+", "_", text)


def parse_vn_number(s):
    """Vietnamese format: '.' = thousands, ',' = decimal. Returns float or None."""
    s = clean(s)
    if not s:
        return None
    try:
        return float(s.replace(".", "").replace(",", "."))
    except ValueError:
        return None


def to_number(s):
    v = parse_vn_number(s)
    if v is None:
        return clean(s) or None      # keep things like "vết" as text, blank -> None
    return int(v) if v.is_integer() else v


def set_select(scope, index, label):
    """Choose an option in the index-th <select> by (partial) label.
    Works for native selects and for select2-style widgets that hide the <select>."""
    if not label:
        return
    sel = scope.locator("select").nth(index)
    options = sel.locator("option").evaluate_all(
        "els => els.map(e => [e.value, e.textContent.trim()])")
    match = next((v for v, t in options if label.lower() in t.lower()), None)
    if match is None:
        raise ValueError(f"Option '{label}' not found. Available: {[t for _, t in options]}")
    sel.evaluate(
        """(el, v) => { el.value = v;
             el.dispatchEvent(new Event('input',  {bubbles: true}));
             el.dispatchEvent(new Event('change', {bubbles: true}));
             if (window.jQuery) window.jQuery(el).trigger('change'); }""", match)


def save_table(records, path):
    """Write records to .csv or .xlsx; creates the folder if needed.
    If saving fails (e.g. the file is open in Excel), writes a backup next to it."""
    path = Path(path)
    df = pd.DataFrame(records)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".xlsx":
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")  # BOM -> Excel shows Vietnamese correctly
        return df, path
    except Exception as e:
        backup = path.with_name(path.stem + "_backup.csv")
        try:
            df.to_csv(backup, index=False, encoding="utf-8-sig")
        except Exception:
            backup = Path.cwd() / (path.stem + "_backup.csv")
            df.to_csv(backup, index=False, encoding="utf-8-sig")
        print(f"  ! could not save to {path} ({e}) -> saved backup {backup}")
        return df, backup


# ----------------------------------------------------------------------------
# serving size from the picture (OCR)
# ----------------------------------------------------------------------------
_ocr_engine = None


def ocr_tokens(img_bytes):
    """OCR an image -> ([(text, x0, x1, y0, y1), ...], image_width)."""
    global _ocr_engine
    import numpy as np
    from PIL import Image
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if im.width < 1400:                       # small text -> upscale for better accuracy
        im = im.resize((im.width * 2, im.height * 2))
    result, _ = _ocr_engine(np.array(im))
    tokens = []
    for box, text, _score in (result or []):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        tokens.append((text.strip(), min(xs), max(xs), min(ys), max(ys)))
    return tokens, im.width


_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_HEADER = re.compile(r"\((?:g|kcal)\)", re.I)     # "Trọng lượng (g)" / "Năng lượng (Kcal)"


def parse_serving(tokens, img_w, listed_kcal):
    """Find the ingredient table in the OCR tokens and return (serving_g, problem).

    The picture has columns  [weight g | energy kcal]  (one pair per panel).
    We group numbers into columns, then check which columns add up to the dish's
    listed energy -> those are the kcal columns; the rest are the weights.
    If nothing adds up, the OCR is not trusted and we return (None, reason)."""
    headers = [t for t in tokens if _HEADER.search(t[0])]
    if not headers:
        return None, "no ingredient table in picture"
    header_bottom = max(t[4] for t in headers)
    nums = [(float(t[0].replace(",", ".")), t) for t in tokens
            if _NUM.fullmatch(t[0]) and t[3] >= header_bottom - 5]
    if not nums:
        return None, "no numbers under table header"

    nums.sort(key=lambda n: n[1][2])               # numbers are right-aligned -> cluster by right edge
    cols, tol_x = [], img_w * 0.02
    for v, t in nums:
        if cols and t[2] - cols[-1][-1][1][2] <= tol_x:
            cols[-1].append((v, t))
        else:
            cols.append([(v, t)])
    sums = [sum(v for v, _ in c) for c in cols]

    if listed_kcal is None:
        return None, "listed energy unknown"
    if len(cols) % 2:
        return None, f"odd number of columns ({len(cols)}) -> OCR unreliable"
    tol_k = max(1.5, 0.01 * listed_kcal)
    for combo in itertools.combinations(range(len(cols)), len(cols) // 2):
        if abs(sum(sums[i] for i in combo) - listed_kcal) <= tol_k:
            weights = [sums[i] for i in range(len(cols)) if i not in combo]
            return round(sum(weights), 1), None
    return None, "kcal in picture do not add up to listed energy"


_JS_FIND_IMG = """() => {
  const imgs = [...document.images].filter(i => i.complete && i.naturalWidth > 300);
  const right = imgs.filter(i => i.getBoundingClientRect().left > window.innerWidth * 0.35);
  right.sort((a, b) => b.naturalWidth * b.naturalHeight - a.naturalWidth * a.naturalHeight);
  return right.length ? (right[0].currentSrc || right[0].src) : null;
}"""


def get_serving_weight(page, listed_kcal, code):
    """Return (serving_g or None, problem or None)."""
    problem = "picture not found"
    for _ in range(2):                              # 2nd try in case the picture was still loading
        src = page.evaluate(_JS_FIND_IMG)
        if src:
            resp = page.request.get(urljoin(page.url, src), headers={"Referer": URL})
            if resp.ok:
                body = resp.body()
                if SAVE_IMAGES:
                    img_dir = Path(SERVING_IMAGE_DIR)
                    img_dir.mkdir(parents=True, exist_ok=True)
                    ext = Path(src.split("?")[0]).suffix or ".jpg"
                    (img_dir / (safe_name(code) + ext)).write_bytes(body)
                tokens, w = ocr_tokens(body)
                weight, problem = parse_serving(tokens, w, listed_kcal)
                if weight is not None:
                    return weight, None
        time.sleep(1.0)
    return None, problem


# ----------------------------------------------------------------------------
# website interaction
# ----------------------------------------------------------------------------
def run_search(page, dish):
    page.goto(URL, wait_until="networkidle")
    # the search form = the form that contains the dropdowns (avoids the header search box)
    form = page.locator("form").filter(has=page.locator("select"))
    scope = form.first if form.count() else page

    scope.locator("input[type=text], input[type=search], input:not([type])").first.fill(dish)
    set_select(scope, 0, GROUP)
    set_select(scope, 1, ENERGY)
    set_select(scope, 2, REGION)

    btn = scope.get_by_role("button", name="Tìm kiếm")
    (btn.first if btn.count() else scope.get_by_text("Tìm kiếm", exact=True).first).click()
    page.wait_for_selector("text=Tìm thấy", timeout=TIMEOUT_MS)
    page.wait_for_load_state("networkidle")


def read_nutrient_table(page):
    """Return {'Chất đạm (g)': 9.5, ...} from the nutrient table."""
    table = page.locator("table").filter(has_text="Thành phần dinh dưỡng").first
    table.locator("tbody tr").first.wait_for(timeout=TIMEOUT_MS)
    rows = table.locator("tbody tr").evaluate_all(
        "trs => trs.map(tr => [...tr.querySelectorAll('td')].map(td => td.innerText.trim()))")
    nutrients = {}
    for cells in rows:
        if len(cells) < 4:          # skip group/header-style rows
            continue
        _, name, value, unit = cells[:4]
        col = f"{clean(name)} ({clean(unit)})" if clean(unit) else clean(name)
        base, n = col, 2
        while col in nutrients:     # guard against duplicate nutrient names
            col, n = f"{base} #{n}", n + 1
        nutrients[col] = to_number(value) if CONVERT_NUMBERS else clean(value)
    return nutrients


def scrape_dish(page, dish):
    run_search(page, dish)
    results_table = (page.locator("table").filter(has_text="Mã số")
                     .filter(has_text="Món ăn").first)
    rows = results_table.locator("tbody tr")
    n = rows.count()
    print(f"  site returned {n} result(s)")

    out = []
    for i in range(n):
        if MAX_RESULTS_PER_DISH is not None and len(out) >= MAX_RESULTS_PER_DISH:
            break
        cells = rows.nth(i).locator("td").all_inner_texts()
        if len(cells) < 4:
            continue
        code = clean(cells[1])
        name_lines = [clean(x) for x in cells[3].split("\n") if clean(x)]
        name_vi = name_lines[0] if name_lines else ""
        name_en = next((x.strip("()") for x in name_lines[1:] if x.startswith("(")), "")

        if NAME_MATCH == "contains" and dish.lower() not in name_vi.lower():
            continue
        if NAME_MATCH == "equals" and dish.lower() != name_vi.lower():
            continue

        m = re.search(r"([\d.,]+)\s*Kcal", cells[3], re.I)
        listed_kcal = parse_vn_number(m.group(1)) if m else None

        rows.nth(i).click()
        # wait until the right-hand panel shows THIS dish ("Mã số: VPF-000257")
        page.wait_for_function("c => document.body.innerText.includes('Mã số: ' + c)",
                               arg=code, timeout=TIMEOUT_MS)
        time.sleep(0.5)  # let the table and picture finish re-rendering

        serving_g, problem = get_serving_weight(page, listed_kcal, code)
        if serving_g is None and ONLY_WITH_SERVING_SIZE:
            print(f"  - skipped {code} {name_vi}: {problem}")
            continue

        record = {
            "query": dish,
            "code": code,
            "region_code": code.split("-")[0],
            "dish_vi": name_vi,
            "dish_en": name_en,
            "group": clean(cells[2].split("\n")[0]),
            "serving_g": serving_g,
        }
        nutrients = read_nutrient_table(page)
        record.update(nutrients)
        if ADD_PER_100G and serving_g:
            for k, v in nutrients.items():
                if isinstance(v, (int, float)):
                    record[f"{k} per 100g"] = round(v * 100 / serving_g, 3)
        print(f"  + kept {code} {name_vi}  (serving {serving_g} g)")
        out.append(record)
        time.sleep(DELAY_SECONDS)
    return out


def load_dishes():
    dishes = list(DISHES)
    if DISH_FILE:
        path = Path(DISH_FILE)
        suffix = path.suffix.lower()
        if suffix in (".csv", ".xlsx", ".xls"):
            by_position = isinstance(DISH_FILE_COLUMN, int)
            header = None if by_position else 0
            if suffix == ".csv":
                # utf-8-sig drops the BOM that Excel adds when saving "CSV UTF-8"
                table = pd.read_csv(path, header=header, encoding="utf-8-sig", dtype=str)
            else:
                table = pd.read_excel(path, header=header, dtype=str)
            if not by_position and DISH_FILE_COLUMN not in table.columns:
                raise SystemExit(f"Column '{DISH_FILE_COLUMN}' not in {path.name}. "
                                 f"Columns found: {list(table.columns)}")
            column = table.iloc[:, DISH_FILE_COLUMN] if by_position else table[DISH_FILE_COLUMN]
            dishes += column.dropna().astype(str).tolist()
        else:  # plain text, one dish per line
            with open(path, encoding="utf-8-sig") as f:
                dishes += [ln.strip() for ln in f if ln.strip()]
    return list(dict.fromkeys(clean(d) for d in dishes if clean(d)))  # dedupe, keep order


def main():
    dishes = load_dishes()
    if not dishes:
        raise SystemExit("No dishes given -- fill in DISHES or DISH_FILE at the top of the file.")
    print(f"{len(dishes)} dish name(s) to search. Output -> {OUTPUT_FILE}\n")

    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=HEADLESS)
        page = browser.new_page()
        page.set_default_timeout(TIMEOUT_MS)
        for k, dish in enumerate(dishes, 1):
            print(f"[{k}/{len(dishes)}] Searching: {dish}")
            try:
                records.extend(scrape_dish(page, dish))
            except Exception as e:
                print(f"  ! failed: {e}")
                try:
                    err_dir = Path(ERROR_SCREENSHOT_DIR)
                    err_dir.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(err_dir / f"error_{safe_name(dish)}.png"))
                except Exception:
                    pass
            if SAVE_PROGRESS and records:
                save_table(records, OUTPUT_FILE)
            time.sleep(DELAY_SECONDS)
        browser.close()

    if not records:
        print("Nothing extracted. Try HEADLESS = False, SAVE_IMAGES = True, "
              "or ONLY_WITH_SERVING_SIZE = False, and check the error screenshots.")
        return None

    df, saved_to = save_table(records, OUTPUT_FILE)
    print(f"\nSaved {len(df)} rows x {len(df.columns)} columns to {saved_to}")
    return df


def run():
    """Works as a plain script AND inside Jupyter (where Playwright's sync API
    must run in its own thread)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return main()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(main).result()


if __name__ == "__main__":
    df = run()
    if df is not None:
        print(df.head())