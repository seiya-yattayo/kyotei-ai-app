import gzip
import json
import os
import re
import time
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from curl_cffi import requests as http_requests

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

JST = timezone(timedelta(hours=9))
BUNDLE_PATH = "kyotei_v50_bundle.json.gz"
STATE_PATH = "notified_state.json"
HISTORY_PATH = "bet_history.json"

BUDGET = int(os.environ.get("BUDGET", "10000"))
MIN_PTS = int(os.environ.get("MIN_PTS", "3"))
MAX_PTS = int(os.environ.get("MAX_PTS", "8"))
MIN_DIFF_MIN = int(os.environ.get("MIN_DIFF_MIN", "2"))
MAX_DIFF_MIN = int(os.environ.get("MAX_DIFF_MIN", "11"))
WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
TEST_MODE = os.environ.get("TEST_MODE", "false").lower() == "true"

JCD_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}

GRADE_MAP = {"A1": 4.0, "A2": 3.0, "B1": 2.0, "B2": 1.0}
PTS_MAP = {1: 10.0, 2: 8.0, 3: 6.0, 4: 4.0, 5: 2.0, 6: 1.0}
RACE_CLASS_LABELS = {0: "一般", 1: "予選", 2: "特賞・選抜", 3: "準優勝戦", 4: "優勝戦"}

PRIOR_W1 = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.10, 5: 0.06, 6: 0.02}
PRIOR_W2 = {1: 0.73, 2: 0.39, 3: 0.34, 4: 0.27, 5: 0.19, 6: 0.08}
PRIOR_W3 = {1: 0.83, 2: 0.58, 3: 0.54, 4: 0.47, 5: 0.36, 6: 0.22}
DEFAULT_PROF = [
    0.0, 0.0, 0.0, 0.0, 0.167, 0.500,
    0.17, 0.045, 0.0, 0.08, 0.05, 0.025, 0.0,
]
DEFAULT_V4_RACER = [0.55, 0.20, 0.14, 0.22, 0.55, 0.14, 0.06, 0.06, 0.25]
DEFAULT_V4_JCD = [0.55, 0.03, 0.18]
CAT_BASE = {"jcd", "v5_race_class"}

HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.boatrace.jp/",
}


def _get_soup(url: str, timeout: int = 12, retries: int = 2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = http_requests.get(url, headers=HEADERS, impersonate="chrome", timeout=timeout)
            r.raise_for_status()
            return BeautifulSoup(r.content, "lxml")
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5)
    raise last_err


def _to_float(s, default=np.nan):
    if s is None:
        return default
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else default


def classify_race_name(name: str) -> int:
    s = str(name)
    if "優勝戦" in s and "準" not in s:
        return 4
    if "準優" in s:
        return 3
    if any(k in s for k in ("ドリーム", "DR", "選抜", "特選", "特賞", "記者", "企画", "特別")):
        return 2
    if "予選" in s:
        return 1
    return 0


def load_v50_bundle():
    with gzip.open(BUNDLE_PATH, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    combos_120 = bundle["combos_120"]
    combos_tuples = [(int(c[0]) - 1, int(c[2]) - 1, int(c[4]) - 1) for c in combos_120]
    pairs_30 = [(i, j) for i in range(6) for j in range(6) if i != j]
    pair_to_row = {p: idx for idx, p in enumerate(pairs_30)}
    cal = bundle.get("calibration", {"t1": 1.0, "t2": 1.0, "t3": 1.0})

    return {
        "m1": lgb.Booster(model_str=bundle["models"]["m1"]),
        "m2": lgb.Booster(model_str=bundle["models"]["m2"]),
        "m3": lgb.Booster(model_str=bundle["models"]["m3"]),
        "t1": float(cal.get("t1", 1.0)),
        "t2": float(cal.get("t2", 1.0)),
        "t3": float(cal.get("t3", 1.0)),
        "cols_1st": bundle["feature_cols_1st"],
        "cols_2nd": bundle["feature_cols_2nd"],
        "cols_3rd": bundle["feature_cols_3rd"],
        "base_cols_2": bundle["base_cols_2nd"],
        "base_cols_3": bundle["base_cols_3rd"],
        "combos_120": combos_120,
        "combos_tuples": combos_tuples,
        "pairs_30": pairs_30,
        "pair_to_row": pair_to_row,
        "racer_cols": bundle["profiles"]["racer_cols"],
        "prof_racer": bundle["profiles"]["racer"],
        "prof_course": bundle["profiles"]["course"],
        "prof_jcd": bundle["profiles"]["jcd"],
        "prof_racer_v4": bundle["profiles"]["racer_v4"],
        "prof_jcd_v4": bundle["profiles"]["jcd_v4"],
    }


def fetch_today_venues(hd: str):
    soup = _get_soup(f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}")
    jcds = set()
    for a in soup.find_all("a", href=True):
        m = re.search(r"jcd=(\d{2})", a["href"])
        if m and ("racelist" in a["href"] or "raceindex" in a["href"]):
            jcd = int(m.group(1))
            if 1 <= jcd <= 24:
                jcds.add(jcd)
    return sorted(jcds)


def fetch_venue_deadlines(hd: str, jcd: int):
    soup = _get_soup(f"https://www.boatrace.jp/owpc/pc/race/raceindex?jcd={jcd:02d}&hd={hd}")
    deadlines = {}
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) >= 2:
            m_r = re.match(r"^\s*(\d{1,2})R\s*$", tds[0].get_text(strip=True))
            m_t = re.search(r"(\d{1,2}:\d{2})", tds[1].get_text(strip=True))
            if m_r and m_t:
                deadlines[int(m_r.group(1))] = m_t.group(1)
    return deadlines


def fetch_racelist(hd: str, jcd: int, rno: int):
    soup = _get_soup(f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd:02d}&hd={hd}")
    r_title_el = soup.select_one("h3.title16_titleDetail__add2020")
    raw_title = r_title_el.get_text(" ", strip=True) if r_title_el else ""
    race_name = re.sub(r"\s*\d{3,4}m\s*", "", raw_title).strip() or "一般"
    race_class = classify_race_name(race_name)

    day_in_series = 3
    day_label = ""
    for idx_t, li in enumerate(soup.select("ul.tab2_tabs li"), 1):
        cls = li.get("class", [])
        if "is-active2" in cls or "is-active" in cls:
            t_txt = li.get_text(" ", strip=True)
            if "初日" in t_txt:
                day_in_series, day_label = 1, "初日"
            elif "最終日" in t_txt:
                day_in_series, day_label = min(max(idx_t, 4), 7), "最終日"
            else:
                m_d = re.search(r"(\d+)日目", t_txt)
                if m_d:
                    day_in_series = int(m_d.group(1))
                    day_label = f"{day_in_series}日目"
            break

    deadline = ""
    for table in soup.find_all("table"):
        if "締切予定時刻" in table.get_text(" ", strip=True):
            rows = table.find_all("tr")
            if len(rows) >= 2:
                times = re.findall(r"\d{1,2}:\d{2}", rows[1].get_text(" ", strip=True))
                if len(times) >= rno:
                    deadline = times[rno - 1]
                    break

    tbodies = soup.select("tbody.is-fs12")
    if len(tbodies) < 6:
        raise ValueError("出走表取得不可")

    boats = []
    for idx, tb in enumerate(tbodies[:6], 1):
        trs = tb.find_all("tr")
        tds = trs[0].find_all("td") if trs else []
        if len(tds) < 8:
            raise ValueError("出走表解析失敗")

        fs11 = tds[2].select("div.is-fs11")
        id_grade_txt = fs11[0].get_text(" ", strip=True) if len(fs11) >= 1 else ""
        m_id = re.search(r"(\d{4})", id_grade_txt)
        m_gr = re.search(r"(A1|A2|B1|B2)", id_grade_txt)
        age_w_txt = fs11[1].get_text(" ", strip=True) if len(fs11) >= 2 else ""
        m_age = re.search(r"(\d{2})歳", age_w_txt)
        m_wgt = re.search(r"(\d{2}\.\d)kg", age_w_txt)

        def nums_in(td):
            return [float(x) for x in re.findall(r"\d+\.\d+", td.get_text(" ", strip=True))]

        nat, loc, mot, boa = nums_in(tds[4]), nums_in(tds[5]), nums_in(tds[6]), nums_in(tds[7])
        cur_ranks = []
        if len(trs) >= 4:
            for td in trs[3].find_all("td"):
                t = unicodedata.normalize("NFKC", td.get_text(strip=True))
                if re.match(r"^[1-6]$", t):
                    cur_ranks.append(int(t))
                elif t in ("F", "L", "転", "落", "欠", "妨", "エ", "失", "沈"):
                    cur_ranks.append(6)

        boats.append({
            "boat_no": idx,
            "racer_id": int(m_id.group(1)) if m_id else -1,
            "grade": GRADE_MAP.get(m_gr.group(1) if m_gr else "B1", 2.0),
            "age": float(m_age.group(1)) if m_age else 35.0,
            "weight": float(m_wgt.group(1)) if m_wgt else 52.0,
            "nat_win": nat[0] if len(nat) >= 1 else 4.5,
            "nat_2ren": nat[1] if len(nat) >= 2 else 30.0,
            "loc_win": loc[0] if len(loc) >= 1 else (nat[0] if len(nat) >= 1 else 4.5),
            "loc_2ren": loc[1] if len(loc) >= 2 else (nat[1] if len(nat) >= 2 else 30.0),
            "motor_2ren": mot[0] if len(mot) >= 1 else 33.0,
            "boat_2ren": boa[0] if len(boa) >= 1 else 33.0,
            "cur_ranks": cur_ranks,
        })

    return {
        "deadline": deadline,
        "race_name": race_name,
        "race_class": race_class,
        "day_in_series": day_in_series,
        "day_label": day_label or f"{day_in_series}日目",
        "boats": boats,
    }


def fetch_beforeinfo(hd: str, jcd: int, rno: int):
    soup = _get_soup(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}")
    bf = {
        "bf_ok": False, "wind_speed": 2.0, "wave_height": 2.0, "wind_num": 17,
        "boats": {
            b: {
                "exhibit": np.nan, "tilt": -0.5, "parts": 0.0, "parts_ring": 0.0,
                "parts_cnt": 0.0, "ex_course": float(b), "ex_st": np.nan, "ex_f": 0.0, "ex_l": 0.0,
            }
            for b in range(1, 7)
        },
    }
    ex_valid_cnt = 0
    for idx, tb in enumerate(soup.select("tbody.is-fs12")[:6], 1):
        tr0 = tb.find("tr")
        tds = tr0.find_all("td") if tr0 else []
        if len(tds) >= 8:
            ex_val = _to_float(tds[4].get_text(strip=True), np.nan)
            if not np.isnan(ex_val) and 6.0 <= ex_val <= 8.0:
                bf["boats"][idx]["exhibit"] = ex_val
                ex_valid_cnt += 1
            tilt_val = _to_float(tds[5].get_text(strip=True), -0.5)
            bf["boats"][idx]["tilt"] = tilt_val if not np.isnan(tilt_val) else -0.5
            items = [li.get_text(strip=True) for li in tds[7].find_all("li") if li.get_text(strip=True)]
            if not items:
                raw_p = tds[7].get_text(" ", strip=True)
                if raw_p and raw_p not in ("-", "－"):
                    items = [x for x in re.split(r"[\s ]+", raw_p) if x]
            if items:
                p_txt = " ".join(items)
                bf["boats"][idx]["parts"] = 1.0
                bf["boats"][idx]["parts_cnt"] = float(len(items))
                bf["boats"][idx]["parts_ring"] = 1.0 if ("リング" in p_txt or "ﾘﾝｸﾞ" in p_txt) else 0.0

    course_cnt = 0
    for c_idx, div in enumerate(soup.select("div.table1_boatImage1")[:6], 1):
        num_el = div.select_one("span.table1_boatImage1Number")
        tim_el = div.select_one("span.table1_boatImage1Time")
        if not num_el:
            continue
        m_b = re.search(r"([1-6])", num_el.get_text(strip=True))
        if not m_b:
            continue
        bno = int(m_b.group(1))
        bf["boats"][bno]["ex_course"] = float(c_idx)
        course_cnt += 1
        if tim_el:
            t_txt = tim_el.get_text(strip=True).upper()
            if "F" in t_txt:
                bf["boats"][bno]["ex_f"] = 1.0
                bf["boats"][bno]["ex_st"] = -abs(_to_float(t_txt, 0.02))
            elif "L" in t_txt:
                bf["boats"][bno]["ex_l"] = 1.0
                bf["boats"][bno]["ex_st"] = 1.0
            else:
                val = _to_float(t_txt, np.nan)
                if not np.isnan(val):
                    bf["boats"][bno]["ex_st"] = val

    weather_box = soup.select_one("div.weather1")
    if weather_box:
        w_txt = weather_box.get_text(" ", strip=True)
        m_wind = re.search(r"風速\s*(\d+(?:\.\d+)?)\s*m", w_txt)
        m_wave = re.search(r"波高\s*(\d+(?:\.\d+)?)\s*cm", w_txt)
        if m_wind:
            bf["wind_speed"] = float(m_wind.group(1))
        if m_wave:
            bf["wave_height"] = float(m_wave.group(1))
        for el in weather_box.select("p.weather1_bodyUnitImage"):
            for cls in el.get("class", []):
                m_wn = re.match(r"^is-wind(\d+)$", cls)
                if m_wn and 1 <= int(m_wn.group(1)) <= 17:
                    bf["wind_num"] = int(m_wn.group(1))

    bf["bf_ok"] = (ex_valid_cnt >= 5 and course_cnt >= 5)
    return bf


def fetch_odds3t(hd: str, jcd: int, rno: int):
    soup = _get_soup(f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd:02d}&hd={hd}")
    tbody = soup.select_one("tbody.is-p3-0")
    if tbody is None:
        for tb in soup.find_all("tbody"):
            if len(tb.find_all("tr")) == 20:
                tbody = tb
                break
    if tbody is None:
        return {}
    trs = tbody.find_all("tr")
    if len(trs) < 20:
        return {}

    odds = {}
    cur_second = [0] * 6
    for row_idx, tr in enumerate(trs[:20]):
        tds = tr.find_all("td")
        if row_idx % 4 == 0:
            if len(tds) < 18:
                continue
            for first in range(1, 7):
                base = (first - 1) * 3
                s2_txt, s3_txt, od_txt = (
                    tds[base].get_text(strip=True),
                    tds[base + 1].get_text(strip=True),
                    tds[base + 2].get_text(strip=True),
                )
                if s2_txt.isdigit():
                    cur_second[first - 1] = int(s2_txt)
                if s3_txt.isdigit() and cur_second[first - 1]:
                    val = _to_float(od_txt, np.nan)
                    if not np.isnan(val) and val > 0:
                        odds[f"{first}-{cur_second[first - 1]}-{int(s3_txt)}"] = val
        else:
            if len(tds) < 12:
                continue
            for first in range(1, 7):
                base = (first - 1) * 2
                s3_txt, od_txt = tds[base].get_text(strip=True), tds[base + 1].get_text(strip=True)
                if s3_txt.isdigit() and cur_second[first - 1]:
                    val = _to_float(od_txt, np.nan)
                    if not np.isnan(val) and val > 0:
                        odds[f"{first}-{cur_second[first - 1]}-{int(s3_txt)}"] = val
    return odds


def fetch_raceresult(hd: str, jcd: int, rno: int):
    url = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd:02d}&hd={hd}"
    try:
        soup = _get_soup(url, timeout=10, retries=1)
    except Exception:
        return None

    if "データがありません" in soup.get_text(" ", strip=True):
        return None

    results_3t = []
    for tb in soup.find_all("tbody"):
        trs = tb.find_all("tr")
        if not trs:
            continue
        first_tds = trs[0].find_all("td")
        if not first_tds:
            continue
        if unicodedata.normalize("NFKC", first_tds[0].get_text(strip=True)) != "3連単":
            continue

        for tr in trs:
            rows_num = tr.select("div.numberSet1_row")
            pay_els = tr.select("span.is-payout1")
            for idx_r, r_el in enumerate(rows_num):
                nums = [
                    unicodedata.normalize("NFKC", s.get_text(strip=True))
                    for s in r_el.select("span.numberSet1_number")
                ]
                nums = [n for n in nums if re.match(r"^[1-6]$", n)]
                if len(nums) != 3:
                    continue
                combo = f"{nums[0]}-{nums[1]}-{nums[2]}"
                pay = 0
                if idx_r < len(pay_els):
                    p_str = unicodedata.normalize("NFKC", pay_els[idx_r].get_text(strip=True))
                    m_p = re.search(r"(\d[\d,]*)", p_str)
                    if m_p:
                        pay = int(m_p.group(1).replace(",", ""))
                if pay > 0:
                    results_3t.append({"combo": combo, "payout": pay})
        if results_3t:
            break

    if not results_3t:
        return None

    refund_boats = []
    for table in soup.find_all("table"):
        if "返還" in table.get_text(" ", strip=True):
            tb = table.find("tbody")
            if tb:
                for sp in tb.select("span.numberSet1_number"):
                    d = unicodedata.normalize("NFKC", sp.get_text(strip=True))
                    if re.match(r"^[1-6]$", d) and d not in refund_boats:
                        refund_boats.append(d)
            if refund_boats:
                break

    return {"results_3t": results_3t, "refund_boats": refund_boats}


def predict_v50(eng, jcd: int, rno: int, rl: dict, bf: dict):
    ws = float(bf["wind_speed"])
    wn = int(bf.get("wind_num", 17))
    if ws <= 0.0 or wn < 1 or wn > 16:
        wtail_cos, wcross_sin = 0.0, 0.0
        wind_dir_label = "無風" if ws <= 0.0 else "風向不明"
    else:
        theta = (wn - 5) * (2.0 * np.pi / 16.0)
        wtail_cos, wcross_sin = float(np.cos(theta)), float(np.sin(theta))
        wind_dir_label = "追い風" if wtail_cos >= 0.70 else ("向かい風" if wtail_cos <= -0.70 else "横風")

    wtail_spd, wcross_spd = wtail_cos * ws, wcross_sin * ws
    r_cls = int(rl["race_class"])
    day_in = int(np.clip(rl["day_in_series"], 1, 7))

    feat = {
        "jcd": int(jcd), "rno": float(rno), "wind_speed": ws, "wave_height": float(bf["wave_height"]),
        "v5_race_class": r_cls, "v5_day_in_series": float(day_in), "v5_is_day1": 1.0 if day_in == 1 else 0.0,
        "v5_wind_tail_cos": wtail_cos, "v5_wind_cross_sin": wcross_sin,
        "v5_wind_tail_spd": wtail_spd, "v5_wind_cross_spd": wcross_spd,
        "v5_strong_tail": max(wtail_spd - 2.5, 0.0), "v5_strong_head": max(-wtail_spd - 2.5, 0.0),
    }

    rids = []
    b_cur_rate = np.full(6, 5.2, dtype=np.float32)
    b_out_qual = np.zeros(6, dtype=np.float32)

    for bi, b_info in enumerate(rl["boats"]):
        b, rid = b_info["boat_no"], b_info["racer_id"]
        rids.append(rid)
        b_bf = bf["boats"][b]
        ex_crs = b_bf["ex_course"] if not np.isnan(b_bf["ex_course"]) else float(b)
        pc = int(np.clip(round(ex_crs), 1, 6))

        for k in ("age", "weight", "grade", "nat_win", "nat_2ren", "loc_win", "loc_2ren", "motor_2ren", "boat_2ren"):
            feat[f"b{b}_{k}"] = float(b_info[k])

        feat[f"b{b}_exhibit"] = float(b_bf["exhibit"])
        feat[f"b{b}_ex_course"] = float(ex_crs)
        feat[f"b{b}_ex_cdiff"] = float(ex_crs - b)
        feat[f"b{b}_ex_st"] = float(b_bf["ex_st"])
        feat[f"b{b}_ex_f"] = float(b_bf["ex_f"])
        feat[f"b{b}_ex_l"] = float(b_bf["ex_l"])
        feat[f"b{b}_tilt"] = float(b_bf["tilt"])
        feat[f"b{b}_parts"] = float(b_bf["parts"])
        feat[f"b{b}_parts_ring"] = float(b_bf["parts_ring"])
        feat[f"b{b}_parts_cnt"] = float(b_bf["parts_cnt"])

        for col_name, val in zip(eng["racer_cols"], eng["prof_racer"].get(str(rid), DEFAULT_PROF)):
            feat[f"b{b}_{col_name}"] = float(val)

        cn, cw1, cw2, cw3, cst, cst_cnt = eng["prof_course"].get(f"{rid}_{pc}", [0, 0, 0, 0, 0.0, 0])
        m_crs = 8.0
        feat[f"b{b}_p_crs_n"] = float(cn)
        feat[f"b{b}_p_crs_win1"] = (cw1 + m_crs * PRIOR_W1[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_win2"] = (cw2 + m_crs * PRIOR_W2[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_win3"] = (cw3 + m_crs * PRIOR_W3[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_st"] = (cst + 4.0 * 0.17) / (cst_cnt + 4.0)
        jn, jw3 = eng["prof_jcd"].get(f"{rid}_{jcd}", [0, 0])
        feat[f"b{b}_p_jcd_3ren"] = (jw3 + 10.0 * 0.50) / (jn + 10.0)

        ranks = b_info.get("cur_ranks", [])
        runs = len(ranks)
        if runs > 0:
            pts_sum = sum(PTS_MAP.get(rk, 2.0) for rk in ranks)
            ren3_cnt = sum(1 for rk in ranks if rk <= 3)
            sm_rate = (pts_sum + 2.0 * 5.2) / (runs + 2.0)
            sm_ren3 = (ren3_cnt + 2.0 * 0.5) / (runs + 2.0)
            last_rk = float(ranks[-1])
            if runs >= 2:
                need = 6.0 * (runs + 1) - pts_sum
                need_pts = float(np.clip(need, -2.0, 15.0))
                out_q = 1.0 if (r_cls == 1 and runs >= 3 and need > 10.5) else 0.0
            else:
                need_pts, out_q = 6.0, 0.0
        else:
            sm_rate, sm_ren3, last_rk, need_pts, out_q = 5.2, 0.5, 3.5, 6.0, 0.0

        b_cur_rate[bi], b_out_qual[bi] = sm_rate, out_q
        feat[f"v5_b{b}_cur_runs"] = float(runs)
        feat[f"v5_b{b}_cur_rate"] = float(sm_rate)
        feat[f"v5_b{b}_cur_ren3"] = float(sm_ren3)
        feat[f"v5_b{b}_cur_last"] = float(last_rk)
        feat[f"v5_b{b}_need_pts"] = float(need_pts)
        feat[f"v5_b{b}_out_qual"] = float(out_q)

    rate_mean = float(np.mean(b_cur_rate))
    feat["v5_b1_rate_vs_avg"] = float(b_cur_rate[0] - rate_mean)
    feat["v5_b1_rate_vs_max26"] = float(b_cur_rate[0] - np.max(b_cur_rate[1:]))
    feat["v5_race_rate_std"] = float(np.std(b_cur_rate))
    feat["v5_sum_out_qual"] = float(np.sum(b_out_qual))
    for bi in range(6):
        feat[f"v5_b{bi + 1}_rate_diff"] = float(b_cur_rate[bi] - rate_mean)

    ex_arr = np.array([feat[f"b{b}_exhibit"] for b in range(1, 7)], dtype=np.float64)
    win_arr = np.array([feat[f"b{b}_nat_win"] for b in range(1, 7)], dtype=np.float64)
    mot_arr = np.array([feat[f"b{b}_motor_2ren"] for b in range(1, 7)], dtype=np.float64)
    est_arr = np.array([feat[f"b{b}_ex_st"] for b in range(1, 7)], dtype=np.float64)
    ex_min = np.nanmin(ex_arr) if not np.all(np.isnan(ex_arr)) else np.nan
    win_mean, mot_mean = np.nanmean(win_arr), np.nanmean(mot_arr)
    est_mean = np.nanmean(est_arr) if not np.all(np.isnan(est_arr)) else np.nan

    for i, b in enumerate(range(1, 7)):
        feat[f"b{b}_ex_diff_min"] = ex_arr[i] - ex_min if not np.isnan(ex_arr[i]) and not np.isnan(ex_min) else np.nan
        feat[f"b{b}_win_diff_avg"] = win_arr[i] - win_mean
        feat[f"b{b}_mot_diff_avg"] = mot_arr[i] - mot_mean
        feat[f"b{b}_est_diff_avg"] = est_arr[i] - est_mean if not np.isnan(est_arr[i]) and not np.isnan(est_mean) else np.nan

    has_move = 1.0 if sum(abs(feat[f"b{b}_ex_cdiff"]) for b in range(1, 7)) > 0 else 0.0
    feat["race_ex_has_move"] = has_move
    feat["race_max_tilt"] = max(feat[f"b{b}_tilt"] for b in range(1, 7))
    feat["race_sum_parts"] = sum(feat[f"b{b}_parts"] for b in range(1, 7))
    feat["race_sum_f90"] = sum(feat[f"b{b}_p_f_90d"] for b in range(1, 7))
    feat["b1_win_vs_max26"] = win_arr[0] - np.nanmax(win_arr[1:])
    feat["b1_ex_vs_min26"] = ex_arr[0] - np.nanmin(ex_arr[1:]) if not np.isnan(ex_arr[0]) and not np.all(np.isnan(ex_arr[1:])) else np.nan

    ex_crs_v = np.array([feat[f"b{b}_ex_course"] for b in range(1, 7)], dtype=np.float64)
    win_v = np.where(np.isnan(win_arr), 4.5, win_arr)
    ex_v = np.where(np.isnan(ex_arr), 6.80, ex_arr)
    mot_v = np.where(np.isnan(mot_arr), 33.0, mot_arr)
    st_v = np.array([feat[f"b{b}_p_avg_st"] for b in range(1, 7)], dtype=np.float64)
    est_v = np.where(np.isnan(est_arr), 0.17, est_arr)
    f90_v = np.array([feat[f"b{b}_p_f_90d"] for b in range(1, 7)], dtype=np.float64)
    cw1_v = np.array([feat[f"b{b}_p_crs_win1"] for b in range(1, 7)], dtype=np.float64)
    tilt_v = np.array([feat[f"b{b}_tilt"] for b in range(1, 7)], dtype=np.float64)

    course_order = np.argsort(ex_crs_v + np.arange(6, dtype=np.float64) * 0.01)
    boat_pos = np.argsort(course_order)
    c_win, c_ex, c_st, c_est = win_v[course_order], ex_v[course_order], st_v[course_order], est_v[course_order]
    c_f90, c_cw1, c_tilt = f90_v[course_order], cw1_v[course_order], tilt_v[course_order]

    feat.update({
        "c1_boat_idx": float(course_order[0]), "c1_is_b1": 1.0 if course_order[0] == 0 else 0.0,
        "c1_win": float(c_win[0]), "c1_cw1": float(c_cw1[0]), "c1_st": float(c_st[0]), "c1_f90": float(c_f90[0]),
        "c2_st": float(c_st[1]), "c2_f90": float(c_f90[1]), "c2_win": float(c_win[1]),
        "c3_st": float(c_st[2]), "c4_st": float(c_st[3]), "c4_tilt": float(c_tilt[3]),
        "c1_win_vs_c2": float(c_win[0] - c_win[1]), "c1_win_vs_max26": float(c_win[0] - np.max(c_win[1:])),
        "c1_st_vs_c2": float(c_st[0] - c_st[1]), "c1_ex_vs_c2": float(c_ex[0] - c_ex[1]),
        "c2_wall_weak": float((c_st[1] - c_st[2]) + 0.03 * c_f90[1]),
        "c3_st_adv_c2": float(c_st[1] - c_st[2]), "c3_ex_adv_c2": float(c_ex[1] - c_ex[2]),
        "c4_st_adv_c3": float(c_st[2] - c_st[3]), "c4_ex_adv_c3": float(c_ex[2] - c_ex[3]),
        "c4_st_adv_in3": float(np.mean(c_st[:3]) - c_st[3]), "c4_ex_adv_in3": float(np.mean(c_ex[:3]) - c_ex[3]),
        "c4_est_adv_c3": float(c_est[2] - c_est[3]), "c5_st_adv_c4": float(c_st[3] - c_st[4]),
        "dash_vs_slow_st": float(np.mean(c_st[:3]) - np.mean(c_st[3:])),
        "dash_vs_slow_ex": float(np.mean(c_ex[:3]) - np.mean(c_ex[3:])),
        "in3_f90_sum": float(np.sum(c_f90[:3])), "race_win_std": float(np.std(win_v)),
    })

    win_rank = np.argsort(np.argsort(-win_v)) + 1
    ex_rank = np.argsort(np.argsort(ex_v)) + 1
    mot_rank = np.argsort(np.argsort(-mot_v)) + 1
    st_rank = np.argsort(np.argsort(st_v)) + 1
    for b_i in range(6):
        b, pos = b_i + 1, int(boat_pos[b_i])
        in_b, out_b = int(course_order[max(pos - 1, 0)]), int(course_order[min(pos + 1, 5)])
        feat[f"b{b}_st_vs_inner"] = float(st_v[b_i] - st_v[in_b]) if pos > 0 else 0.0
        feat[f"b{b}_est_vs_inner"] = float(est_v[b_i] - est_v[in_b]) if pos > 0 else 0.0
        feat[f"b{b}_ex_vs_inner"] = float(ex_v[b_i] - ex_v[in_b]) if pos > 0 else 0.0
        feat[f"b{b}_inner_f90"] = float(f90_v[in_b]) if pos > 0 else 0.0
        feat[f"b{b}_st_vs_outer"] = float(st_v[b_i] - st_v[out_b]) if pos < 5 else 0.0
        feat[f"b{b}_win_rank"], feat[f"b{b}_ex_rank"] = float(win_rank[b_i]), float(ex_rank[b_i])
        feat[f"b{b}_mot_rank"], feat[f"b{b}_st_rank"] = float(mot_rank[b_i]), float(st_rank[b_i])

    jv = eng["prof_jcd_v4"].get(str(jcd), DEFAULT_V4_JCD)
    r_vecs = [eng["prof_racer_v4"].get(str(rid), DEFAULT_V4_RACER) for rid in rids]
    c1_v, c2_v, c3_v, c4_v, c5_v, c6_v = [r_vecs[int(course_order[i])] for i in range(6)]
    feat.update({
        "v4_jcd_in_rate": float(jv[0]), "v4_jcd_wind_drop": float(jv[1]), "v4_jcd_man_rate": float(jv[2]),
        "v4_jcd_wind_risk": float(jv[1] * max(ws - 3.0, 0.0)),
        "v4_c1_nige": float(c1_v[0]), "v4_c1_2nd": float(c1_v[1]),
        "v4_c1_sashirare": float(c1_v[2]), "v4_c1_makurare": float(c1_v[3]),
        "v4_c2_nigashi": float(c2_v[4]), "v4_c2_sashi": float(c2_v[5]),
        "v4_c3_makuri": float(c3_v[6]), "v4_c3_msashi": float(c3_v[7]),
        "v4_c4_makuri": float(c4_v[6]), "v4_c4_msashi": float(c4_v[7]),
        "v4_c5_out_ren": float(c5_v[8]), "v4_c6_out_ren": float(c6_v[8]),
        "v4_in_wall_score": float(c1_v[0] * c2_v[4]), "v4_sashi_threat": float(c2_v[5] * c1_v[2]),
        "v4_makuri_threat_c3": float(c3_v[6] * (1.0 - c2_v[4]) * c1_v[3]),
        "v4_makuri_threat_c4": float(c4_v[6] * c1_v[3]),
        "v4_c1_remain_prob": float(c1_v[0] + c1_v[1]),
        "v4_dash_attack_sum": float(c3_v[6] + c3_v[7] + c4_v[6] + c4_v[7]),
    })

    boat_nige = np.array([rv[0] for rv in r_vecs], dtype=np.float32)
    boat_makuri = np.array([rv[6] for rv in r_vecs], dtype=np.float32)
    boat_msashi = np.array([rv[7] for rv in r_vecs], dtype=np.float32)
    ref_crs, ref_win, ref_st = ex_crs_v.astype(np.float32), win_v.astype(np.float32), st_v.astype(np.float32)
    ref_ex = np.array([0.0 if np.isnan(feat[f"b{b}_ex_diff_min"]) else feat[f"b{b}_ex_diff_min"] for b in range(1, 7)], dtype=np.float32)
    eps = 1e-12

    X1 = pd.DataFrame([{c: feat.get(c, np.nan) for c in eng["cols_1st"]}])
    for c in eng["cols_1st"]:
        X1[c] = X1[c].astype(np.int32 if c in CAT_BASE else np.float32)
    p1 = np.power(np.clip(eng["m1"].predict(X1)[0], eps, 1.0), eng["t1"])
    p1 /= p1.sum()

    base2 = {c: feat.get(c, np.nan) for c in eng["base_cols_2"]}
    rows2 = []
    for w1 in range(6):
        r = dict(base2)
        c1 = float(ref_crs[w1])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1.0 if c1 <= 1.5 else 0.0, "cond_w1_kado": 1.0 if c1 >= 3.5 else 0.0,
            "cond_w1_nige": float(boat_nige[w1]), "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]), "cond_w1_cur_rate": float(b_cur_rate[w1]),
        })
        rows2.append(r)
    X2 = pd.DataFrame(rows2)[eng["cols_2nd"]]
    for c in eng["cols_2nd"]:
        X2[c] = X2[c].astype(np.int32 if c in (CAT_BASE | {"cond_w1"}) else np.float32)
    p2_raw = np.clip(eng["m2"].predict(X2), eps, 1.0)
    p2_cond = np.zeros((6, 6), dtype=np.float64)
    for w1 in range(6):
        row = p2_raw[w1].copy()
        row[w1] = 0.0
        row = np.where(row > 0, np.power(row, eng["t2"]), 0.0)
        p2_cond[w1] = row / max(row.sum(), eps)

    base3 = {c: feat.get(c, np.nan) for c in eng["base_cols_3"]}
    rows3 = []
    for w1, w2 in eng["pairs_30"]:
        r = dict(base3)
        c1, c2 = float(ref_crs[w1]), float(ref_crs[w2])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1.0 if c1 <= 1.5 else 0.0, "cond_w1_kado": 1.0 if c1 >= 3.5 else 0.0,
            "cond_w1_nige": float(boat_nige[w1]), "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]), "cond_w1_cur_rate": float(b_cur_rate[w1]),
            "cond_w2": w2, "cond_pair12": w1 * 6 + w2, "cond_w2_course": c2,
            "cond_w2_win": float(ref_win[w2]), "cond_w2_cur_rate": float(b_cur_rate[w2]),
            "cond_c12_diff": c2 - c1,
        })
        rows3.append(r)
    X3 = pd.DataFrame(rows3)[eng["cols_3rd"]]
    for c in eng["cols_3rd"]:
        X3[c] = X3[c].astype(np.int32 if c in (CAT_BASE | {"cond_w1", "cond_w2", "cond_pair12"}) else np.float32)
    p3_raw = np.clip(eng["m3"].predict(X3), eps, 1.0)

    p120 = np.zeros(120, dtype=np.float64)
    for c_i, (i, j, k) in enumerate(eng["combos_tuples"]):
        row3 = p3_raw[eng["pair_to_row"][(i, j)]].copy()
        row3[i] = 0.0
        row3[j] = 0.0
        row3 = np.where(row3 > 0, np.power(row3, eng["t3"]), 0.0)
        p120[c_i] = p1[i] * p2_cond[i, j] * (row3[k] / max(row3.sum(), eps))
    p120 = np.clip(p120, eps, 1.0)
    p120 /= p120.sum()

    sorted_p = np.sort(p120)[::-1]
    order_str = "".join(str(int(b_i) + 1) for b_i in course_order)
    info = {
        "wind_dir_label": wind_dir_label,
        "has_move": int(has_move > 0.5),
        "order_str": order_str,
        "max_tilt": round(feat["race_max_tilt"], 1),
        "top1_prob": float(sorted_p[0]),
        "b1_prob": float(p1[0]),
    }
    return p1, p120, info


def calc_equal_portfolio(picks_df: pd.DataFrame, budget: int):
    picks = picks_df[picks_df["odds"].notna() & (picks_df["odds"] > 0)].copy().reset_index(drop=True)
    if len(picks) == 0:
        return None
    odds_arr = picks["odds"].values.astype(np.float64)
    prob_arr = picks["prob_ai"].values.astype(np.float64)
    hit_prob = float(prob_arr.sum())
    synth_odds = 1.0 / max(float(np.sum(1.0 / np.maximum(odds_arr, 1.0))), 1e-9)

    w = 1.0 / np.maximum(odds_arr, 1.0)
    w /= w.sum()
    raw = np.maximum(np.floor((budget * w) / 100.0) * 100.0, 100.0)
    while raw.sum() > budget and (raw > 100.0).any():
        raw[int(np.argmax(raw))] -= 100.0
    rem = int(budget - raw.sum())
    while rem >= 100:
        raw[int(np.argmin(raw * odds_arr))] += 100.0
        rem -= 100

    invest = int(raw.sum())
    picks["bet"] = raw.astype(int)
    picks["exp_return"] = (picks["bet"] * picks["odds"]).round(0).astype(int)
    weighted_ev = float(np.sum(picks["bet"].values * prob_arr * odds_arr) / max(invest, 1))
    return {
        "picks": picks,
        "n_pts": len(picks),
        "hit_prob": hit_prob,
        "synth_odds": synth_odds,
        "weighted_ev": weighted_ev,
        "invest": invest,
        "min_return": int(picks["exp_return"].min()),
    }


def select_v53_picks(top15: pd.DataFrame, info: dict):
    valid15 = top15[top15["odds"].notna() & (top15["odds"] > 0)].copy()
    if len(valid15) == 0:
        return None, "none", "オッズ未取得"

    top1_prob = float(info["top1_prob"])
    if top1_prob < 0.05:
        return None, "none", f"超混戦(AI1位{top1_prob*100:.1f}%)"

    reasons = []
    near_cands = []

    if top1_prob >= 0.16:
        cand_h = valid15[(valid15["rank"] <= 5) & (valid15["ev_ai"] >= 1.00) & (valid15["ev_ai"] <= 1.55)]
        hp_h = float(cand_h["prob_ai"].sum())
        if len(cand_h) >= MIN_PTS and hp_h >= 0.10:
            return calc_equal_portfolio(cand_h, BUDGET), "honmei", ""
        if len(cand_h) == 0:
            reasons.append("本命1-5位対象なし")
        elif len(cand_h) < MIN_PTS:
            reasons.append(f"本命{len(cand_h)}点({MIN_PTS}点未満)")
            near_cands = [f"{r['combo']}(EV{int(round(r['ev_ai']*100))}%)" for _, r in cand_h.iterrows()]
        else:
            reasons.append(f"本命合算{hp_h*100:.1f}%不足")
            near_cands = [f"{r['combo']}(EV{int(round(r['ev_ai']*100))}%)" for _, r in cand_h.iterrows()]

    cand_1 = valid15[
        valid15["combo"].str.startswith("1-")
        & (valid15["ev_ai"] >= 1.00)
        & (valid15["ev_ai"] <= 1.35)
    ].head(MAX_PTS)
    hp_1 = float(cand_1["prob_ai"].sum())
    if len(cand_1) >= MIN_PTS and hp_1 >= 0.15:
        return calc_equal_portfolio(cand_1, BUDGET), "head1", ""

    if len(cand_1) == 0:
        trap_1 = valid15[valid15["combo"].str.startswith("1-") & (valid15["ev_ai"] > 1.35)]
        if len(trap_1) > 0:
            reasons.append("1頭は135%超乖離のみ")
        else:
            reasons.append("1頭対象なし")
    elif len(cand_1) < MIN_PTS:
        reasons.append(f"{len(cand_1)}点のみ({MIN_PTS}点未満)")
        near_cands = [f"{r['combo']}(EV{int(round(r['ev_ai']*100))}%)" for _, r in cand_1.iterrows()]
    else:
        reasons.append(f"合算{hp_1*100:.1f}%不足")
        near_cands = [f"{r['combo']}(EV{int(round(r['ev_ai']*100))}%)" for _, r in cand_1.iterrows()]

    reason_str = " / ".join(reasons) if reasons else "条件外"
    if near_cands:
        reason_str += f" | 候補: {', '.join(near_cands)}"
    return None, "none", reason_str


def eval_picks_list_payout(picks_list: list, res_data: dict) -> dict:
    refund_set = set(res_data.get("refund_boats", []))
    win_map = {r["combo"]: int(r["payout"]) for r in res_data.get("results_3t", [])}

    invest = sum(int(p["bet"]) for p in picks_list)
    hit_pay = 0
    refund_amt = 0

    for p in picks_list:
        combo = str(p["combo"])
        bet_amt = int(p["bet"])
        if refund_set and any(b in refund_set for b in combo.split("-")):
            refund_amt += bet_amt
        elif combo in win_map:
            hit_pay += int(round((bet_amt / 100.0) * win_map[combo]))

    total_pay = hit_pay + refund_amt
    profit = total_pay - invest
    if hit_pay == 0 and refund_amt > 0 and refund_amt == invest:
        outcome = "refund"
    elif hit_pay > 0 and profit > 0:
        outcome = "plus"
    elif hit_pay > 0:
        outcome = "even_or_loss_hit"
    else:
        outcome = "miss"

    return {
        "invest": invest,
        "hit_pay": hit_pay,
        "refund_amt": refund_amt,
        "total_pay": total_pay,
        "profit": profit,
        "outcome": outcome,
    }


def load_history() -> list:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            return data["records"]
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def save_history(records: list):
    records.sort(key=lambda r: (r.get("hd", ""), r.get("deadline", "99:99"), r.get("jcd", 0), r.get("rno", 0)))
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, ensure_ascii=False, indent=2)
    gh_env = os.environ.get("GITHUB_ENV")
    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as f:
            f.write("HISTORY_UPDATED=true\n")


def settle_pending_history(records: list, now_jst: datetime) -> bool:
    """締切を過ぎた未確定レコードの結果を取得して損益を確定する"""
    hd_today = now_jst.strftime("%Y%m%d")
    now_hm = now_jst.hour * 60 + now_jst.minute
    updated = False

    for rec in records:
        if rec.get("status") == "settled":
            continue
        r_hd = str(rec.get("hd", ""))
        if not r_hd:
            continue

        # 3日以上前の中止レース等は無駄な通信を避ける
        try:
            rec_date = datetime.strptime(r_hd, "%Y%m%d").date()
            if (now_jst.date() - rec_date).days > 3:
                continue
        except Exception:
            continue

        # 当日分は締切3分経過後から確認
        if r_hd == hd_today:
            try:
                hh, mm = map(int, str(rec.get("deadline", "99:99")).split(":"))
                if now_hm < hh * 60 + mm + 3:
                    continue
            except Exception:
                continue

        res_data = fetch_raceresult(r_hd, int(rec["jcd"]), int(rec["rno"]))
        if not res_data or not res_data.get("results_3t"):
            continue

        res_parts = [f"{r['combo']} ({r['payout']:,}円)" for r in res_data["results_3t"]]
        ref_suffix = f" [返還:{','.join(res_data['refund_boats'])}]" if res_data.get("refund_boats") else ""
        ev_out = eval_picks_list_payout(rec.get("picks", []), res_data)

        rec["status"] = "settled"
        rec["result_str"] = " / ".join(res_parts) + ref_suffix
        rec["invest"] = ev_out["invest"]
        rec["hit_pay"] = ev_out["hit_pay"]
        rec["refund_amt"] = ev_out["refund_amt"]
        rec["total_pay"] = ev_out["total_pay"]
        rec["profit"] = ev_out["profit"]
        rec["outcome"] = ev_out["outcome"]
        rec["settled_at"] = now_jst.strftime("%Y-%m-%d %H:%M")
        updated = True
        print(
            f"[確定] {rec['date']} {rec['venue']} {rec['rno']}R: "
            f"{rec['result_str']} → 損益 {rec['profit']:+,}円"
        )

    return updated


def send_discord_payload(payload: dict):
    if not WEBHOOK_URL:
        raise RuntimeError("環境変数 DISCORD_WEBHOOK_URL が設定されていません")
    r = http_requests.post(WEBHOOK_URL, json=payload, timeout=15)
    if r.status_code not in (200, 204):
        raise RuntimeError(f"Discord送信失敗: HTTP {r.status_code} / {r.text}")


def build_discord_embed(hd: str, jcd: int, rno: int, diff_min: int, dl_str: str, rl: dict, bf: dict, info: dict, sp: dict, rule: str):
    venue = JCD_NAMES.get(jcd, str(jcd))
    is_honmei = (rule == "honmei")
    rule_title = "💎 本命戦(1〜5位)" if is_honmei else "🏆 1号艇頭(100〜135%)"
    color = 0x00B894 if is_honmei else 0x0984E3

    warns = []
    if info["has_move"]:
        warns.append(f"🔥枠崩れ({info['order_str']})")
    if info["max_tilt"] >= 0.5:
        warns.append(f"⚠️チルト{info['max_tilt']:+.1f}")
    warn_line = f"\n⚠️ **直前注意**: {' / '.join(warns)}（3:3以外なら見送り推奨）" if warns else ""

    lines = []
    for _, row in sp["picks"].iterrows():
        lines.append(
            f"`{row['combo']}` **{int(row['bet']):,}円** "
            f"（{row['odds']:.1f}倍 / AI {row['prob_ai']*100:.1f}% / EV {int(round(row['ev_ai']*100))}%）"
        )

    before_url = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}"
    odds_url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd:02d}&hd={hd}"

    desc = (
        f"**{rule_title}** ｜ {rl['race_name']}（{rl['day_label']}）\n"
        f"⏰ 締切 **{dl_str}**（あと約**{diff_min}分**） ｜ 展示並び `{info['order_str']}` ｜ "
        f"{info['wind_dir_label']}{bf['wind_speed']:.0f}m"
        f"{warn_line}\n\n"
        f"📊 合算AI的中率 **{sp['hit_prob']*100:.1f}%** ｜ 実投資期待値 **{sp['weighted_ev']*100:.1f}%** ｜ "
        f"合成 **{sp['synth_odds']:.2f}倍**\n"
        f"💰 投資 **{sp['invest']:,}円**（{sp['n_pts']}点） ➔ 最低払戻 **{sp['min_return']:,}円**\n\n"
        f"**【推奨買い目＆均等配分】**\n"
        + "\n".join(lines)
        + f"\n\n🔗 [直前情報(展示)]({before_url}) ｜ [3連単オッズ]({odds_url})"
    )

    return {
        "username": "競艇AI v5.3 スナイパー",
        "content": f"🚤 **{venue} {rno}R**（締切 {dl_str}）{rule_title}",
        "embeds": [{
            "title": f"{venue} {rno}R ｜ {rule_title}",
            "description": desc,
            "color": color,
            "footer": {"text": f"v5.3 案C（一律{BUDGET:,}円・{MIN_PTS}点以上）"},
        }],
    }


def load_state(hd: str) -> set:
    if not os.path.exists(STATE_PATH):
        return set()
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("hd") == hd:
            return set(data.get("notified", []))
    except Exception:
        pass
    return set()


def save_state(hd: str, notified: set):
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump({"hd": hd, "notified": sorted(notified)}, f, ensure_ascii=False, indent=2)
    gh_env = os.environ.get("GITHUB_ENV")
    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as f:
            f.write("STATE_UPDATED=true\n")


def analyze_target(eng, hd: str, jcd: int, rno: int, dl_str: str, diff_min: int):
    base = {
        "key": f"{hd}_{jcd:02d}_{rno:02d}",
        "jcd": jcd,
        "rno": rno,
        "dl_str": dl_str,
        "diff_min": diff_min,
    }
    try:
        rl = fetch_racelist(hd, jcd, rno)
        base["dl_str"] = rl["deadline"] or dl_str

        bf = fetch_beforeinfo(hd, jcd, rno)
        if not bf["bf_ok"]:
            return {**base, "status": "unready", "reason": "展示情報未公開"}

        odds = fetch_odds3t(hd, jcd, rno)
        if len(odds) < 100:
            return {**base, "status": "unready", "reason": f"オッズ未取得({len(odds)}件)"}

        _, p120, info = predict_v50(eng, jcd, rno, rl, bf)
        rows = [
            {"combo": c, "prob_ai": float(p120[idx]), "odds": odds.get(c, np.nan)}
            for idx, c in enumerate(eng["combos_120"])
        ]
        tbl = pd.DataFrame(rows)
        tbl["ev_ai"] = tbl["prob_ai"] * tbl["odds"]
        tbl = tbl.sort_values("prob_ai", ascending=False).reset_index(drop=True)
        tbl["rank"] = np.arange(1, len(tbl) + 1)

        sp, rule, skip_reason = select_v53_picks(tbl.head(15), info)
        if sp is None:
            return {**base, "status": "skip", "reason": skip_reason}

        return {
            **base,
            "status": "match",
            "rl": rl,
            "bf": bf,
            "info": info,
            "sp": sp,
            "rule": rule,
        }
    except Exception as e:
        return {**base, "status": "error", "reason": str(e)}


def main():
    now_jst = datetime.now(JST)
    hd = now_jst.strftime("%Y%m%d")
    now_hm = now_jst.hour * 60 + now_jst.minute
    print(f"=== 競艇AI v5.3 Discord巡回開始 ({now_jst.strftime('%Y-%m-%d %H:%M JST')}) ===")

    if TEST_MODE:
        send_discord_payload({
            "username": "競艇AI v5.3 スナイパー",
            "content": (
                f"✅ **接続テスト成功！**（{now_jst.strftime('%Y-%m-%d %H:%M JST')}）\n"
                f"設定：一律 **{BUDGET:,}円** / **{MIN_PTS}点以上** / 締切 **{MIN_DIFF_MIN}〜{MAX_DIFF_MIN}分前** で自動監視します。"
            ),
        })
        print("テスト通知を送信しました。")
        return

    # 1. 過去の未確定レース結果を自動採点して履歴更新
    history = load_history()
    history_updated = settle_pending_history(history, now_jst)
    existing_keys = {r.get("key") for r in history}

    notified = load_state(hd) | {k for k in existing_keys if str(k).startswith(f"{hd}_")}
    venues = fetch_today_venues(hd)
    if not venues:
        print("本日の開催場がありません。")
        if history_updated:
            save_history(history)
        return

    targets = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_venue_deadlines, hd, jcd): jcd for jcd in venues}
        for fut in as_completed(futs):
            jcd = futs[fut]
            try:
                dls = fut.result()
                for rno, hm in dls.items():
                    key = f"{hd}_{jcd:02d}_{rno:02d}"
                    if key in notified:
                        continue
                    hh, mm = map(int, hm.split(":"))
                    diff = (hh * 60 + mm) - now_hm
                    if MIN_DIFF_MIN <= diff <= MAX_DIFF_MIN:
                        targets.append((diff, jcd, rno, hm))
            except Exception:
                continue

    targets.sort()
    print(f"開催場: {len(venues)}場 ／ 締切{MIN_DIFF_MIN}〜{MAX_DIFF_MIN}分前の未通知対象: {len(targets)}件")

    sent_cnt = 0
    if targets:
        eng = load_v50_bundle()
        results = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(analyze_target, eng, hd, jcd, rno, hm, diff)
                for diff, jcd, rno, hm in targets
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

        results.sort(key=lambda r: (r["diff_min"], r["jcd"], r["rno"]))
        for res in results:
            venue = JCD_NAMES.get(res["jcd"], str(res["jcd"]))
            head = f"{venue} {res['rno']}R (締切{res['dl_str']} / 残り{res['diff_min']}分)"

            if res["status"] == "match":
                payload = build_discord_embed(
                    hd, res["jcd"], res["rno"], res["diff_min"], res["dl_str"],
                    res["rl"], res["bf"], res["info"], res["sp"], res["rule"],
                )
                send_discord_payload(payload)
                notified.add(res["key"])
                sent_cnt += 1
                sp = res["sp"]
                rule_lbl = "💎本命1-5位" if res["rule"] == "honmei" else "🏆1号艇頭"
                print(f"[通知] {head}: {rule_lbl} {sp['n_pts']}点 / 合算{sp['hit_prob']*100:.1f}% / 実EV{sp['weighted_ev']*100:.1f}%")

                if res["key"] not in existing_keys:
                    picks_list = [
                        {
                            "combo": str(r["combo"]),
                            "bet": int(r["bet"]),
                            "odds": round(float(r["odds"]), 1),
                            "prob_ai": round(float(r["prob_ai"]), 4),
                            "ev_ai": round(float(r["ev_ai"]), 3),
                        }
                        for _, r in sp["picks"].iterrows()
                    ]
                    history.append({
                        "key": res["key"],
                        "hd": hd,
                        "date": f"{hd[:4]}-{hd[4:6]}-{hd[6:8]}",
                        "jcd": int(res["jcd"]),
                        "venue": venue,
                        "rno": int(res["rno"]),
                        "deadline": res["dl_str"],
                        "race_name": res["rl"]["race_name"],
                        "rule": res["rule"],
                        "rule_label": rule_lbl,
                        "notified_at": now_jst.strftime("%Y-%m-%d %H:%M"),
                        "invest": int(sp["invest"]),
                        "picks": picks_list,
                        "status": "pending",
                        "result_str": "",
                        "hit_pay": 0,
                        "refund_amt": 0,
                        "total_pay": 0,
                        "profit": 0,
                        "outcome": "",
                    })
                    existing_keys.add(res["key"])
                    history_updated = True
            elif res["status"] == "skip":
                print(f"[見送り] {head}: {res['reason']}")
            elif res["status"] == "unready":
                print(f"[未公開] {head}: {res['reason']}")
            else:
                print(f"[エラー] {head}: {res['reason']}")

    if sent_cnt > 0:
        save_state(hd, notified)
        print(f"合計 {sent_cnt} 件の推奨レースを通知しました。")
    elif targets:
        print("条件を満たす推奨レースはありませんでした。")

    if history_updated:
        save_history(history)
        print("戦績履歴 (bet_history.json) を更新しました。")


if __name__ == "__main__":
    main()
