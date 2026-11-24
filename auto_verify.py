import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

try:
    from curl_cffi import requests as http_requests
    USE_CURL_CFFI = True
except ImportError:
    import requests as http_requests
    USE_CURL_CFFI = False

# ==============================================================================
# 自動検証の設定（v3.5 SNIPER基準）
# ==============================================================================
JST = timezone(timedelta(hours=9))
BUNDLE_PATH = "kyotei_v35_bundle.json.gz"
LOG_DIR = "logs"
LOG_CSV = os.path.join(LOG_DIR, "sniper_log.csv")

BUDGET = 9000
MAX_PTS = 10
MIN_HIT_PCT = 45.0
MIN_SYNTH_EV = 1.50
MIN_SINGLE_EV = 1.10
MAX_RANK = 15
MIN_PROB_PCT = 0.5
EXCLUDE_WIND5 = True
SCAN_MIN_REMAIN = 1
SCAN_MAX_REMAIN = 35

JCD_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}

GRADE_MAP = {"A1": 4.0, "A2": 3.0, "B1": 2.0, "B2": 1.0}
PRIOR_W1 = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.10, 5: 0.06, 6: 0.02}
PRIOR_W2 = {1: 0.73, 2: 0.39, 3: 0.34, 4: 0.27, 5: 0.19, 6: 0.08}
PRIOR_W3 = {1: 0.83, 2: 0.58, 3: 0.54, 4: 0.47, 5: 0.36, 6: 0.22}
DEFAULT_PROF = [
    0.0, 0.0, 0.0, 0.0, 0.167, 0.500,
    0.17, 0.045, 0.0, 0.08, 0.05, 0.025, 0.0,
]

HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.boatrace.jp/",
    "Upgrade-Insecure-Requests": "1",
}

LOG_COLUMNS = [
    "race_key", "date", "jcd", "venue", "rno", "deadline", "scanned_at",
    "status", "has_move", "wind_speed", "p_b1",
    "n_pts", "hit_prob", "synth_odds", "synth_ev", "invest",
    "picks_str", "picks_json",
    "settled", "result_combo", "result_payout_100", "actual_return", "profit", "settled_at",
]


def load_v35_bundle():
    with gzip.open(BUNDLE_PATH, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    combos_120 = bundle["combos_120"]
    combos_tuples = [(int(c[0]) - 1, int(c[2]) - 1, int(c[4]) - 1) for c in combos_120]
    pairs_30 = [(i, j) for i in range(6) for j in range(6) if i != j]
    pair_to_row = {p: idx for idx, p in enumerate(pairs_30)}

    return {
        "m1": lgb.Booster(model_str=bundle["models"]["m1"]),
        "m2": lgb.Booster(model_str=bundle["models"]["m2"]),
        "m3": lgb.Booster(model_str=bundle["models"]["m3"]),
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
    }


def _get_soup(url: str, timeout: int = 15):
    if USE_CURL_CFFI:
        r = http_requests.get(url, headers=HEADERS, impersonate="chrome", timeout=timeout)
    else:
        hdrs = dict(HEADERS)
        hdrs["User-Agent"] = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
        r = http_requests.get(url, headers=hdrs, timeout=timeout)
    r.raise_for_status()
    return BeautifulSoup(r.content, "lxml")


def _to_float(s, default=np.nan):
    if s is None:
        return default
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else default


def fetch_today_venues(hd: str):
    url = f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}"
    soup = _get_soup(url)
    jcds = set()
    for a in soup.find_all("a", href=True):
        m = re.search(r"jcd=(\d{2})", a["href"])
        if m and ("racelist" in a["href"] or "raceindex" in a["href"]):
            jcd = int(m.group(1))
            if 1 <= jcd <= 24:
                jcds.add(jcd)
    return sorted(jcds)


def fetch_venue_deadlines(hd: str, jcd: int):
    url = f"https://www.boatrace.jp/owpc/pc/race/raceindex?jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)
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
    url = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)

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
        raise ValueError("出走表なし")

    boats = []
    for idx, tb in enumerate(tbodies[:6], 1):
        tr0 = tb.find("tr")
        tds = tr0.find_all("td") if tr0 else []
        if len(tds) < 8:
            raise ValueError("出走表解析失敗")

        info_td = tds[2]
        fs11 = info_td.select("div.is-fs11")
        id_grade_txt = fs11[0].get_text(" ", strip=True) if len(fs11) >= 1 else ""
        m_id = re.search(r"(\d{4})", id_grade_txt)
        m_gr = re.search(r"(A1|A2|B1|B2)", id_grade_txt)
        racer_id = int(m_id.group(1)) if m_id else -1
        grade_str = m_gr.group(1) if m_gr else "B1"

        age_w_txt = fs11[1].get_text(" ", strip=True) if len(fs11) >= 2 else ""
        m_age = re.search(r"(\d{2})歳", age_w_txt)
        m_wgt = re.search(r"(\d{2}\.\d)kg", age_w_txt)

        def nums_in(td):
            return [float(x) for x in re.findall(r"\d+\.\d+", td.get_text(" ", strip=True))]

        nat = nums_in(tds[4])
        loc = nums_in(tds[5])
        mot = nums_in(tds[6])
        boa = nums_in(tds[7])

        boats.append({
            "boat_no": idx,
            "racer_id": racer_id,
            "grade": GRADE_MAP.get(grade_str, 2.0),
            "age": float(m_age.group(1)) if m_age else 35.0,
            "weight": float(m_wgt.group(1)) if m_wgt else 52.0,
            "nat_win": nat[0] if len(nat) >= 1 else 4.5,
            "nat_2ren": nat[1] if len(nat) >= 2 else 30.0,
            "loc_win": loc[0] if len(loc) >= 1 else (nat[0] if len(nat) >= 1 else 4.5),
            "loc_2ren": loc[1] if len(loc) >= 2 else (nat[1] if len(nat) >= 2 else 30.0),
            "motor_2ren": mot[0] if len(mot) >= 1 else 33.0,
            "boat_2ren": boa[0] if len(boa) >= 1 else 33.0,
        })

    return {"deadline": deadline, "boats": boats}


def fetch_beforeinfo(hd: str, jcd: int, rno: int):
    url = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)

    bf = {
        "bf_ok": False,
        "wind_speed": 2.0,
        "wave_height": 2.0,
        "boats": {
            b: {
                "exhibit": np.nan, "tilt": -0.5, "parts": 0.0, "parts_ring": 0.0,
                "parts_cnt": 0.0, "ex_course": float(b), "ex_st": np.nan,
                "ex_f": 0.0, "ex_l": 0.0,
            }
            for b in range(1, 7)
        },
    }

    tbodies = soup.select("tbody.is-fs12")
    ex_valid_cnt = 0
    for idx, tb in enumerate(tbodies[:6], 1):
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

    st_divs = soup.select("div.table1_boatImage1")
    course_cnt = 0
    for c_idx, div in enumerate(st_divs[:6], 1):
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

    bf["bf_ok"] = (ex_valid_cnt >= 5 and course_cnt >= 5)
    return bf


def fetch_odds3t(hd: str, jcd: int, rno: int):
    url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)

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
                s2_txt = tds[base].get_text(strip=True)
                s3_txt = tds[base + 1].get_text(strip=True)
                od_txt = tds[base + 2].get_text(strip=True)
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
                s3_txt = tds[base].get_text(strip=True)
                od_txt = tds[base + 1].get_text(strip=True)
                if s3_txt.isdigit() and cur_second[first - 1]:
                    val = _to_float(od_txt, np.nan)
                    if not np.isnan(val) and val > 0:
                        odds[f"{first}-{cur_second[first - 1]}-{int(s3_txt)}"] = val
    return odds


def fetch_raceresult(hd: str, jcd: int, rno: int):
    url = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)
    page_txt = soup.get_text(" ", strip=True)
    if "レース中止" in page_txt or "レースは中止" in page_txt or "不成立" in page_txt:
        return "CANCELLED", []

    results = []
    for tb in soup.find_all("tbody"):
        tb_txt = tb.get_text(" ", strip=True)
        if "3連単" not in tb_txt:
            continue
        for tr in tb.find_all("tr"):
            nums = [el.get_text(strip=True) for el in tr.select("span.numberSet1_number")]
            combo = None
            if len(nums) == 3 and all(n.isdigit() for n in nums):
                combo = f"{nums[0]}-{nums[1]}-{nums[2]}"
            else:
                m_c = re.search(r"([1-6])\s*[-－ー=]\s*([1-6])\s*[-－ー=]\s*([1-6])", tr.get_text(" ", strip=True))
                if m_c:
                    combo = f"{m_c.group(1)}-{m_c.group(2)}-{m_c.group(3)}"

            pay_el = tr.select_one("span.is-payout1")
            pay_txt = pay_el.get_text(strip=True) if pay_el else tr.get_text(" ", strip=True)
            m_p = re.search(r"[¥￥]\s*([\d,]+)", pay_txt)
            if combo and m_p:
                results.append((combo, int(m_p.group(1).replace(",", ""))))
        if results:
            return "OK", results

    return "PENDING", []


def predict_v35(eng, jcd: int, rno: int, rl: dict, bf: dict):
    feat = {
        "jcd": int(jcd),
        "rno": float(rno),
        "wind_speed": float(bf["wind_speed"]),
        "wave_height": float(bf["wave_height"]),
    }

    for b_info in rl["boats"]:
        b = b_info["boat_no"]
        rid = b_info["racer_id"]
        b_bf = bf["boats"][b]
        ex_crs = b_bf["ex_course"] if not np.isnan(b_bf["ex_course"]) else float(b)
        pc = int(np.clip(round(ex_crs), 1, 6))

        feat[f"b{b}_age"] = float(b_info["age"])
        feat[f"b{b}_weight"] = float(b_info["weight"])
        feat[f"b{b}_grade"] = float(b_info["grade"])
        feat[f"b{b}_nat_win"] = float(b_info["nat_win"])
        feat[f"b{b}_nat_2ren"] = float(b_info["nat_2ren"])
        feat[f"b{b}_loc_win"] = float(b_info["loc_win"])
        feat[f"b{b}_loc_2ren"] = float(b_info["loc_2ren"])
        feat[f"b{b}_motor_2ren"] = float(b_info["motor_2ren"])
        feat[f"b{b}_boat_2ren"] = float(b_info["boat_2ren"])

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

        p_vals = eng["prof_racer"].get(str(rid), DEFAULT_PROF)
        for col_name, val in zip(eng["racer_cols"], p_vals):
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

    ex_arr = np.array([feat[f"b{b}_exhibit"] for b in range(1, 7)], dtype=np.float64)
    win_arr = np.array([feat[f"b{b}_nat_win"] for b in range(1, 7)], dtype=np.float64)
    mot_arr = np.array([feat[f"b{b}_motor_2ren"] for b in range(1, 7)], dtype=np.float64)
    est_arr = np.array([feat[f"b{b}_ex_st"] for b in range(1, 7)], dtype=np.float64)

    ex_min = np.nanmin(ex_arr) if not np.all(np.isnan(ex_arr)) else np.nan
    win_mean = np.nanmean(win_arr)
    mot_mean = np.nanmean(mot_arr)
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
    feat["b1_ex_vs_min26"] = (
        ex_arr[0] - np.nanmin(ex_arr[1:])
        if not np.isnan(ex_arr[0]) and not np.all(np.isnan(ex_arr[1:])) else np.nan
    )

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

    feat["c1_boat_idx"] = float(course_order[0])
    feat["c1_is_b1"] = 1.0 if course_order[0] == 0 else 0.0
    feat["c1_win"] = float(c_win[0])
    feat["c1_cw1"] = float(c_cw1[0])
    feat["c1_st"] = float(c_st[0])
    feat["c1_f90"] = float(c_f90[0])
    feat["c2_st"] = float(c_st[1])
    feat["c2_f90"] = float(c_f90[1])
    feat["c2_win"] = float(c_win[1])
    feat["c3_st"] = float(c_st[2])
    feat["c4_st"] = float(c_st[3])
    feat["c4_tilt"] = float(c_tilt[3])

    feat["c1_win_vs_c2"] = float(c_win[0] - c_win[1])
    feat["c1_win_vs_max26"] = float(c_win[0] - np.max(c_win[1:]))
    feat["c1_st_vs_c2"] = float(c_st[0] - c_st[1])
    feat["c1_ex_vs_c2"] = float(c_ex[0] - c_ex[1])
    feat["c2_wall_weak"] = float((c_st[1] - c_st[2]) + 0.03 * c_f90[1])
    feat["c3_st_adv_c2"] = float(c_st[1] - c_st[2])
    feat["c3_ex_adv_c2"] = float(c_ex[1] - c_ex[2])
    feat["c4_st_adv_c3"] = float(c_st[2] - c_st[3])
    feat["c4_ex_adv_c3"] = float(c_ex[2] - c_ex[3])
    feat["c4_st_adv_in3"] = float(np.mean(c_st[:3]) - c_st[3])
    feat["c4_ex_adv_in3"] = float(np.mean(c_ex[:3]) - c_ex[3])
    feat["c4_est_adv_c3"] = float(c_est[2] - c_est[3])
    feat["c5_st_adv_c4"] = float(c_st[3] - c_st[4])
    feat["dash_vs_slow_st"] = float(np.mean(c_st[:3]) - np.mean(c_st[3:]))
    feat["dash_vs_slow_ex"] = float(np.mean(c_ex[:3]) - np.mean(c_ex[3:]))
    feat["in3_f90_sum"] = float(np.sum(c_f90[:3]))
    feat["race_win_std"] = float(np.std(win_v))

    win_rank = np.argsort(np.argsort(-win_v)) + 1
    ex_rank = np.argsort(np.argsort(ex_v)) + 1
    mot_rank = np.argsort(np.argsort(-mot_v)) + 1
    st_rank = np.argsort(np.argsort(st_v)) + 1

    for b_i in range(6):
        b = b_i + 1
        pos = int(boat_pos[b_i])
        in_boat = int(course_order[max(pos - 1, 0)])
        out_boat = int(course_order[min(pos + 1, 5)])
        feat[f"b{b}_st_vs_inner"] = float(st_v[b_i] - st_v[in_boat]) if pos > 0 else 0.0
        feat[f"b{b}_est_vs_inner"] = float(est_v[b_i] - est_v[in_boat]) if pos > 0 else 0.0
        feat[f"b{b}_ex_vs_inner"] = float(ex_v[b_i] - ex_v[in_boat]) if pos > 0 else 0.0
        feat[f"b{b}_inner_f90"] = float(f90_v[in_boat]) if pos > 0 else 0.0
        feat[f"b{b}_st_vs_outer"] = float(st_v[b_i] - st_v[out_boat]) if pos < 5 else 0.0
        feat[f"b{b}_win_rank"] = float(win_rank[b_i])
        feat[f"b{b}_ex_rank"] = float(ex_rank[b_i])
        feat[f"b{b}_mot_rank"] = float(mot_rank[b_i])
        feat[f"b{b}_st_rank"] = float(st_rank[b_i])

    ref_crs = ex_crs_v.astype(np.float32)
    ref_win = win_v.astype(np.float32)
    ref_st = st_v.astype(np.float32)
    ref_ex = np.array(
        [0.0 if np.isnan(feat[f"b{b}_ex_diff_min"]) else feat[f"b{b}_ex_diff_min"] for b in range(1, 7)],
        dtype=np.float32,
    )
    eps = 1e-12

    X1 = pd.DataFrame([{c: feat.get(c, np.nan) for c in eng["cols_1st"]}])
    for c in eng["cols_1st"]:
        X1[c] = X1[c].astype(np.int32 if c == "jcd" else np.float32)
    p1 = np.clip(eng["m1"].predict(X1)[0], eps, 1.0)
    p1 /= p1.sum()

    base2 = {c: feat.get(c, np.nan) for c in eng["base_cols_2"]}
    rows2 = []
    for w1 in range(6):
        r = dict(base2)
        c1 = float(ref_crs[w1])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1 if c1 <= 1.5 else 0, "cond_w1_kado": 1 if c1 >= 3.5 else 0,
        })
        rows2.append(r)
    X2 = pd.DataFrame(rows2)[eng["cols_2nd"]]
    for c in eng["cols_2nd"]:
        X2[c] = X2[c].astype(np.int32 if c in ("jcd", "cond_w1") else np.float32)
    p2_raw = np.clip(eng["m2"].predict(X2), eps, 1.0)
    p2_cond = np.zeros((6, 6), dtype=np.float64)
    for w1 in range(6):
        row = p2_raw[w1].copy()
        row[w1] = 0.0
        p2_cond[w1] = row / max(row.sum(), eps)

    base3 = {c: feat.get(c, np.nan) for c in eng["base_cols_3"]}
    rows3 = []
    for w1, w2 in eng["pairs_30"]:
        r = dict(base3)
        c1, c2 = float(ref_crs[w1]), float(ref_crs[w2])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1 if c1 <= 1.5 else 0, "cond_w1_kado": 1 if c1 >= 3.5 else 0,
            "cond_w2": w2, "cond_pair12": w1 * 6 + w2, "cond_w2_course": c2,
            "cond_w2_win": float(ref_win[w2]), "cond_c12_diff": c2 - c1,
        })
        rows3.append(r)
    X3 = pd.DataFrame(rows3)[eng["cols_3rd"]]
    for c in eng["cols_3rd"]:
        X3[c] = X3[c].astype(np.int32 if c in ("jcd", "cond_w1", "cond_w2", "cond_pair12") else np.float32)
    p3_raw = np.clip(eng["m3"].predict(X3), eps, 1.0)

    p120 = np.zeros(120, dtype=np.float64)
    for c_i, (i, j, k) in enumerate(eng["combos_tuples"]):
        row3 = p3_raw[eng["pair_to_row"][(i, j)]].copy()
        row3[i] = 0.0
        row3[j] = 0.0
        p120[c_i] = p1[i] * p2_cond[i, j] * (row3[k] / max(row3.sum(), eps))
    p120 = np.clip(p120, eps, 1.0)
    p120 /= p120.sum()

    return p1, p120, int(has_move > 0.5)


def evaluate_and_allocate(tbl: pd.DataFrame):
    cand = tbl[
        (tbl["rank"] <= MAX_RANK)
        & (tbl["prob"] >= MIN_PROB_PCT / 100.0)
        & (tbl["odds"].notna())
        & (tbl["ev"] >= MIN_SINGLE_EV)
    ].copy()
    if cand.empty:
        return None

    cand["bal"] = cand["prob"] * np.maximum(cand["ev"] - 1.0, 0.01)
    orderings = [
        cand.sort_values("ev", ascending=False),
        cand.sort_values("prob", ascending=False),
        cand.sort_values("bal", ascending=False),
    ]

    qualified, near_list = [], []
    for ordered in orderings:
        for k in range(1, min(len(ordered), MAX_PTS) + 1):
            sub = ordered.iloc[:k]
            hit_prob = float(sub["prob"].sum())
            synth_odds = 1.0 / max(float(np.sum(1.0 / np.maximum(sub["odds"].values, 1.0))), 1e-9)
            synth_ev = hit_prob * synth_odds
            item = {
                "picks": sub.sort_values("rank").reset_index(drop=True),
                "n_pts": k, "hit_prob": hit_prob,
                "synth_odds": synth_odds, "synth_ev": synth_ev,
            }
            if hit_prob >= (MIN_HIT_PCT / 100.0) and synth_ev >= MIN_SYNTH_EV:
                qualified.append(item)
            else:
                near_list.append(item)

    if qualified:
        best = max(qualified, key=lambda x: (round(x["synth_ev"], 4), x["hit_prob"]))
        best["status"] = "SNIPER"
    elif near_list:
        min_h = MIN_HIT_PCT / 100.0
        best = max(
            near_list,
            key=lambda x: (1 if x["hit_prob"] >= min_h * 0.7 else 0, x["synth_ev"], x["hit_prob"]),
        )
        if not (best["synth_ev"] >= 1.20 and best["hit_prob"] >= min_h * 0.7):
            return None
        best["status"] = "NEAR"
    else:
        return None

    work = best["picks"].copy()
    odds = work["odds"].values
    w = 1.0 / np.maximum(odds, 1.0)
    w /= w.sum()
    raw = np.maximum(np.floor((BUDGET * w) / 100.0) * 100.0, 100.0)
    while raw.sum() > BUDGET and (raw > 100.0).any():
        raw[int(np.argmax(raw))] -= 100.0
    rem = int(BUDGET - raw.sum())
    while rem >= 100:
        raw[int(np.argmin(raw * odds))] += 100.0
        rem -= 100
    work["bet"] = raw.astype(int)
    best["picks"] = work
    best["invest"] = int(raw.sum())
    return best


def load_log():
    os.makedirs(LOG_DIR, exist_ok=True)
    if os.path.exists(LOG_CSV):
        df = pd.read_csv(LOG_CSV, dtype={"race_key": str, "date": str, "deadline": str})
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[LOG_COLUMNS]
    return pd.DataFrame(columns=LOG_COLUMNS)


def settle_pending_rows(df_log: pd.DataFrame, now_jst: datetime):
    if df_log.empty:
        return df_log, 0

    today_str = now_jst.strftime("%Y%m%d")
    now_hm = now_jst.hour * 60 + now_jst.minute
    settled_cnt = 0

    for idx, row in df_log.iterrows():
        if str(row["settled"]) != "PENDING":
            continue
        hd = str(row["date"])
        jcd = int(row["jcd"])
        rno = int(row["rno"])

        if hd > today_str:
            continue
        if hd == today_str:
            dl = str(row["deadline"])
            if ":" in dl:
                hh, mm = map(int, dl.split(":"))
                if now_hm < (hh * 60 + mm + 20):
                    continue

        try:
            st_code, res_list = fetch_raceresult(hd, jcd, rno)
        except Exception as e:
            print(f"結果取得エラー {hd} {jcd:02d} {rno}R: {e}")
            continue

        if st_code == "CANCELLED":
            df_log.at[idx, "settled"] = "CANCELLED"
            df_log.at[idx, "actual_return"] = 0
            df_log.at[idx, "profit"] = 0
            df_log.at[idx, "settled_at"] = now_jst.strftime("%Y-%m-%d %H:%M")
            settled_cnt += 1
        elif st_code == "OK" and res_list:
            picks = json.loads(str(row["picks_json"]))
            pick_map = {p["combo"]: int(p["bet"]) for p in picks}
            total_ret = 0
            for combo, pay100 in res_list:
                if combo in pick_map:
                    total_ret += (pick_map[combo] // 100) * pay100
            invest = int(row["invest"])
            df_log.at[idx, "settled"] = "WIN" if total_ret > 0 else "LOSE"
            df_log.at[idx, "result_combo"] = " / ".join(c for c, _ in res_list)
            df_log.at[idx, "result_payout_100"] = res_list[0][1]
            df_log.at[idx, "actual_return"] = total_ret
            df_log.at[idx, "profit"] = total_ret - invest
            df_log.at[idx, "settled_at"] = now_jst.strftime("%Y-%m-%d %H:%M")
            settled_cnt += 1
            print(f"採点完了: {row['venue']}{rno}R 結果={df_log.at[idx, 'result_combo']} 払戻={total_ret:,}円")
        else:
            try:
                dt_race = datetime.strptime(hd, "%Y%m%d").replace(tzinfo=JST)
                if (now_jst - dt_race).days >= 2:
                    df_log.at[idx, "settled"] = "CANCELLED"
                    df_log.at[idx, "settled_at"] = now_jst.strftime("%Y-%m-%d %H:%M")
                    settled_cnt += 1
            except Exception:
                pass

    return df_log, settled_cnt


def scan_upcoming_races(eng, df_log: pd.DataFrame, now_jst: datetime):
    hd = now_jst.strftime("%Y%m%d")
    now_hm = now_jst.hour * 60 + now_jst.minute

    try:
        venues = fetch_today_venues(hd)
    except Exception as e:
        print(f"開催場取得エラー: {e}")
        return df_log, 0

    print(f"開催場取得成功: {len(venues)}場 ({', '.join(JCD_NAMES.get(j, str(j)) for j in venues)})")

    targets = []
    for jcd in venues:
        try:
            dls = fetch_venue_deadlines(hd, jcd)
        except Exception:
            continue
        for rno, hm in dls.items():
            try:
                hh, mm = map(int, hm.split(":"))
                diff = (hh * 60 + mm) - now_hm
                if SCAN_MIN_REMAIN <= diff <= SCAN_MAX_REMAIN:
                    targets.append((jcd, rno, hm))
            except Exception:
                continue

    print(f"スキャン対象: {len(targets)}レース")
    if not targets:
        return df_log, 0

    def _job(item):
        jcd_, rno_, hm_ = item
        try:
            rl = fetch_racelist(hd, jcd_, rno_)
            bf = fetch_beforeinfo(hd, jcd_, rno_)
            if not bf["bf_ok"]:
                return None
            if EXCLUDE_WIND5 and bf["wind_speed"] >= 5.0:
                return None
            odds = fetch_odds3t(hd, jcd_, rno_)
            if not odds:
                return None
            p1, p120, has_move = predict_v35(eng, jcd_, rno_, rl, bf)
            order = np.argsort(-p120)
            rows = []
            for rank, idx in enumerate(order, 1):
                combo = eng["combos_120"][idx]
                prob = float(p120[idx])
                od = odds.get(combo, np.nan)
                rows.append({
                    "rank": rank, "combo": combo, "prob": prob,
                    "odds": od, "ev": prob * od if not np.isnan(od) else np.nan,
                })
            sp = evaluate_and_allocate(pd.DataFrame(rows))
            if sp is None:
                return None

            picks_list = [
                {
                    "combo": r["combo"],
                    "rank": int(r["rank"]),
                    "prob": round(float(r["prob"]) * 100, 2),
                    "odds": round(float(r["odds"]), 1),
                    "ev": round(float(r["ev"]), 2),
                    "bet": int(r["bet"]),
                }
                for _, r in sp["picks"].iterrows()
            ]
            picks_str = " / ".join(f"{p['combo']}({p['odds']}倍:{p['bet']}円)" for p in picks_list)

            return {
                "race_key": f"{hd}_{jcd_:02d}_{rno_:02d}",
                "date": hd,
                "jcd": jcd_,
                "venue": JCD_NAMES.get(jcd_, str(jcd_)),
                "rno": rno_,
                "deadline": rl["deadline"] or hm_,
                "scanned_at": now_jst.strftime("%Y-%m-%d %H:%M"),
                "status": sp["status"],
                "has_move": has_move,
                "wind_speed": bf["wind_speed"],
                "p_b1": round(float(p1[0]) * 100, 1),
                "n_pts": sp["n_pts"],
                "hit_prob": round(sp["hit_prob"] * 100, 1),
                "synth_odds": round(sp["synth_odds"], 2),
                "synth_ev": round(sp["synth_ev"] * 100, 1),
                "invest": sp["invest"],
                "picks_str": picks_str,
                "picks_json": json.dumps(picks_list, ensure_ascii=False),
                "settled": "PENDING",
                "result_combo": "",
                "result_payout_100": "",
                "actual_return": "",
                "profit": "",
                "settled_at": "",
            }
        except Exception as e:
            print(f"解析スキップ {jcd_:02d} {rno_}R: {e}")
            return None

    recorded = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_job, t) for t in targets]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            rk = rec["race_key"]
            mask = df_log["race_key"] == rk
            if mask.any():
                if str(df_log.loc[mask, "settled"].iloc[0]) == "PENDING":
                    for k, v in rec.items():
                        df_log.loc[mask, k] = v
                    recorded += 1
                    print(f"更新 [{rec['status']}]: {rec['venue']}{rec['rno']}R 合成EV={rec['synth_ev']}% 的中={rec['hit_prob']}%")
            else:
                df_log = pd.concat([df_log, pd.DataFrame([rec])], ignore_index=True)
                recorded += 1
                print(f"新規 [{rec['status']}]: {rec['venue']}{rec['rno']}R 合成EV={rec['synth_ev']}% 的中={rec['hit_prob']}%")

    return df_log, recorded


def main():
    now_jst = datetime.now(JST)
    mode_str = "Chrome偽装(curl_cffi)" if USE_CURL_CFFI else "通常(requests)"
    print(f"=== 自動検証ロボット起動 ({now_jst.strftime('%Y-%m-%d %H:%M JST')} / 通信:{mode_str}) ===")
    eng = load_v35_bundle()
    df_log = load_log()

    df_log, n_settled = settle_pending_rows(df_log, now_jst)
    df_log, n_scanned = scan_upcoming_races(eng, df_log, now_jst)

    df_log.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
    print(f"=== 完了: 新規/更新 {n_scanned}件 ／ 自動採点 {n_settled}件 ／ 累計記録 {len(df_log)}件 ===")


if __name__ == "__main__":
    main()
