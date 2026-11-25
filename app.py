import gzip
import json
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

try:
    from curl_cffi import requests as http_requests
    USE_CURL_CFFI = True
except ImportError:
    import requests as http_requests
    USE_CURL_CFFI = False

# ==============================================================================
# 基本設定
# ==============================================================================
st.set_page_config(page_title="競艇AI v4.0 3連単スナイパー", page_icon="🚤", layout="wide")

JST = timezone(timedelta(hours=9))
BUNDLE_PATH = "kyotei_v40_bundle.json.gz"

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
DEFAULT_V4_RACER = [0.55, 0.20, 0.14, 0.22, 0.55, 0.14, 0.06, 0.06, 0.25]
DEFAULT_V4_JCD = [0.55, 0.03, 0.18]

HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.boatrace.jp/",
    "Upgrade-Insecure-Requests": "1",
}


# ==============================================================================
# モデル読み込み（初回のみキャッシュ）
# ==============================================================================
@st.cache_resource(show_spinner="v4.0 AIモデルを読み込み中...")
def load_v40_bundle():
    if not os.path.exists(BUNDLE_PATH):
        return None
    with gzip.open(BUNDLE_PATH, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    combos_120 = bundle["combos_120"]
    combos_tuples = [(int(c[0]) - 1, int(c[2]) - 1, int(c[4]) - 1) for c in combos_120]
    pairs_30 = [(i, j) for i in range(6) for j in range(6) if i != j]
    pair_to_row = {p: idx for idx, p in enumerate(pairs_30)}
    cal = bundle.get("calibration", {"t1": 1.0, "t2": 1.0, "t3": 1.0})

    return {
        "version": bundle.get("version", "v4.0"),
        "train_races": bundle.get("train_races", 0),
        "date_min": bundle.get("date_min", ""),
        "date_max": bundle.get("date_max", ""),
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


# ==============================================================================
# 公式データ取得
# ==============================================================================
def _get_soup(url: str, timeout: int = 12):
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
        raise ValueError("出走表が取得できませんでした")

    boats = []
    for idx, tb in enumerate(tbodies[:6], 1):
        tr0 = tb.find("tr")
        tds = tr0.find_all("td") if tr0 else []
        if len(tds) < 8:
            raise ValueError("出走表の解析に失敗しました")

        info_td = tds[2]
        name_el = info_td.select_one("div.is-fs18 a")
        racer_name = name_el.get_text(strip=True) if name_el else f"{idx}号艇"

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
            "name": racer_name,
            "racer_id": racer_id,
            "grade_str": grade_str,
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


# ==============================================================================
# v4.0 推論エンジン（決まり手・2コースの壁・場特性＋温度補正）
# ==============================================================================
def predict_v40(eng, jcd: int, rno: int, rl: dict, bf: dict):
    feat = {
        "jcd": int(jcd),
        "rno": float(rno),
        "wind_speed": float(bf["wind_speed"]),
        "wave_height": float(bf["wave_height"]),
    }

    rids = []
    for b_info in rl["boats"]:
        b = b_info["boat_no"]
        rid = b_info["racer_id"]
        rids.append(rid)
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

    # --- v4.0 追加特徴量（決まり手・2コースの壁・場特性） ---
    jv = eng["prof_jcd_v4"].get(str(jcd), DEFAULT_V4_JCD)
    r_vecs = [eng["prof_racer_v4"].get(str(rid), DEFAULT_V4_RACER) for rid in rids]
    c1_v = r_vecs[int(course_order[0])]
    c2_v = r_vecs[int(course_order[1])]
    c3_v = r_vecs[int(course_order[2])]
    c4_v = r_vecs[int(course_order[3])]
    c5_v = r_vecs[int(course_order[4])]
    c6_v = r_vecs[int(course_order[5])]

    ws = float(bf["wind_speed"])
    feat["v4_jcd_in_rate"] = float(jv[0])
    feat["v4_jcd_wind_drop"] = float(jv[1])
    feat["v4_jcd_man_rate"] = float(jv[2])
    feat["v4_jcd_wind_risk"] = float(jv[1] * max(ws - 3.0, 0.0))
    feat["v4_c1_nige"] = float(c1_v[0])
    feat["v4_c1_2nd"] = float(c1_v[1])
    feat["v4_c1_sashirare"] = float(c1_v[2])
    feat["v4_c1_makurare"] = float(c1_v[3])
    feat["v4_c2_nigashi"] = float(c2_v[4])
    feat["v4_c2_sashi"] = float(c2_v[5])
    feat["v4_c3_makuri"] = float(c3_v[6])
    feat["v4_c3_msashi"] = float(c3_v[7])
    feat["v4_c4_makuri"] = float(c4_v[6])
    feat["v4_c4_msashi"] = float(c4_v[7])
    feat["v4_c5_out_ren"] = float(c5_v[8])
    feat["v4_c6_out_ren"] = float(c6_v[8])
    feat["v4_in_wall_score"] = float(c1_v[0] * c2_v[4])
    feat["v4_sashi_threat"] = float(c2_v[5] * c1_v[2])
    feat["v4_makuri_threat_c3"] = float(c3_v[6] * (1.0 - c2_v[4]) * c1_v[3])
    feat["v4_makuri_threat_c4"] = float(c4_v[6] * c1_v[3])
    feat["v4_c1_remain_prob"] = float(c1_v[0] + c1_v[1])
    feat["v4_dash_attack_sum"] = float(c3_v[6] + c3_v[7] + c4_v[6] + c4_v[7])

    boat_nige = np.array([rv[0] for rv in r_vecs], dtype=np.float32)
    boat_makuri = np.array([rv[6] for rv in r_vecs], dtype=np.float32)
    boat_msashi = np.array([rv[7] for rv in r_vecs], dtype=np.float32)

    ref_crs = ex_crs_v.astype(np.float32)
    ref_win = win_v.astype(np.float32)
    ref_st = st_v.astype(np.float32)
    ref_ex = np.array(
        [0.0 if np.isnan(feat[f"b{b}_ex_diff_min"]) else feat[f"b{b}_ex_diff_min"] for b in range(1, 7)],
        dtype=np.float32,
    )
    eps = 1e-12
    t1, t2, t3 = eng["t1"], eng["t2"], eng["t3"]

    # 1着予測 + 温度補正
    X1 = pd.DataFrame([{c: feat.get(c, np.nan) for c in eng["cols_1st"]}])
    for c in eng["cols_1st"]:
        X1[c] = X1[c].astype(np.int32 if c == "jcd" else np.float32)
    p1 = np.clip(eng["m1"].predict(X1)[0], eps, 1.0)
    p1 = np.power(p1, t1)
    p1 /= p1.sum()

    # 2着予測 + 温度補正
    base2 = {c: feat.get(c, np.nan) for c in eng["base_cols_2"]}
    rows2 = []
    for w1 in range(6):
        r = dict(base2)
        c1 = float(ref_crs[w1])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1.0 if c1 <= 1.5 else 0.0, "cond_w1_kado": 1.0 if c1 >= 3.5 else 0.0,
            "cond_w1_nige": float(boat_nige[w1]),
            "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]),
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
        row = np.where(row > 0, np.power(row, t2), 0.0)
        p2_cond[w1] = row / max(row.sum(), eps)

    # 3着予測 + 温度補正
    base3 = {c: feat.get(c, np.nan) for c in eng["base_cols_3"]}
    rows3 = []
    for w1, w2 in eng["pairs_30"]:
        r = dict(base3)
        c1, c2 = float(ref_crs[w1]), float(ref_crs[w2])
        r.update({
            "cond_w1": w1, "cond_w1_course": c1, "cond_w1_win": float(ref_win[w1]),
            "cond_w1_st": float(ref_st[w1]), "cond_w1_ex": float(ref_ex[w1]),
            "cond_w1_is_in": 1.0 if c1 <= 1.5 else 0.0, "cond_w1_kado": 1.0 if c1 >= 3.5 else 0.0,
            "cond_w1_nige": float(boat_nige[w1]),
            "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]),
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
        row3 = np.where(row3 > 0, np.power(row3, t3), 0.0)
        p120[c_i] = p1[i] * p2_cond[i, j] * (row3[k] / max(row3.sum(), eps))
    p120 = np.clip(p120, eps, 1.0)
    p120 /= p120.sum()

    tactics = {
        "has_move": int(has_move > 0.5),
        "c1_boat": int(course_order[0]) + 1,
        "c1_nige": round(c1_v[0] * 100, 1),
        "c2_nigashi": round(c2_v[4] * 100, 1),
        "c34_attack": round((c3_v[6] + c3_v[7] + c4_v[6] + c4_v[7]) * 100, 1),
        "jcd_in_rate": round(jv[0] * 100, 1),
        "max_tilt": round(feat["race_max_tilt"], 1),
    }
    return p1, p120, tactics


# ==============================================================================
# 3連単 実戦買い目選定（市場オッズブレンド ＋ 大穴地雷カット）
# ==============================================================================
def build_odds_table(eng, p120, odds: dict, ai_weight: float):
    rows = []
    for idx, combo in enumerate(eng["combos_120"]):
        od = odds.get(combo, np.nan)
        rows.append({"combo": combo, "prob_ai": float(p120[idx]), "odds": od})
    tbl = pd.DataFrame(rows)

    valid = tbl["odds"].notna() & (tbl["odds"] > 0)
    if valid.sum() >= 30:
        inv = np.where(valid, 1.0 / tbl["odds"].values, 0.0)
        inv_sum = inv.sum()
        p_mkt = np.where(valid, inv / max(inv_sum, 1e-9), tbl["prob_ai"].values)
        p_mkt /= p_mkt.sum()
    else:
        p_mkt = tbl["prob_ai"].values

    tbl["prob_mkt"] = p_mkt
    tbl["prob_blend"] = ai_weight * tbl["prob_ai"] + (1.0 - ai_weight) * tbl["prob_mkt"]
    tbl["prob_blend"] /= tbl["prob_blend"].sum()
    tbl["ev_ai"] = tbl["prob_ai"] * tbl["odds"]
    tbl["ev_blend"] = tbl["prob_blend"] * tbl["odds"]
    tbl = tbl.sort_values("prob_blend", ascending=False).reset_index(drop=True)
    tbl["rank"] = np.arange(1, len(tbl) + 1)
    return tbl


def evaluate_and_allocate_v40(tbl: pd.DataFrame, cfg: dict):
    cand = tbl[
        (tbl["rank"] <= cfg["max_rank"])
        & (tbl["odds"].notna())
        & (tbl["odds"] >= 1.5)
        & (tbl["odds"] <= cfg["max_odds"])
        & (tbl["prob_blend"] >= 0.01)
        & (tbl["ev_blend"] >= cfg["min_single_ev"])
        & (tbl["ev_blend"] <= cfg["max_single_ev"])
    ].copy()
    if cand.empty:
        return None

    cand["bal"] = cand["prob_blend"] * np.maximum(cand["ev_blend"] - 0.90, 0.01)
    orderings = [
        cand.sort_values("prob_blend", ascending=False),
        cand.sort_values("bal", ascending=False),
        cand.sort_values("ev_blend", ascending=False),
    ]

    min_hit = cfg["min_hit_pct"] / 100.0
    min_ev = cfg["min_synth_ev"] / 100.0
    qualified, near_list = [], []

    for ordered in orderings:
        for k in range(1, min(len(ordered), cfg["max_pts"]) + 1):
            sub = ordered.iloc[:k]
            hit_prob = float(sub["prob_blend"].sum())
            hit_prob_ai = float(sub["prob_ai"].sum())
            synth_odds = 1.0 / max(float(np.sum(1.0 / np.maximum(sub["odds"].values, 1.0))), 1e-9)
            if synth_odds < 1.25:
                continue
            synth_ev = hit_prob * synth_odds
            item = {
                "picks": sub.sort_values("rank").reset_index(drop=True),
                "n_pts": k,
                "hit_prob": hit_prob,
                "hit_prob_ai": hit_prob_ai,
                "synth_odds": synth_odds,
                "synth_ev": synth_ev,
            }
            if hit_prob >= min_hit and synth_ev >= min_ev:
                qualified.append(item)
            elif hit_prob >= min_hit * 0.84 and synth_ev >= 1.05:
                near_list.append(item)

    if qualified:
        # 合格候補からは「合成期待値と当てやすさのバランス」が最良の組を採用
        best = max(qualified, key=lambda x: (round(x["synth_ev"], 3), x["hit_prob"]))
        best["status"] = "SNIPER"
    elif near_list:
        best = max(near_list, key=lambda x: (round(x["synth_ev"], 3), x["hit_prob"]))
        best["status"] = "NEAR"
    else:
        return None

    # 均等払戻配分（100円単位）
    budget = int(cfg["budget"])
    work = best["picks"].copy()
    odds = work["odds"].values
    w = 1.0 / np.maximum(odds, 1.0)
    w /= w.sum()
    raw = np.maximum(np.floor((budget * w) / 100.0) * 100.0, 100.0)
    while raw.sum() > budget and (raw > 100.0).any():
        raw[int(np.argmax(raw))] -= 100.0
    rem = int(budget - raw.sum())
    while rem >= 100:
        raw[int(np.argmin(raw * odds))] += 100.0
        rem -= 100
    work["bet"] = raw.astype(int)
    work["exp_return"] = (work["bet"] * work["odds"]).round(0).astype(int)
    best["picks"] = work
    best["invest"] = int(raw.sum())
    return best


def analyze_single_race(eng, hd: str, jcd: int, rno: int, cfg: dict, fallback_dl: str = ""):
    rl = fetch_racelist(hd, jcd, rno)
    bf = fetch_beforeinfo(hd, jcd, rno)
    if not bf["bf_ok"]:
        return {"error": "展示情報がまだ公開されていません"}
    if cfg["exclude_wind5"] and bf["wind_speed"] >= 5.0:
        return {"error": f"強風スキップ（風速 {bf['wind_speed']}m）"}
    odds = fetch_odds3t(hd, jcd, rno)
    if not odds:
        return {"error": "3連単オッズを取得できませんでした"}

    p1, p120, tactics = predict_v40(eng, jcd, rno, rl, bf)
    tbl = build_odds_table(eng, p120, odds, cfg["ai_weight"])
    sp = evaluate_and_allocate_v40(tbl, cfg)

    return {
        "error": None,
        "jcd": jcd,
        "venue": JCD_NAMES.get(jcd, str(jcd)),
        "rno": rno,
        "deadline": rl["deadline"] or fallback_dl,
        "wind_speed": bf["wind_speed"],
        "wave_height": bf["wave_height"],
        "p1": p1,
        "tactics": tactics,
        "rl": rl,
        "bf": bf,
        "tbl": tbl,
        "sp": sp,
    }


def render_race_card(res: dict):
    sp = res["sp"]
    tac = res["tactics"]
    badge = "🎯 SNIPER合格" if sp["status"] == "SNIPER" else "⚡ 準スナイパー（堅実候補）"
    move_tag = " 🔥枠崩れ" if tac["has_move"] else ""
    tilt_tag = f" ⚠️チルト{tac['max_tilt']:+.1f}" if tac["max_tilt"] >= 0.5 else ""

    header = (
        f"{badge} | **{res['venue']} {res['rno']}R**（締切 {res['deadline']}）"
        f"{move_tag}{tilt_tag}"
    )
    with st.container(border=True):
        st.markdown(f"### {header}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("合算的中率（補正後）", f"{sp['hit_prob']*100:.1f}%", f"AI単体 {sp['hit_prob_ai']*100:.1f}%")
        c2.metric("合成期待値", f"{sp['synth_ev']*100:.1f}%")
        c3.metric("合成オッズ / 点数", f"{sp['synth_odds']:.2f}倍 / {sp['n_pts']}点")
        c4.metric("投資合計", f"{sp['invest']:,}円")

        st.caption(
            f"📊 展開指標：1着AI勝率(1号艇) {res['p1'][0]*100:.1f}% ｜ "
            f"1コース逃げ率 {tac['c1_nige']}% ｜ 2コース壁(逃がし) {tac['c2_nigashi']}% ｜ "
            f"3・4コース攻め度 {tac['c34_attack']}% ｜ 風速 {res['wind_speed']}m"
        )

        disp = sp["picks"][["rank", "combo", "odds", "prob_blend", "ev_blend", "bet", "exp_return"]].copy()
        disp["prob_blend"] = (disp["prob_blend"] * 100).round(1).astype(str) + "%"
        disp["ev_blend"] = (disp["ev_blend"] * 100).round(0).astype(int).astype(str) + "%"
        disp["odds"] = disp["odds"].round(1).astype(str) + "倍"
        disp["bet"] = disp["bet"].map(lambda x: f"{x:,}円")
        disp["exp_return"] = disp["exp_return"].map(lambda x: f"{x:,}円")
        disp.columns = ["順位", "買い目", "オッズ", "補正確率", "補正期待値", "賭け金", "的中払戻"]
        st.dataframe(disp, hide_index=True, use_container_width=True)


# ==============================================================================
# メイン画面
# ==============================================================================
eng = load_v40_bundle()
if eng is None:
    st.error(
        f"モデルファイル `{BUNDLE_PATH}` が見つかりません。"
        "GitHubに `kyotei_v40_bundle.json.gz` をアップロードしてから再読み込みしてください。"
    )
    st.stop()

now_jst = datetime.now(JST)
hd_today = now_jst.strftime("%Y%m%d")

st.title("🚤 競艇AI v4.0 3連単スナイパー")
st.caption(
    f"モデル: {eng['version']}（学習 {eng['train_races']:,}R / 決まり手・2コース壁・温度補正搭載）"
    f" ｜ 通信: {'高速ブラウザ偽装' if USE_CURL_CFFI else '通常'} ｜ {now_jst.strftime('%Y-%m-%d %H:%M JST')}"
)

with st.sidebar:
    st.header("⚙️ 3連単スナイパー設定")
    budget = st.number_input("1レース予算（円）", min_value=1000, max_value=100000, value=9000, step=1000)
    max_pts = st.slider("買い目点数上限", 4, 12, 8)
    ai_weight_pct = st.slider(
        "AI確率の比率（残りはオッズ市場確率）",
        min_value=40, max_value=90, value=65, step=5,
        help="下げるほどオッズ（プロの目）を重視して堅実になり、地雷を避けやすくなります",
    )
    max_odds = st.slider("単体オッズ上限（大穴地雷カット）", 20.0, 80.0, 45.0, step=5.0)
    min_hit_pct = st.slider("SNIPER 最低合算的中率 (%)", 35.0, 65.0, 50.0, step=1.0)
    min_synth_ev = st.slider("SNIPER 最低合成期待値 (%)", 105.0, 140.0, 115.0, step=5.0)
    min_single_ev = st.slider("単体 最低期待値（補正後）", 0.90, 1.20, 1.00, step=0.05)
    max_single_ev = st.slider("単体 期待値上限（偽お宝カット）", 1.30, 2.20, 1.65, step=0.05)
    exclude_wind5 = st.checkbox("強風（5m以上）を自動除外", value=True)
    scan_max_min = st.slider("スキャン範囲（締切○分前まで）", 10, 45, 30, step=5)

cfg = {
    "budget": budget,
    "max_pts": max_pts,
    "ai_weight": ai_weight_pct / 100.0,
    "max_odds": max_odds,
    "max_rank": 25,
    "min_hit_pct": min_hit_pct,
    "min_synth_ev": min_synth_ev,
    "min_single_ev": min_single_ev,
    "max_single_ev": max_single_ev,
    "exclude_wind5": exclude_wind5,
}

tab_scan, tab_single = st.tabs(["🚀 全場スナイパースキャン", "🔍 レース指定で個別分析"])

with tab_scan:
    st.write("いま締切が近い全レースを巡回し、**大穴地雷を弾いた「本当に当たる3連単6〜8点」**だけを抽出します。")
    if st.button("🚀 いま締切が近い全レースをスナイパースキャン", type="primary", use_container_width=True):
        now_jst = datetime.now(JST)
        hd = now_jst.strftime("%Y%m%d")
        now_hm = now_jst.hour * 60 + now_jst.minute

        with st.spinner("本日の開催場と締切時刻を取得中..."):
            try:
                venues = fetch_today_venues(hd)
            except Exception as e:
                st.error(f"開催場の取得に失敗しました: {e}")
                venues = []

        if not venues:
            st.warning("現在開催中のレース場が見つかりませんでした。")
        else:
            targets = []
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(fetch_venue_deadlines, hd, jcd): jcd for jcd in venues}
                for fut in as_completed(futs):
                    jcd = futs[fut]
                    try:
                        dls = fut.result()
                        for rno, hm in dls.items():
                            hh, mm = map(int, hm.split(":"))
                            diff = (hh * 60 + mm) - now_hm
                            if 1 <= diff <= scan_max_min:
                                targets.append((diff, jcd, rno, hm))
                    except Exception:
                        continue

            targets.sort()
            st.info(f"本日開催 {len(venues)}場 ／ 締切{scan_max_min}分以内の対象レース: {len(targets)}件")

            if targets:
                found = []
                skipped_cnt = 0
                prog = st.progress(0.0, text="v4.0で全レースを解析中...")
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = {
                        ex.submit(analyze_single_race, eng, hd, jcd, rno, cfg, hm): (jcd, rno)
                        for _, jcd, rno, hm in targets
                    }
                    done = 0
                    for fut in as_completed(futs):
                        done += 1
                        prog.progress(done / len(targets), text=f"解析中... ({done}/{len(targets)}件)")
                        try:
                            r = fut.result()
                            if r.get("error"):
                                skipped_cnt += 1
                            elif r["sp"] is not None:
                                found.append(r)
                        except Exception:
                            skipped_cnt += 1
                prog.empty()

                if not found:
                    st.warning(
                        f"対象{len(targets)}レースを解析しましたが、条件に合う買い目はありませんでした"
                        f"（展示未公開・強風等でスキップ: {skipped_cnt}件）。見送り推奨です。"
                    )
                else:
                    found.sort(
                        key=lambda x: (0 if x["sp"]["status"] == "SNIPER" else 1, -x["sp"]["synth_ev"])
                    )
                    n_sniper = sum(1 for x in found if x["sp"]["status"] == "SNIPER")
                    st.success(f"抽出完了：🎯 SNIPER合格 {n_sniper}件 ／ ⚡ 準スナイパー {len(found) - n_sniper}件")
                    for res in found:
                        render_race_card(res)

with tab_single:
    col_a, col_b = st.columns(2)
    venue_opts = [f"{k:02d}: {v}" for k, v in JCD_NAMES.items()]
    sel_v = col_a.selectbox("競艇場", venue_opts, index=20)
    sel_jcd = int(sel_v.split(":")[0])
    sel_rno = col_b.selectbox("レース番号", list(range(1, 13)), index=0)

    if st.button("🔍 このレースをv4.0で詳しく分析", type="primary", use_container_width=True):
        with st.spinner("出走表・展示・オッズを取得してv4.0で解析中..."):
            res = analyze_single_race(eng, hd_today, sel_jcd, sel_rno, cfg)
        if res.get("error"):
            st.warning(res["error"])
        else:
            if res["sp"] is not None:
                render_race_card(res)
            else:
                st.info("スナイパー基準（的中率・期待値）には届きませんでした（見送り推奨）。")

            st.subheader("1着AI予測 & 3連単 上位12点（補正確率順）")
            p1_df = pd.DataFrame({
                "艇番": [f"{b['boat_no']}号艇 ({b['name']} / {b['grade_str']})" for b in res["rl"]["boats"]],
                "進入": [int(round(res["bf"]["boats"][b["boat_no"]]["ex_course"])) for b in res["rl"]["boats"]],
                "展示": [res["bf"]["boats"][b["boat_no"]]["exhibit"] for b in res["rl"]["boats"]],
                "1着AI勝率": [f"{p*100:.1f}%" for p in res["p1"]],
            })
            st.dataframe(p1_df, hide_index=True, use_container_width=True)

            top12 = res["tbl"].head(12)[["rank", "combo", "odds", "prob_ai", "prob_mkt", "prob_blend", "ev_blend"]].copy()
            top12["prob_ai"] = (top12["prob_ai"] * 100).round(1).astype(str) + "%"
            top12["prob_mkt"] = (top12["prob_mkt"] * 100).round(1).astype(str) + "%"
            top12["prob_blend"] = (top12["prob_blend"] * 100).round(1).astype(str) + "%"
            top12["ev_blend"] = (top12["ev_blend"] * 100).round(0).fillna(0).astype(int).astype(str) + "%"
            top12["odds"] = top12["odds"].round(1).astype(str) + "倍"
            top12.columns = ["順位", "買い目", "オッズ", "AI確率", "市場確率", "補正確率", "補正期待値"]
            st.dataframe(top12, hide_index=True, use_container_width=True)
