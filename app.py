import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

# ==============================================================================
# 基本設定・定数
# ==============================================================================
st.set_page_config(
    page_title="競艇AI 期待値スキャナー v3.5 SNIPER",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

JST = timezone(timedelta(hours=9))
BUNDLE_CANDIDATES = [
    "kyotei_v35_bundle.json.gz",
    "models/kyotei_v35_bundle.json.gz",
    "deploy/kyotei_v35_bundle.json.gz",
]

JCD_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}

STRONG_JCDS = {24, 7, 19, 18, 13, 14}  # 大村・蒲郡・下関・徳山・尼崎・鳴門
CAUTION_JCDS = {3, 4}                  # 江戸川・平和島（難水面）

GRADE_MAP = {"A1": 4.0, "A2": 3.0, "B1": 2.0, "B2": 1.0}
PRIOR_W1 = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.10, 5: 0.06, 6: 0.02}
PRIOR_W2 = {1: 0.73, 2: 0.39, 3: 0.34, 4: 0.27, 5: 0.19, 6: 0.08}
PRIOR_W3 = {1: 0.83, 2: 0.58, 3: 0.54, 4: 0.47, 5: 0.36, 6: 0.22}
DEFAULT_PROF = [
    0.0, 0.0, 0.0, 0.0, 0.167, 0.500,
    0.17, 0.045, 0.0, 0.08, 0.05, 0.025, 0.0,
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


# ==============================================================================
# モデル＆プロフィール読み込み（キャッシュ）
# ==============================================================================
@st.cache_resource(show_spinner="v3.5 AIエンジンを読み込み中...")
def load_v35_bundle():
    path = next((p for p in BUNDLE_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    m1 = lgb.Booster(model_str=bundle["models"]["m1"])
    m2 = lgb.Booster(model_str=bundle["models"]["m2"])
    m3 = lgb.Booster(model_str=bundle["models"]["m3"])

    combos_120 = bundle["combos_120"]
    combos_tuples = [(int(c[0]) - 1, int(c[2]) - 1, int(c[4]) - 1) for c in combos_120]
    pairs_30 = [(i, j) for i in range(6) for j in range(6) if i != j]
    pair_to_row = {p: idx for idx, p in enumerate(pairs_30)}

    return {
        "path": path,
        "version": bundle.get("version", "v3.5"),
        "train_races": bundle.get("train_races", 0),
        "date_min": bundle.get("date_min", ""),
        "date_max": bundle.get("date_max", ""),
        "m1": m1,
        "m2": m2,
        "m3": m3,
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


# ==============================================================================
# boatrace.jp リアルタイム取得（開催場・出走表・直前情報・3連単オッズ）
# ==============================================================================
def _get_soup(url: str, timeout: int = 12):
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return BeautifulSoup(r.content, "lxml")


def _to_float(s: str, default=np.nan):
    if s is None:
        return default
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else default


@st.cache_data(ttl=180, show_spinner=False)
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


@st.cache_data(ttl=180, show_spinner=False)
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
        txt = table.get_text(" ", strip=True)
        if "締切予定時刻" in txt:
            rows = table.find_all("tr")
            if len(rows) >= 2:
                times = re.findall(r"\d{1,2}:\d{2}", rows[1].get_text(" ", strip=True))
                if len(times) >= rno:
                    deadline = times[rno - 1]
                    break

    tbodies = soup.select("tbody.is-fs12")
    if len(tbodies) < 6:
        raise ValueError("出走表データを取得できませんでした（中止または未確定）")

    boats = []
    for idx, tb in enumerate(tbodies[:6], 1):
        tr0 = tb.find("tr")
        tds = tr0.find_all("td") if tr0 else []
        if len(tds) < 8:
            raise ValueError(f"{idx}号艇の出走表解析に失敗しました")

        info_td = tds[2]
        fs11 = info_td.select("div.is-fs11")
        id_grade_txt = fs11[0].get_text(" ", strip=True) if len(fs11) >= 1 else ""
        m_id = re.search(r"(\d{4})", id_grade_txt)
        m_gr = re.search(r"(A1|A2|B1|B2)", id_grade_txt)
        racer_id = int(m_id.group(1)) if m_id else -1
        grade_str = m_gr.group(1) if m_gr else "B1"

        name_div = info_td.select_one("div.is-fs18")
        name = re.sub(r"\s+", " ", name_div.get_text(strip=True)) if name_div else f"{idx}号艇"

        age_w_txt = fs11[1].get_text(" ", strip=True) if len(fs11) >= 2 else ""
        m_age = re.search(r"(\d{2})歳", age_w_txt)
        m_wgt = re.search(r"(\d{2}\.\d)kg", age_w_txt)
        age = float(m_age.group(1)) if m_age else 35.0
        weight = float(m_wgt.group(1)) if m_wgt else 52.0

        def nums_in(td):
            return [float(x) for x in re.findall(r"\d+\.\d+", td.get_text(" ", strip=True))]

        nat = nums_in(tds[4])
        loc = nums_in(tds[5])
        mot = nums_in(tds[6])
        boa = nums_in(tds[7])

        boats.append({
            "boat_no": idx,
            "racer_id": racer_id,
            "name": name,
            "grade_str": grade_str,
            "grade": GRADE_MAP.get(grade_str, 2.0),
            "age": age,
            "weight": weight,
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
        "weather_text": "",
        "boats": {
            b: {
                "exhibit": np.nan,
                "tilt": -0.5,
                "parts": 0.0,
                "parts_ring": 0.0,
                "parts_cnt": 0.0,
                "parts_text": "",
                "ex_course": float(b),
                "ex_st": np.nan,
                "ex_f": 0.0,
                "ex_l": 0.0,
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
                bf["boats"][idx]["parts_text"] = p_txt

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
                val = _to_float(t_txt, 0.02)
                bf["boats"][bno]["ex_st"] = -abs(val)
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
        bf["weather_text"] = f"風速{bf['wind_speed']:.0f}m / 波高{bf['wave_height']:.0f}cm"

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
# v3.5 特徴量生成＆条件付き120通り厳密推論（学習時と100%同一）
# ==============================================================================
def build_v35_features_and_predict(eng, jcd: int, rno: int, rl: dict, bf: dict):
    feat = {
        "jcd": int(jcd),
        "rno": float(rno),
        "wind_speed": float(bf["wind_speed"]),
        "wave_height": float(bf["wave_height"]),
    }

    racer_cols = eng["racer_cols"]
    prof_racer = eng["prof_racer"]
    prof_course = eng["prof_course"]
    prof_jcd = eng["prof_jcd"]

    boats_summary = []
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

        p_vals = prof_racer.get(str(rid), DEFAULT_PROF)
        for col_name, val in zip(racer_cols, p_vals):
            feat[f"b{b}_{col_name}"] = float(val)

        cn, cw1, cw2, cw3, cst, cst_cnt = prof_course.get(f"{rid}_{pc}", [0, 0, 0, 0, 0.0, 0])
        m_crs = 8.0
        feat[f"b{b}_p_crs_n"] = float(cn)
        feat[f"b{b}_p_crs_win1"] = (cw1 + m_crs * PRIOR_W1[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_win2"] = (cw2 + m_crs * PRIOR_W2[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_win3"] = (cw3 + m_crs * PRIOR_W3[pc]) / (cn + m_crs)
        feat[f"b{b}_p_crs_st"] = (cst + 4.0 * 0.17) / (cst_cnt + 4.0)

        jn, jw3 = prof_jcd.get(f"{rid}_{jcd}", [0, 0])
        feat[f"b{b}_p_jcd_3ren"] = (jw3 + 10.0 * 0.50) / (jn + 10.0)

        boats_summary.append({
            "枠": b,
            "選手": f"{b_info['name']} ({b_info['grade_str']})",
            "展示コース": pc,
            "展示": None if np.isnan(b_bf["exhibit"]) else round(b_bf["exhibit"], 2),
            "展示ST": (
                f"F{abs(b_bf['ex_st']):.2f}" if b_bf["ex_f"] >= 1 else
                ("L" if b_bf["ex_l"] >= 1 else ("" if np.isnan(b_bf["ex_st"]) else f".{int(round(b_bf['ex_st']*100)):02d}"))
            ),
            "チルト": b_bf["tilt"],
            "部品": b_bf["parts_text"],
            "勝率": b_info["nat_win"],
            "ﾓｰﾀｰ": b_info["motor_2ren"],
            "90日F": int(feat[f"b{b}_p_f_90d"]),
            "裏切率": f"{feat[f'b{b}_p_betray_rate']*100:.0f}%",
        })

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

    cdiffs = [abs(feat[f"b{b}_ex_cdiff"]) for b in range(1, 7)]
    has_move = 1.0 if sum(cdiffs) > 0 else 0.0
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

    c_win = win_v[course_order]
    c_ex = ex_v[course_order]
    c_st = st_v[course_order]
    c_est = est_v[course_order]
    c_f90 = f90_v[course_order]
    c_cw1 = cw1_v[course_order]
    c_tilt = tilt_v[course_order]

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
        r["cond_w1"] = w1
        r["cond_w1_course"] = c1
        r["cond_w1_win"] = float(ref_win[w1])
        r["cond_w1_st"] = float(ref_st[w1])
        r["cond_w1_ex"] = float(ref_ex[w1])
        r["cond_w1_is_in"] = 1 if c1 <= 1.5 else 0
        r["cond_w1_kado"] = 1 if c1 >= 3.5 else 0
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
        r["cond_w1"] = w1
        r["cond_w1_course"] = c1
        r["cond_w1_win"] = float(ref_win[w1])
        r["cond_w1_st"] = float(ref_st[w1])
        r["cond_w1_ex"] = float(ref_ex[w1])
        r["cond_w1_is_in"] = 1 if c1 <= 1.5 else 0
        r["cond_w1_kado"] = 1 if c1 >= 3.5 else 0
        r["cond_w2"] = w2
        r["cond_pair12"] = w1 * 6 + w2
        r["cond_w2_course"] = c2
        r["cond_w2_win"] = float(ref_win[w2])
        r["cond_c12_diff"] = c2 - c1
        rows3.append(r)
    X3 = pd.DataFrame(rows3)[eng["cols_3rd"]]
    for c in eng["cols_3rd"]:
        X3[c] = X3[c].astype(np.int32 if c in ("jcd", "cond_w1", "cond_w2", "cond_pair12") else np.float32)
    p3_raw = np.clip(eng["m3"].predict(X3), eps, 1.0)

    p120 = np.zeros(120, dtype=np.float64)
    pair_to_row = eng["pair_to_row"]
    for c_i, (i, j, k) in enumerate(eng["combos_tuples"]):
        row3 = p3_raw[pair_to_row[(i, j)]].copy()
        row3[i] = 0.0
        row3[j] = 0.0
        p3_val = row3[k] / max(row3.sum(), eps)
        p120[c_i] = p1[i] * p2_cond[i, j] * p3_val
    p120 = np.clip(p120, eps, 1.0)
    p120 /= p120.sum()

    return {
        "p1": p1,
        "p120": p120,
        "has_move": bool(has_move > 0.5),
        "wind_speed": float(bf["wind_speed"]),
        "wave_height": float(bf["wave_height"]),
        "b1_grade": rl["boats"][0]["grade_str"],
        "boats_df": pd.DataFrame(boats_summary),
    }


def analyze_single_race(eng, hd: str, jcd: int, rno: int, require_bf: bool = False):
    rl = fetch_racelist(hd, jcd, rno)
    bf = fetch_beforeinfo(hd, jcd, rno)
    if require_bf and not bf["bf_ok"]:
        return None
    odds = fetch_odds3t(hd, jcd, rno)
    pred = build_v35_features_and_predict(eng, jcd, rno, rl, bf)

    order = np.argsort(-pred["p120"])
    rows = []
    for rank, idx in enumerate(order, 1):
        combo = eng["combos_120"][idx]
        prob = float(pred["p120"][idx])
        od = odds.get(combo, np.nan)
        ev = prob * od if not np.isnan(od) else np.nan
        rows.append({
            "AI順位": rank,
            "買い目": combo,
            "AI確率(%)": round(prob * 100, 2),
            "実オッズ": None if np.isnan(od) else round(od, 1),
            "期待値": None if np.isnan(ev) else round(ev, 2),
            "適正オッズ": round(1.0 / max(prob, 1e-6), 1),
            "_prob": prob,
            "_odds": od,
            "_ev": ev,
        })

    return {
        "jcd": jcd,
        "venue": JCD_NAMES.get(jcd, str(jcd)),
        "rno": rno,
        "deadline": rl["deadline"],
        "bf_ok": bf["bf_ok"],
        "has_move": pred["has_move"],
        "wind_speed": pred["wind_speed"],
        "wave_height": pred["wave_height"],
        "p_b1": float(pred["p1"][0]),
        "b1_grade": pred["b1_grade"],
        "boats_df": pred["boats_df"],
        "table": pd.DataFrame(rows),
        "p1": pred["p1"],
    }


# ==============================================================================
# 🎯 スナイパー判定（レース単位の最適買い目セット自動探索）＆資金配分
# ==============================================================================
def evaluate_sniper_race(
    tbl: pd.DataFrame,
    max_rank: int,
    min_prob_pct: float,
    min_single_ev: float,
    max_pts: int,
    min_hit_pct: float,
    min_synth_ev: float,
):
    cand = tbl[
        (tbl["AI順位"] <= max_rank)
        & (tbl["_prob"] >= min_prob_pct / 100.0)
        & (tbl["_odds"].notna())
        & (tbl["_ev"] >= min_single_ev)
    ].copy()

    if cand.empty:
        return None

    cand["_balance"] = cand["_prob"] * np.maximum(cand["_ev"] - 1.0, 0.01)

    orderings = [
        cand.sort_values("_ev", ascending=False),
        cand.sort_values("_prob", ascending=False),
        cand.sort_values("_balance", ascending=False),
    ]

    qualified = []
    near_list = []

    for ordered in orderings:
        lim = min(len(ordered), max_pts)
        for k in range(1, lim + 1):
            sub = ordered.iloc[:k]
            probs = sub["_prob"].values
            odds = sub["_odds"].values
            hit_prob = float(probs.sum())
            inv_sum = float(np.sum(1.0 / np.maximum(odds, 1.0)))
            synth_odds = 1.0 / max(inv_sum, 1e-9)
            synth_ev = hit_prob * synth_odds

            item = {
                "picks": sub.sort_values("AI順位").reset_index(drop=True),
                "n_pts": k,
                "hit_prob": hit_prob,
                "synth_odds": synth_odds,
                "synth_ev": synth_ev,
            }
            if hit_prob >= (min_hit_pct / 100.0) and synth_ev >= min_synth_ev:
                qualified.append(item)
            else:
                near_list.append(item)

    if qualified:
        best = max(qualified, key=lambda x: (round(x["synth_ev"], 4), x["hit_prob"]))
        best["status"] = "SNIPER"
        return best

    if near_list:
        min_h = min_hit_pct / 100.0
        best = max(
            near_list,
            key=lambda x: (1 if x["hit_prob"] >= min_h * 0.7 else 0, x["synth_ev"], x["hit_prob"]),
        )
        best["status"] = "NEAR" if (best["synth_ev"] >= 1.20 and best["hit_prob"] >= min_h * 0.7) else "PASS"
        return best

    return None


def allocate_budget(df_picks: pd.DataFrame, budget: int, mode: str = "均等払戻(合成オッズ型)"):
    if df_picks.empty or budget < 100:
        return df_picks.assign(配分額=0, 想定払戻=0)

    work = df_picks.copy().reset_index(drop=True)
    max_affordable = max(1, budget // 100)
    if len(work) > max_affordable:
        work = work.sort_values("_ev", ascending=False).head(max_affordable).reset_index(drop=True)

    odds = work["_odds"].values
    evs = work["_ev"].values

    if mode.startswith("均等払戻"):
        weights = 1.0 / np.maximum(odds, 1.0)
    else:
        edge = np.maximum(evs - 1.0, 0.01)
        weights = edge / np.maximum(odds - 1.0, 0.5)
    weights /= weights.sum()

    raw = np.floor((budget * weights) / 100.0) * 100.0
    raw = np.maximum(raw, 100.0)
    while raw.sum() > budget and (raw > 100.0).any():
        idx_max = int(np.argmax(raw))
        raw[idx_max] -= 100.0

    rem = int(budget - raw.sum())
    while rem >= 100 and len(raw) > 0:
        if mode.startswith("均等払戻"):
            idx_add = int(np.argmin(raw * odds))
        else:
            idx_add = int(np.argmax(evs))
        raw[idx_add] += 100.0
        rem -= 100

    work["配分額"] = raw.astype(int)
    work["想定払戻"] = (raw * odds).round(0).astype(int)
    return work


def race_badges(info: dict):
    badges = []
    if info["has_move"]:
        badges.append("🔥枠崩れ")
    if info["p_b1"] >= 0.70:
        badges.append("🛡️イン鉄板")
    if info["wind_speed"] >= 5.0:
        badges.append(f"⚠️強風{info['wind_speed']:.0f}m")
    if info["jcd"] in STRONG_JCDS:
        badges.append("⭐得意場")
    if info["jcd"] in CAUTION_JCDS:
        badges.append("⚡難水面")
    if not info["bf_ok"]:
        badges.append("⏳展示前")
    return " ".join(badges)


# ==============================================================================
# UI メイン
# ==============================================================================
eng = load_v35_bundle()
if eng is None:
    st.error("モデルファイル `kyotei_v35_bundle.json.gz` が見つかりません。")
    st.stop()

now_jst = datetime.now(JST)
hd_today = now_jst.strftime("%Y%m%d")

st.title("🎯 競艇AI 期待値スキャナー v3.5 SNIPER")
st.caption(
    f"学習データ: 全{eng['train_races']:,}R ({eng['date_min']}〜{eng['date_max']}) ／ "
    f"条件付き3連単AI ＋ スナイパー自動判定搭載"
)

with st.sidebar:
    st.header("🎯 スナイパー判定基準")
    sniper_min_ev_pct = st.slider("レース合成期待値（下限 %）", 110, 250, 150, 5)
    sniper_min_hit_pct = st.slider("合算AI的中率（下限 %）", 20, 70, 45, 5)
    sniper_max_pts = st.slider("最大買い目点数（点）", 3, 15, 10, 1)

    st.divider()
    st.header("⚙️ 買い目・水面フィルター")
    ev_min = st.slider("買い目単体の期待値（EV）下限", 0.90, 2.00, 1.10, 0.05)
    max_rank = st.slider("AI予測順位の上限（推奨15位）", 1, 30, 15, 1)
    min_prob_pct = st.slider("買い目単体のAI確率下限 (%)", 0.2, 5.0, 0.5, 0.1)
    exclude_wind5 = st.checkbox("強風（5m以上）レースを除外", value=True)
    only_bf_ok = st.checkbox("展示確定（直前情報あり）のみ対象", value=True)
    only_move = st.checkbox("🔥 枠崩れレースのみに絞る", value=False)

    st.divider()
    st.header("💰 資金配分設定")
    budget = st.number_input("1レース投資予算（円）", min_value=500, max_value=200000, value=9000, step=500)
    alloc_mode = st.radio("資金配分方式", ["均等払戻(合成オッズ型)", "期待値傾斜(ケリー風)"])
    scan_window_min = st.slider("全場スキャン対象（締切まで何分以内）", 5, 120, 45, 5)

sniper_min_ev = sniper_min_ev_pct / 100.0

tab_scan, tab_single = st.tabs(["🎯 全場スナイパースキャン", "🔍 個別レース徹底分析"])

with tab_scan:
    st.markdown(
        f"**SNIPER合格基準**：`{sniper_max_pts}`点以内 ／ 合算AI的中率 **`{sniper_min_hit_pct}%`** 以上 ／ "
        f"レース合成期待値 **`{sniper_min_ev_pct}%`** 以上 ／ 予算 **`{int(budget):,}円`**"
        + (" ／ 強風5m+除外" if exclude_wind5 else "")
    )

    if st.button("🚀 いま締切が近い全レースをスナイパースキャン", type="primary", use_container_width=True):
        with st.spinner("本日の開催場と締切時刻を確認中..."):
            venues = fetch_today_venues(hd_today)
            if not venues:
                st.warning("本日の開催場を取得できませんでした。")
            else:
                targets = []
                now_hm = now_jst.hour * 60 + now_jst.minute
                for jcd in venues:
                    try:
                        dls = fetch_venue_deadlines(hd_today, jcd)
                    except Exception:
                        continue
                    for rno, hm in dls.items():
                        try:
                            hh, mm = map(int, hm.split(":"))
                            diff = (hh * 60 + mm) - now_hm
                            if 1 <= diff <= scan_window_min:
                                targets.append((jcd, rno, hm, diff))
                        except Exception:
                            continue

                if not targets:
                    st.info(
                        f"現在から {scan_window_min} 分以内に締切のレースはありません。"
                        "左上のメニュー（>）から対象時間を広げるか、「個別レース徹底分析」をお使いください。"
                    )
                else:
                    prog = st.progress(0.0, text=f"{len(targets)} レースを並列スキャン中...")
                    sniper_races = []
                    near_races = []
                    all_single_hits = []
                    scanned_cnt = 0
                    done_cnt = 0

                    def _job(item):
                        jcd_, rno_, hm_, diff_ = item
                        try:
                            res = analyze_single_race(eng, hd_today, jcd_, rno_, require_bf=only_bf_ok)
                            if res:
                                res["remain_min"] = diff_
                            return res
                        except Exception:
                            return None

                    with ThreadPoolExecutor(max_workers=6) as ex:
                        futs = [ex.submit(_job, t) for t in targets]
                        for fut in as_completed(futs):
                            done_cnt += 1
                            prog.progress(done_cnt / len(targets), text=f"スキャン中 ({done_cnt}/{len(targets)}R)...")
                            res = fut.result()
                            if res is None:
                                continue
                            if exclude_wind5 and res["wind_speed"] >= 5.0:
                                continue
                            if only_move and not res["has_move"]:
                                continue
                            scanned_cnt += 1

                            ev_pack = evaluate_sniper_race(
                                res["table"],
                                max_rank=max_rank,
                                min_prob_pct=min_prob_pct,
                                min_single_ev=ev_min,
                                max_pts=sniper_max_pts,
                                min_hit_pct=sniper_min_hit_pct,
                                min_synth_ev=sniper_min_ev,
                            )
                            if ev_pack is not None:
                                res["sniper"] = ev_pack
                                if ev_pack["status"] == "SNIPER":
                                    sniper_races.append(res)
                                elif ev_pack["status"] == "NEAR":
                                    near_races.append(res)

                            tbl = res["table"]
                            filt = tbl[
                                (tbl["AI順位"] <= max_rank)
                                & (tbl["_prob"] >= min_prob_pct / 100.0)
                                & (tbl["_ev"] >= ev_min)
                            ]
                            for _, row in filt.iterrows():
                                all_single_hits.append({
                                    "場・R": f"{res['venue']} {res['rno']}R",
                                    "締切": f"{res['deadline']} (残{res['remain_min']}分)",
                                    "特徴": race_badges(res),
                                    "買い目": row["買い目"],
                                    "AI順位": int(row["AI順位"]),
                                    "AI確率(%)": row["AI確率(%)"],
                                    "実オッズ": row["実オッズ"],
                                    "期待値": row["期待値"],
                                })
                    prog.empty()

                    st.subheader(f"🎯 SNIPER 狙い撃ちレース（{len(sniper_races)}R / 解析{scanned_cnt}R）")
                    if not sniper_races:
                        st.info(
                            f"現在、SNIPER基準（{sniper_max_pts}点以内・合算的中{sniper_min_hit_pct}%+・"
                            f"合成期待値{sniper_min_ev_pct}%+）を満たすレースはありません（見送り推奨）。"
                        )
                    else:
                        sniper_races.sort(key=lambda x: (-x["sniper"]["synth_ev"], x["remain_min"]))
                        for res in sniper_races:
                            sp = res["sniper"]
                            alloc = allocate_budget(sp["picks"], int(budget), alloc_mode)
                            invest = int(alloc["配分額"].sum())
                            min_ret = int(alloc["想定払戻"].min())
                            max_ret = int(alloc["想定払戻"].max())
                            avg_ret = int(round(alloc["想定払戻"].mean()))
                            exp_profit = int(round(invest * (sp["synth_ev"] - 1.0)))

                            st.success(
                                f"🎯 **SNIPER判定：{res['venue']} {res['rno']}R**（締切 {res['deadline']} / 残{res['remain_min']}分） "
                                f"{race_badges(res)}"
                            )
                            k1, k2, k3, k4 = st.columns(4)
                            k1.metric("レース合成期待値", f"{sp['synth_ev']*100:.1f}%")
                            k2.metric("合算AI的中率", f"{sp['hit_prob']*100:.1f}% ({sp['n_pts']}点)")
                            k3.metric("合成オッズ", f"{sp['synth_odds']:.2f}倍")
                            k4.metric(
                                f"想定払戻（投資{invest:,}円）",
                                f"{avg_ret:,}円",
                                delta=f"期待収支 +{exp_profit:,}円 (幅 {min_ret:,}〜{max_ret:,}円)",
                            )
                            st.dataframe(
                                alloc[["AI順位", "買い目", "AI確率(%)", "実オッズ", "期待値", "配分額", "想定払戻"]],
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.divider()

                    if near_races:
                        near_races.sort(key=lambda x: (-x["sniper"]["synth_ev"], x["remain_min"]))
                        st.subheader(f"🟡 準スナイパー候補（合成期待値120%以上・{len(near_races)}R）")
                        for res in near_races:
                            sp = res["sniper"]
                            alloc = allocate_budget(sp["picks"], int(budget), alloc_mode)
                            avg_ret = int(round(alloc["想定払戻"].mean()))
                            with st.expander(
                                f"{res['venue']} {res['rno']}R（残{res['remain_min']}分） {race_badges(res)} ｜ "
                                f"合成EV {sp['synth_ev']*100:.0f}%・合算的中 {sp['hit_prob']*100:.1f}%・"
                                f"{sp['n_pts']}点・想定払戻 {avg_ret:,}円",
                                expanded=False,
                            ):
                                st.dataframe(
                                    alloc[["AI順位", "買い目", "AI確率(%)", "実オッズ", "期待値", "配分額", "想定払戻"]],
                                    use_container_width=True,
                                    hide_index=True,
                                )

                    if all_single_hits:
                        with st.expander(f"📋 全レース単体EV {ev_min:.2f}+ 買い目一覧（{len(all_single_hits)}点）", expanded=False):
                            df_hits = pd.DataFrame(all_single_hits).sort_values("期待値", ascending=False).reset_index(drop=True)
                            st.dataframe(df_hits, use_container_width=True, hide_index=True)

with tab_single:
    try:
        venues_today = fetch_today_venues(hd_today)
    except Exception:
        venues_today = list(range(1, 25))
    if not venues_today:
        venues_today = list(range(1, 25))

    c1, c2 = st.columns([2, 1])
    with c1:
        sel_jcd = st.selectbox(
            "競艇場を選択",
            venues_today,
            format_func=lambda x: (
                f"{x:02d} {JCD_NAMES.get(x, '')}"
                + (" ⭐得意" if x in STRONG_JCDS else (" ⚡難水面" if x in CAUTION_JCDS else ""))
            ),
        )
    with c2:
        sel_rno = st.selectbox("レース番号", list(range(1, 13)), format_func=lambda x: f"{x}R")

    if st.button("🔍 このレースをv3.5 AIでスナイパー判定する", type="primary", use_container_width=True):
        with st.spinner(f"{JCD_NAMES[sel_jcd]} {sel_rno}R の出走表・直前情報・オッズを取得中..."):
            try:
                info = analyze_single_race(eng, hd_today, sel_jcd, sel_rno, require_bf=False)
            except Exception as e:
                st.error(f"データ取得エラー: {e}")
                info = None

        if info:
            st.subheader(f"{info['venue']} {info['rno']}R（締切 {info['deadline'] or '--:--'}）")
            badges = race_badges(info)
            if badges:
                st.markdown(f"**判定タグ**：{badges}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AI予測 1号艇勝率", f"{info['p_b1']*100:.1f}%")
            m2.metric("風速 / 波高", f"{info['wind_speed']:.0f}m / {info['wave_height']:.0f}cm")
            m3.metric("展示進入", "🔥 枠崩れあり" if info["has_move"] else "枠なり")
            m4.metric("直前情報", "✅ 確定" if info["bf_ok"] else "⏳ 展示前(参考)")

            if info["wind_speed"] >= 5.0:
                st.warning("⚠️ 風速5m以上の強風水面です（検証データでは回収率が大きく低下する見送り推奨ゾーンです）。")
            if info["has_move"]:
                st.info("🔥 展示で進入の動きを検出！v3.5が最も強い稼ぎ場（検証Top1回収93.0%）です。")

            sp = evaluate_sniper_race(
                info["table"],
                max_rank=max_rank,
                min_prob_pct=min_prob_pct,
                min_single_ev=ev_min,
                max_pts=sniper_max_pts,
                min_hit_pct=sniper_min_hit_pct,
                min_synth_ev=sniper_min_ev,
            )

            st.markdown("#### 🎯 スナイパー判定 ＆ 最適買い目セット")
            if sp is None:
                st.info("条件を満たす高期待値の買い目がありません（見送り推奨）。")
            else:
                alloc = allocate_budget(sp["picks"], int(budget), alloc_mode)
                invest = int(alloc["配分額"].sum())
                avg_ret = int(round(alloc["想定払戻"].mean()))
                exp_profit = int(round(invest * (sp["synth_ev"] - 1.0)))

                if sp["status"] == "SNIPER" and not (exclude_wind5 and info["wind_speed"] >= 5.0):
                    st.success(
                        f"🎯 **SNIPER合格！** ｜ {sp['n_pts']}点・合算AI的中率 **{sp['hit_prob']*100:.1f}%** ・"
                        f"合成オッズ **{sp['synth_odds']:.2f}倍** ・レース合成期待値 **{sp['synth_ev']*100:.1f}%**"
                    )
                elif sp["status"] == "NEAR":
                    st.warning(
                        f"🟡 **準スナイパー（基準にあと一歩）** ｜ {sp['n_pts']}点・合算AI的中率 **{sp['hit_prob']*100:.1f}%** ・"
                        f"合成オッズ **{sp['synth_odds']:.2f}倍** ・レース合成期待値 **{sp['synth_ev']*100:.1f}%**"
                    )
                else:
                    st.info(
                        f"⬜ **見送り判定（基準未満）** ｜ 最良セット: {sp['n_pts']}点・合算的中 {sp['hit_prob']*100:.1f}% ・"
                        f"合成期待値 {sp['synth_ev']*100:.1f}%"
                    )

                s1, s2, s3 = st.columns(3)
                s1.metric("投資合計", f"{invest:,}円")
                s2.metric("想定払戻（均等目安）", f"{avg_ret:,}円")
                s3.metric("期待収支", f"{exp_profit:+,}円")

                st.dataframe(
                    alloc[["AI順位", "買い目", "AI確率(%)", "実オッズ", "期待値", "配分額", "想定払戻"]],
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("#### 🚤 出走表・直前情報・選手プロフィール")
            st.dataframe(info["boats_df"], use_container_width=True, hide_index=True)

            st.markdown("#### 📊 AI予測 TOP15（オッズ・期待値一覧）")
            st.dataframe(
                info["table"].head(15)[["AI順位", "買い目", "AI確率(%)", "実オッズ", "期待値", "適正オッズ"]],
                use_container_width=True,
                hide_index=True,
            )
