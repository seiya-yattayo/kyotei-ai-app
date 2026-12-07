import gzip
import json
import os
import re
import unicodedata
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
# 基本設定＆スマホ操作最適化CSS
# ==============================================================================
st.set_page_config(page_title="競艇AI v5.2 3連単スナイパー", page_icon="🚤", layout="wide")

st.markdown(
    """
    <style>
    div.block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 6.0rem !important;
    }
    div[data-testid="stCheckbox"] label {
        padding: 4px 0px;
    }
    div.stButton > button {
        min-height: 2.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

JST = timezone(timedelta(hours=9))
BUNDLE_PATH = "kyotei_v50_bundle.json.gz"
STORE_SCHEMA_VER = "v52_sched_opt2"

JCD_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}

# 3,277R＋2,257R検証に基づく開催場ランク＆傾向
VENUE_META = {
    24: {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "AIよりイン逃げ+10.3pt（1頭消し注意・1頭期待値◎）"},
    19: {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "1-15位77.5%・3-15位+12.0pt・イン逃げ+6.9pt"},
    7:  {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "イン逃げ+8.8pt・3-15位+5.1pt"},
    23: {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "1-15位69.4%（+4.2pt）・イン逃げ+4.7pt"},
    11: {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "1-15位69.2%・3-15位+5.5pt"},
    17: {"tier": "S", "icon": "🏆", "badge": "🏆主戦場", "note": "イン逃げ+5.1pt・3-15位+4.1pt"},
    8:  {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "安定・素直な水面（1-15位67.1%）"},
    9:  {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "予測と実測がほぼ一致（1-15位66.1%）"},
    6:  {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "予測と実測がほぼ一致（1-15位63.0%）"},
    13: {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "1-15位は安定だが3-15位やや抜け注意（-4.5pt）"},
    5:  {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "インやや飛びやすい（-6.8pt）・3-15位+2.4pt"},
    15: {"tier": "A", "icon": "🟢", "badge": "🟢標準", "note": "1号艇は正確だが3-15位やや抜け注意（-4.6pt）"},
    18: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "直近イン飛び多め（-7.3pt）・1-15位-5.3pt"},
    2:  {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "15位内は+4.5ptだが1着44.5%と荒れやすい"},
    10: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "1着的中47.0%とやや波乱傾向"},
    20: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "検証サンプル少（71R）・3-15位-9.4pt"},
    12: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "検証サンプル少（72R）・インやや飛び（-7.1pt）"},
    21: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "開催実績・展示気配で慎重判断"},
    22: {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": "開催実績・展示気配で慎重判断"},
    16: {"tier": "C", "icon": "⛔", "badge": "⛔要注意", "note": "1-15位50.8%（予測より-10.0pt抜け・除外推奨）"},
    4:  {"tier": "C", "icon": "⛔", "badge": "⛔要注意", "note": "1-15位47.4%（予測より-7.7pt抜け・除外推奨）"},
    3:  {"tier": "C", "icon": "⛔", "badge": "⛔要注意", "note": "1-15位52.0%（難水面・予測より-5.2pt抜け）"},
    14: {"tier": "C", "icon": "⛔", "badge": "⛔要注意", "note": "3-15位-7.6pt抜け・難水面"},
    1:  {"tier": "C", "icon": "⛔", "badge": "⛔要注意", "note": "1-15位54.5%・荒れやすくブレ大"},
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
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.boatrace.jp/",
    "Upgrade-Insecure-Requests": "1",
}


def get_venue_meta(jcd: int) -> dict:
    return VENUE_META.get(jcd, {"tier": "B", "icon": "⚠️", "badge": "⚠️様子見", "note": ""})


def filter_venues_by_scope(today_venues: list, scope: str) -> list:
    if scope == "🏆主戦場のみ":
        return [j for j in today_venues if get_venue_meta(j)["tier"] == "S"]
    if scope == "🏆主戦場＋🟢標準":
        return [j for j in today_venues if get_venue_meta(j)["tier"] in ("S", "A")]
    if scope == "本日全場(⛔除く)":
        return [j for j in today_venues if get_venue_meta(j)["tier"] != "C"]
    return list(today_venues)


# ==============================================================================
# 当日データ共有キャッシュ（スマホ再起動でも時刻表・確定精査結果を即復元）
# ==============================================================================
@st.cache_resource
def get_daily_store():
    return {
        "hd": "",
        "schema": STORE_SCHEMA_VER,
        "base": {},       # key -> 朝イチ出走表・仮予測・締切時刻
        "confirmed": {},  # key -> 確定結果・最終オッズ・本番Top15・info_ev
        "base_ts": "",
        "conf_ts": "",
    }


def ensure_store_today(hd: str) -> dict:
    store = get_daily_store()
    if store["hd"] != hd or store.get("schema") != STORE_SCHEMA_VER:
        store["hd"] = hd
        store["schema"] = STORE_SCHEMA_VER
        store["base"].clear()
        store["confirmed"].clear()
        store["base_ts"] = ""
        store["conf_ts"] = ""
    return store


# ==============================================================================
# ノーキーパッド選択ヘルパー（スマホでキーボードが出ないUI）
# ==============================================================================
def touch_single_select(label: str, options: list, default_val, key: str):
    if not options:
        return None
    if default_val not in options:
        default_val = options[0]
    last_key = f"_last_{key}"
    if last_key not in st.session_state or st.session_state[last_key] not in options:
        st.session_state[last_key] = default_val

    if hasattr(st, "pills"):
        val = st.pills(label, options, default=st.session_state[last_key], selection_mode="single", key=key)
        if val is None:
            val = st.session_state[last_key]
        else:
            st.session_state[last_key] = val
        return val
    idx = options.index(st.session_state[last_key])
    val = st.radio(label, options, index=idx, horizontal=True, key=key)
    st.session_state[last_key] = val
    return val


def touch_multi_select(label: str, options: list, key: str):
    if not options:
        return []
    if hasattr(st, "pills"):
        val = st.pills(label, options, selection_mode="multi", key=key)
        return list(val) if val else []
    st.caption(label)
    selected = []
    cols = st.columns(2)
    for i, opt in enumerate(options):
        if cols[i % 2].checkbox(opt, key=f"{key}_{i}"):
            selected.append(opt)
    return selected


# ==============================================================================
# モデル読み込み（v5.0：風向き・レース格・今節成績＆勝負駆け搭載）
# ==============================================================================
@st.cache_resource(show_spinner="v5.0 AIモデルを読み込み中...")
def load_v50_bundle():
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
        "version": bundle.get("version", "v5.0"),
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


def make_neutral_beforeinfo() -> dict:
    """朝イチ（展示前）の仮計算用ダミー直前情報"""
    return {
        "bf_ok": False,
        "wind_speed": 2.0,
        "wave_height": 2.0,
        "wind_num": 17,
        "boats": {
            b: {
                "exhibit": np.nan, "tilt": -0.5, "parts": 0.0, "parts_ring": 0.0,
                "parts_cnt": 0.0, "parts_str": "-", "ex_course": float(b), "ex_st": np.nan,
                "ex_f": 0.0, "ex_l": 0.0,
            }
            for b in range(1, 7)
        },
    }


@st.cache_data(ttl=300, show_spinner=False)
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

    r_title_el = soup.select_one("h3.title16_titleDetail__add2020")
    raw_title = r_title_el.get_text(" ", strip=True) if r_title_el else ""
    race_name = re.sub(r"\s*\d{3,4}m\s*", "", raw_title).strip() or "一般"
    race_class = classify_race_name(race_name)

    day_in_series = 3
    day_label = ""
    tabs = soup.select("ul.tab2_tabs li")
    for idx_t, li in enumerate(tabs, 1):
        cls = li.get("class", [])
        if "is-active2" in cls or "is-active" in cls:
            t_txt = li.get_text(" ", strip=True)
            if "初日" in t_txt:
                day_in_series = 1
                day_label = "初日"
            elif "最終日" in t_txt:
                day_in_series = min(max(idx_t, 4), 7)
                day_label = "最終日"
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
        raise ValueError("本日は開催されていないか、出走表を取得できませんでした")

    boats = []
    for idx, tb in enumerate(tbodies[:6], 1):
        trs = tb.find_all("tr")
        tr0 = trs[0] if trs else None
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
    url = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}"
    soup = _get_soup(url)
    bf = make_neutral_beforeinfo()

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
                bf["boats"][idx]["parts_str"] = "・".join(items)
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
        for el in weather_box.select("p.weather1_bodyUnitImage"):
            for cls in el.get("class", []):
                m_wn = re.match(r"^is-wind(\d+)$", cls)
                if m_wn:
                    v = int(m_wn.group(1))
                    if 1 <= v <= 17:
                        bf["wind_num"] = v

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
    try:
        soup = _get_soup(url, timeout=10)
    except Exception:
        return None

    page_txt = soup.get_text(" ", strip=True)
    if "データがありません" in page_txt:
        return None

    results_3t = []
    for tb in soup.find_all("tbody"):
        trs = tb.find_all("tr")
        if not trs:
            continue
        first_tds = trs[0].find_all("td")
        if not first_tds:
            continue
        head_txt = unicodedata.normalize("NFKC", first_tds[0].get_text(strip=True))
        if head_txt != "3連単":
            continue

        for tr in trs:
            rows_num = tr.select("div.numberSet1_row")
            pay_els = tr.select("span.is-payout1")
            tds = tr.find_all("td")
            pop_val = None
            if tds:
                last_txt = unicodedata.normalize("NFKC", tds[-1].get_text(strip=True))
                if last_txt.isdigit():
                    pop_val = int(last_txt)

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
                    results_3t.append({"combo": combo, "payout": pay, "popularity": pop_val})
        if results_3t:
            break

    if not results_3t:
        return None

    kimarite = ""
    refund_boats = []
    for table in soup.find_all("table"):
        t_txt = table.get_text(" ", strip=True)
        if "決まり手" in t_txt and not kimarite:
            tb = table.find("tbody")
            if tb:
                m_km = re.search(r"(まくり差し|逃げ|差し|まくり|抜き|恵まれ)", tb.get_text(" ", strip=True))
                if m_km:
                    kimarite = m_km.group(1)
        if "返還" in t_txt and not refund_boats:
            tb = table.find("tbody")
            if tb:
                for sp in tb.select("span.numberSet1_number"):
                    d = unicodedata.normalize("NFKC", sp.get_text(strip=True))
                    if re.match(r"^[1-6]$", d) and d not in refund_boats:
                        refund_boats.append(d)

    return {
        "results_3t": results_3t,
        "kimarite": kimarite,
        "refund_boats": refund_boats,
    }


# ==============================================================================
# v5.0 推論エンジン（風向き・レース格・今節成績＆勝負駆け対応）
# ==============================================================================
def predict_v50(eng, jcd: int, rno: int, rl: dict, bf: dict):
    ws = float(bf["wind_speed"])
    wn = int(bf.get("wind_num", 17))
    if ws <= 0.0 or wn < 1 or wn > 16:
        wtail_cos, wcross_sin = 0.0, 0.0
        wind_dir_label = "無風" if ws <= 0.0 else "風向不明"
    else:
        theta = (wn - 5) * (2.0 * np.pi / 16.0)
        wtail_cos = float(np.cos(theta))
        wcross_sin = float(np.sin(theta))
        if wtail_cos >= 0.70:
            wind_dir_label = "追い風"
        elif wtail_cos <= -0.70:
            wind_dir_label = "向かい風"
        else:
            wind_dir_label = "横風"

    wtail_spd = wtail_cos * ws
    wcross_spd = wcross_sin * ws
    r_cls = int(rl["race_class"])
    day_in = int(np.clip(rl["day_in_series"], 1, 7))

    feat = {
        "jcd": int(jcd),
        "rno": float(rno),
        "wind_speed": ws,
        "wave_height": float(bf["wave_height"]),
        "v5_race_class": r_cls,
        "v5_day_in_series": float(day_in),
        "v5_is_day1": 1.0 if day_in == 1 else 0.0,
        "v5_wind_tail_cos": wtail_cos,
        "v5_wind_cross_sin": wcross_sin,
        "v5_wind_tail_spd": wtail_spd,
        "v5_wind_cross_spd": wcross_spd,
        "v5_strong_tail": max(wtail_spd - 2.5, 0.0),
        "v5_strong_head": max(-wtail_spd - 2.5, 0.0),
    }

    rids = []
    b_cur_rate = np.full(6, 5.2, dtype=np.float32)
    b_cur_runs = np.zeros(6, dtype=np.int32)
    b_out_qual = np.zeros(6, dtype=np.float32)
    boat_series_disp = []

    for bi, b_info in enumerate(rl["boats"]):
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

        ranks = b_info.get("cur_ranks", [])
        runs = len(ranks)
        b_cur_runs[bi] = runs
        if runs > 0:
            pts_sum = sum(PTS_MAP.get(rk, 2.0) for rk in ranks)
            ren3_cnt = sum(1 for rk in ranks if rk <= 3)
            raw_rate = pts_sum / runs
            sm_rate = (pts_sum + 2.0 * 5.2) / (runs + 2.0)
            sm_ren3 = (ren3_cnt + 2.0 * 0.5) / (runs + 2.0)
            last_rk = float(ranks[-1])
            if runs >= 2:
                need = 6.0 * (runs + 1) - pts_sum
                need_pts = float(np.clip(need, -2.0, 15.0))
                out_q = 1.0 if (r_cls == 1 and runs >= 3 and need > 10.5) else 0.0
            else:
                need_pts = 6.0
                out_q = 0.0
        else:
            raw_rate = np.nan
            sm_rate = 5.2
            sm_ren3 = 0.5
            last_rk = 3.5
            need_pts = 6.0
            out_q = 0.0

        b_cur_rate[bi] = sm_rate
        b_out_qual[bi] = out_q
        feat[f"v5_b{b}_cur_runs"] = float(runs)
        feat[f"v5_b{b}_cur_rate"] = float(sm_rate)
        feat[f"v5_b{b}_cur_ren3"] = float(sm_ren3)
        feat[f"v5_b{b}_cur_last"] = float(last_rk)
        feat[f"v5_b{b}_need_pts"] = float(need_pts)
        feat[f"v5_b{b}_out_qual"] = float(out_q)

        rank_str = "".join(str(x) for x in ranks) if ranks else "初走"
        rate_str = f"{raw_rate:.2f}" if not np.isnan(raw_rate) else "-"
        status_str = ""
        if r_cls == 1 and runs >= 3:
            if out_q > 0.5:
                status_str = "圏外"
            elif need_pts <= 1.0:
                status_str = "安全圏"
            elif need_pts <= 8.0:
                status_str = "勝負駆け"
            else:
                status_str = "1着条件"
        boat_series_disp.append({
            "rank_str": rank_str,
            "rate_str": rate_str,
            "status_str": status_str,
        })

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
    cur_rank = np.argsort(np.argsort(-b_cur_rate)) + 1

    form_gap_boats = [
        bi + 1 for bi in range(6)
        if b_cur_runs[bi] >= 2 and cur_rank[bi] <= 2 and win_rank[bi] >= 4 and (b_cur_rate[bi] - rate_mean) >= 0.6
    ]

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

    jv = eng["prof_jcd_v4"].get(str(jcd), DEFAULT_V4_JCD)
    r_vecs = [eng["prof_racer_v4"].get(str(rid), DEFAULT_V4_RACER) for rid in rids]
    c1_v, c2_v, c3_v, c4_v, c5_v, c6_v = (
        r_vecs[int(course_order[0])], r_vecs[int(course_order[1])],
        r_vecs[int(course_order[2])], r_vecs[int(course_order[3])],
        r_vecs[int(course_order[4])], r_vecs[int(course_order[5])],
    )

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

    X1 = pd.DataFrame([{c: feat.get(c, np.nan) for c in eng["cols_1st"]}])
    for c in eng["cols_1st"]:
        X1[c] = X1[c].astype(np.int32 if c in CAT_BASE else np.float32)
    p1 = np.clip(eng["m1"].predict(X1)[0], eps, 1.0)
    p1 = np.power(p1, t1)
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
            "cond_w1_nige": float(boat_nige[w1]),
            "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]),
            "cond_w1_cur_rate": float(b_cur_rate[w1]),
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
        row = np.where(row > 0, np.power(row, t2), 0.0)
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
            "cond_w1_nige": float(boat_nige[w1]),
            "cond_w1_makuri": float(boat_makuri[w1]),
            "cond_w1_msashi": float(boat_msashi[w1]),
            "cond_w1_cur_rate": float(b_cur_rate[w1]),
            "cond_w2": w2, "cond_pair12": w1 * 6 + w2, "cond_w2_course": c2,
            "cond_w2_win": float(ref_win[w2]),
            "cond_w2_cur_rate": float(b_cur_rate[w2]),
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
        row3 = np.where(row3 > 0, np.power(row3, t3), 0.0)
        p120[c_i] = p1[i] * p2_cond[i, j] * (row3[k] / max(row3.sum(), eps))
    p120 = np.clip(p120, eps, 1.0)
    p120 /= p120.sum()

    sorted_p = np.sort(p120)[::-1]
    order_str = "".join(str(int(b_i) + 1) for b_i in course_order)
    info = {
        "wind_dir_label": wind_dir_label,
        "wind_tail_spd": round(wtail_spd, 1),
        "has_move": int(has_move > 0.5),
        "order_str": order_str,
        "max_tilt": round(feat["race_max_tilt"], 1),
        "dash_st": float(feat["dash_vs_slow_st"]),
        "c1_nige": round(c1_v[0] * 100, 1),
        "c2_nigashi": round(c2_v[4] * 100, 1),
        "boat_series_disp": boat_series_disp,
        "top1_prob": float(sorted_p[0]),
        "top5_prob_5th": float(sorted_p[4]),
        "top15_prob": float(sorted_p[:15].sum()),
        "b1_prob": float(p1[0]),
        "form_gap_boats": form_gap_boats,
    }
    return p1, p120, info


# ==============================================================================
# レース帯シグナル・2,257R実測ベースの勝ち筋判定＆資金配分
# ==============================================================================
def get_race_signals(jcd: int, info: dict) -> dict:
    vm = get_venue_meta(jcd)
    top1_pct = info["top1_prob"] * 100.0
    b1_pct = info["b1_prob"] * 100.0
    tags = [vm["badge"]]
    notes = []

    if vm["tier"] == "C":
        notes.append(f"⛔ {JCD_NAMES[jcd]}は検証で15位圏外抜けが多い要注意場です（{vm['note']}）。")
    elif vm["tier"] == "S":
        notes.append(f"🏆 {JCD_NAMES[jcd]}はAIと好相性の主戦場です（{vm['note']}）。")

    is_chaos = top1_pct < 5.0
    is_honmei = top1_pct >= 16.0
    is_b1_under = 30.0 <= b1_pct < 40.0

    if is_chaos:
        tags.append("⛔超混戦")
        notes.append(f"⛔ AI1位が {top1_pct:.1f}%（5%未満の超混戦）：3〜15位は実測-3.5ptのため見送り推奨です。")
    elif is_honmei:
        tags.append("💎本命戦(16%↑)")
        notes.append(
            f"💎 AI1位 {top1_pct:.1f}%（本命戦）：2,257R検証で「AI1〜5位×期待値100〜155%」が回収128.2%（49R・最大DD 28,600円）の勝ち筋ゾーンです。"
        )

    if is_b1_under:
        tags.append("⚠️1号艇過小評価帯")
        notes.append(
            f"⚠️ 1号艇AI勝率 {b1_pct:.1f}%（30〜40%帯）：実測逃げ率42.3%（+7.2pt）のため1頭消し注意。1頭に期待値100〜135%があれば狙い目です。"
        )

    if info.get("form_gap_boats"):
        b_txt = ",".join(f"{b}号艇" for b in info["form_gap_boats"])
        tags.append(f"🔥今節ズレ({b_txt})")

    return {
        "vm": vm,
        "tags": tags,
        "notes": notes,
        "is_chaos": is_chaos,
        "is_honmei": is_honmei,
        "is_b1_under": is_b1_under,
    }


def _scale_budget(base_amt: int, max_loss: int) -> int:
    val = base_amt * (max_loss / 30000.0)
    return max(500, int(round(val / 100.0) * 100))


def calc_portfolio(picks_df: pd.DataFrame, budget: int, alloc_mode: str = "equal"):
    picks = picks_df[picks_df["odds"].notna() & (picks_df["odds"] > 0)].copy().reset_index(drop=True)
    if len(picks) == 0:
        return None

    hit_prob = float(picks["prob_ai"].sum())
    odds_arr = picks["odds"].values.astype(np.float64)
    prob_arr = picks["prob_ai"].values.astype(np.float64)
    ev_arr = picks["ev_ai"].values.astype(np.float64)
    is_main = ev_arr >= 1.0
    main_hit_prob = float(prob_arr[is_main].sum()) if is_main.any() else 0.0
    sub_cnt = int((~is_main).sum())

    synth_odds = 1.0 / max(float(np.sum(1.0 / np.maximum(odds_arr, 1.0))), 1e-9)
    synth_ev = hit_prob * synth_odds

    use_gaeshi = (alloc_mode == "honsen_gaeshi") and is_main.any() and (~is_main).any()
    gaeshi_note = ""

    if not use_gaeshi:
        w = 1.0 / np.maximum(odds_arr, 1.0)
        w /= w.sum()
        raw = np.maximum(np.floor((budget * w) / 100.0) * 100.0, 100.0)
        while raw.sum() > budget and (raw > 100.0).any():
            raw[int(np.argmax(raw))] -= 100.0
        rem = int(budget - raw.sum())
        while rem >= 100:
            raw[int(np.argmin(raw * odds_arr))] += 100.0
            rem -= 100
        actual_mode = "equal"
    else:
        raw = np.full(len(picks), 100.0, dtype=np.float64)
        sub_idxs = np.where(~is_main)[0]
        main_idxs = np.where(is_main)[0]

        for idx in sub_idxs:
            need_bet = np.ceil((budget / max(odds_arr[idx], 1.0)) / 100.0) * 100.0
            raw[idx] = max(100.0, need_bet)

        max_sub_total = max(budget - 100 * len(main_idxs), 100 * len(sub_idxs))
        if raw[sub_idxs].sum() > max_sub_total:
            gaeshi_note = "押さえ点数が多め／低配当のため、一部は完全元返し未満で配分しています。"
            while raw[sub_idxs].sum() > max_sub_total and (raw[sub_idxs] > 100.0).any():
                sub_max_i = sub_idxs[int(np.argmax(raw[sub_idxs]))]
                raw[sub_max_i] -= 100.0

        main_budget = int(budget - raw[sub_idxs].sum())
        if main_budget >= 100 * len(main_idxs):
            m_odds = odds_arr[main_idxs]
            mw = 1.0 / np.maximum(m_odds, 1.0)
            mw /= mw.sum()
            m_raw = np.maximum(np.floor((main_budget * mw) / 100.0) * 100.0, 100.0)
            while m_raw.sum() > main_budget and (m_raw > 100.0).any():
                m_raw[int(np.argmax(m_raw))] -= 100.0
            rem = int(main_budget - m_raw.sum())
            while rem >= 100:
                m_raw[int(np.argmin(m_raw * m_odds))] += 100.0
                rem -= 100
            raw[main_idxs] = m_raw
        actual_mode = "honsen_gaeshi"

    invest = int(raw.sum())
    picks["role"] = np.where(is_main, "🔥本線", "🛡️押さえ")
    picks["bet"] = raw.astype(int)
    picks["exp_return"] = (picks["bet"] * picks["odds"]).round(0).astype(int)
    weighted_ev = float(np.sum(picks["bet"].values * prob_arr * odds_arr) / max(invest, 1))
    exp_profit = int(round(invest * (weighted_ev - 1.0)))
    main_min_ret = int(picks.loc[is_main, "exp_return"].min()) if is_main.any() else int(picks["exp_return"].min())

    return {
        "picks": picks,
        "n_pts": len(picks),
        "hit_prob": hit_prob,
        "main_hit_prob": main_hit_prob,
        "sub_cnt": sub_cnt,
        "synth_odds": synth_odds,
        "synth_ev": synth_ev,
        "weighted_ev": weighted_ev,
        "exp_profit": exp_profit,
        "invest": invest,
        "min_return": int(picks["exp_return"].min()),
        "main_min_return": main_min_ret,
        "actual_mode": actual_mode,
        "gaeshi_note": gaeshi_note,
    }


def eval_bet_payout(picks_df: pd.DataFrame, res_data: dict) -> dict:
    """確定結果と返還艇を正確に反映して払戻・返還・収支を算出"""
    refund_set = set(res_data.get("refund_boats", []))
    win_map = {r["combo"]: int(r["payout"]) for r in res_data.get("results_3t", [])}

    invest = int(picks_df["bet"].sum())
    hit_pay = 0
    refund_amt = 0
    hit_list = []
    refund_list = []

    for _, row in picks_df.iterrows():
        combo = str(row["combo"])
        bet_amt = int(row["bet"])
        boats_in_combo = combo.split("-")
        if refund_set and any(b in refund_set for b in boats_in_combo):
            refund_amt += bet_amt
            refund_list.append(f"{combo}({bet_amt:,}円返還)")
        elif combo in win_map:
            pay_amt = int(round((bet_amt / 100.0) * win_map[combo]))
            hit_pay += pay_amt
            hit_list.append(f"{combo}（{bet_amt:,}円 → {pay_amt:,}円）")

    total_pay = hit_pay + refund_amt
    profit = total_pay - invest
    return {
        "invest": invest,
        "hit_pay": hit_pay,
        "refund_amt": refund_amt,
        "total_pay": total_pay,
        "profit": profit,
        "is_hit": hit_pay > 0,
        "is_full_refund": (hit_pay == 0 and refund_amt > 0 and refund_amt == invest),
        "hit_list": hit_list,
        "refund_list": refund_list,
    }


def judge_bet_plan_v52(
    picks_df: pd.DataFrame,
    max_loss: int,
    target_ev_pct: int,
    max_item_ev_pct: int,
    alloc_mode: str,
    top1_prob: float,
    manual_budget: int,
):
    """2,257R実測に基づく勝ち筋＆地雷乖離ガード判定（合算35%↑の無条件厚張りを廃止）"""
    valid = picks_df[picks_df["odds"].notna() & (picks_df["odds"] > 0)].copy()
    if len(valid) == 0:
        return None

    all_hp = float(valid["prob_ai"].sum())
    hp_pct = all_hp * 100.0
    max_ev_val = float(valid["ev_ai"].max()) * 100.0
    all_head1 = bool(valid["combo"].str.startswith("1-").all())
    all_top5 = bool((valid["rank"] <= 5).all())
    is_honmei = top1_prob >= 0.16

    is_win_honmei = is_honmei and all_top5 and (all_hp >= 0.10) and (max_ev_val <= 155.01)
    is_win_head1 = all_head1 and (all_hp >= 0.15) and (max_ev_val <= 135.01)

    limit_cap = 155.0 if (is_honmei and all_top5) else float(max_item_ev_pct)
    trap_df = valid[valid["ev_ai"] * 100.0 > limit_cap + 0.01]
    trap_cnt = len(trap_df)

    if is_win_honmei:
        cand_budget = _scale_budget(2000, max_loss)
    elif is_win_head1:
        cand_budget = _scale_budget(1000, max_loss)
    else:
        cand_budget = _scale_budget(1000, max_loss) if all_hp >= 0.15 else 0

    eval_budget = cand_budget if cand_budget > 0 else manual_budget
    sp_eval = calc_portfolio(valid, eval_budget, alloc_mode)
    ev_pct = sp_eval["weighted_ev"] * 100.0

    extra_warns = []
    if top1_prob < 0.05:
        extra_warns.append(
            f"⛔ AI1位が {top1_prob*100:.1f}% の超混戦（3〜15位は実測-3.5pt）です。見送り推奨。"
        )
    if trap_cnt > 0:
        trap_list = ", ".join(
            f"{r['combo']}({int(round(r['ev_ai']*100))}%)" for _, r in trap_df.head(4).iterrows()
        )
        extra_warns.append(
            f"⚠️ 地雷乖離（期待値 {int(limit_cap)}%超え）が {trap_cnt}点 混入しています：{trap_list}。"
            "2,257R検証では135%超えは実測が予測の半分以下（逆選択）になるため、展示気配に確信がなければ外すのが安全です。"
        )

    main_df = valid[valid["ev_ai"] >= 1.0]
    sub_df = valid[valid["ev_ai"] < 1.0]
    if len(sub_df) > 0 and len(main_df) > 0:
        sp_main = calc_portfolio(main_df, eval_budget, "equal")
        if sp_main and sp_eval["exp_profit"] < sp_main["exp_profit"]:
            if alloc_mode == "equal":
                extra_warns.append(
                    f"⚠️ 期待値100%未満の押さえ（{len(sub_df)}点）が均等払戻に混ざり、期待利益が低下しています"
                    f"（本線のみ {sp_main['exp_profit']:+,}円 → 現在 {sp_eval['exp_profit']:+,}円）。"
                    "外すか「本線厚め＋押さえ元返し」への切替がおすすめです。"
                )
            else:
                extra_warns.append(
                    f"🛡️ 元返し配分で押さえロスを抑制中（本線のみ {sp_main['exp_profit']:+,}円 → 現在 {sp_eval['exp_profit']:+,}円）。"
                )

    if all_hp >= 0.35 and not is_win_honmei and not is_win_head1:
        extra_warns.append(
            "ℹ️ 合算AI確率35%超ですが、検証では逆選択が起きやすい帯（回収52.4%）のため自動厚張りは行いません。展示で1号艇等の気配を必ず確認してください。"
        )

    if is_win_honmei and ev_pct >= 100.0:
        return {
            "status": "ok",
            "win_code": "honmei",
            "badge": f"💎 勝ち筋S：本命戦1〜5位（検証128.2%）｜推奨 {cand_budget:,}円",
            "rec_budget": cand_budget,
            "detail": (
                f"AI1位 {top1_prob*100:.1f}% × 1〜5位限定 × 実投資期待値 {ev_pct:.1f}%（合算 {hp_pct:.1f}%）。"
                f"実測DD（2.86万円）に基づく安全予算（防衛ライン {max_loss:,}円 基準）です。"
            ),
            "warns": extra_warns,
        }

    if is_win_head1 and ev_pct >= max(target_ev_pct, 105):
        return {
            "status": "ok",
            "win_code": "head1",
            "badge": f"🏆 勝ち筋A：1号艇頭(100〜135%)（検証111.9%）｜推奨 {cand_budget:,}円",
            "rec_budget": cand_budget,
            "detail": (
                f"1号艇頭限定 × 上限135%以内 × 実投資期待値 {ev_pct:.1f}%（合算 {hp_pct:.1f}%）。"
                f"154R実測DDを考慮し防衛ライン {max_loss:,}円 内に収まる安全予算に調整しています。"
            ),
            "warns": extra_warns,
        }

    if ev_pct < target_ev_pct:
        diff = target_ev_pct - ev_pct
        return {
            "status": "skip",
            "win_code": "none",
            "badge": "⛔ 見送り推奨（実投資期待値不足）",
            "rec_budget": 0,
            "detail": f"実投資期待値 {ev_pct:.1f}%（目標 {target_ev_pct}% に -{diff:.1f}% 不足）。割高な目を外すか見送り推奨です。",
            "warns": extra_warns,
        }

    if all_hp < 0.15 and not (is_honmei and all_top5 and all_hp >= 0.10):
        return {
            "status": "skip",
            "win_code": "none",
            "badge": "⛔ 見送り推奨（合算的中率 15%未満）",
            "rec_budget": 0,
            "detail": f"合算AI確率 {hp_pct:.1f}% は狭すぎてブレが大きいため見送り推奨です。",
            "warns": extra_warns,
        }

    if trap_cnt > 0:
        return {
            "status": "caution",
            "win_code": "trap",
            "badge": f"⚠️ 乖離注意（135%超え混入）｜展示確認必須・少額 {cand_budget:,}円",
            "rec_budget": cand_budget,
            "detail": f"実投資期待値 {ev_pct:.1f}% ですが、地雷乖離（{int(limit_cap)}%超）が含まれます。展示で裏付けが取れない目は外してください。",
            "warns": extra_warns,
        }

    return {
        "status": "caution",
        "win_code": "custom",
        "badge": f"🎯 展示確認つき少額参戦（勝ち筋外）｜目安 {cand_budget:,}円",
        "rec_budget": cand_budget,
        "detail": (
            f"実投資期待値 {ev_pct:.1f}%・合算 {hp_pct:.1f}%・乖離上限内。"
            "2〜6号艇頭を含む構成は市場の展示気配に負けやすいため、展示の納得感があるときだけ参戦してください。"
        ),
        "warns": extra_warns,
    }


def render_plan_banner(plan: dict):
    msg = f"**{plan['badge']}**\n\n{plan['detail']}"
    if plan["status"] == "skip":
        st.error(msg)
    elif plan["status"] == "caution":
        st.warning(msg)
    else:
        st.success(msg)
    for w in plan.get("warns", []):
        st.warning(w)


def build_ranked_table(eng, p120, odds: dict) -> pd.DataFrame:
    rows = []
    for idx, combo in enumerate(eng["combos_120"]):
        od = odds.get(combo, np.nan)
        rows.append({"combo": combo, "prob_ai": float(p120[idx]), "odds": od})
    tbl = pd.DataFrame(rows)
    tbl["ev_ai"] = tbl["prob_ai"] * tbl["odds"]
    tbl = tbl.sort_values("prob_ai", ascending=False).reset_index(drop=True)
    tbl["rank"] = np.arange(1, len(tbl) + 1)
    return tbl


def select_v52_picks_from_top15(top15: pd.DataFrame, info: dict, cfg: dict):
    """Top15テーブルから2,257R検証に基づく買い目を高速選出（通信ゼロ再計算に対応）"""
    valid15 = top15[top15["odds"].notna() & (top15["odds"] > 0)].copy()
    if len(valid15) == 0:
        return None, "none"

    scan_mode = cfg.get("scan_mode", "win_auto")
    max_ev_ratio = cfg["max_item_ev"] / 100.0
    min_ev_ratio = cfg["min_item_ev"] / 100.0
    is_honmei = info["top1_prob"] >= 0.16

    picks_src = pd.DataFrame()
    matched_rule = "none"

    if scan_mode in ("win_auto", "honmei_only") and is_honmei:
        cand_h = valid15[(valid15["rank"] <= 5) & (valid15["ev_ai"] >= 1.00) & (valid15["ev_ai"] <= 1.55)].head(cfg["n_pts"])
        if len(cand_h) > 0 and float(cand_h["prob_ai"].sum()) >= 0.10:
            picks_src = cand_h
            matched_rule = "honmei"

    if len(picks_src) == 0 and scan_mode in ("win_auto", "head1_only"):
        cand_1 = valid15[
            valid15["combo"].str.startswith("1-")
            & (valid15["ev_ai"] >= 1.00)
            & (valid15["ev_ai"] <= max_ev_ratio)
        ].head(cfg["n_pts"])
        if len(cand_1) > 0 and float(cand_1["prob_ai"].sum()) >= 0.15:
            picks_src = cand_1
            matched_rule = "head1"

    if len(picks_src) == 0 and scan_mode == "custom":
        cand_c = valid15[(valid15["ev_ai"] >= min_ev_ratio) & (valid15["ev_ai"] <= max_ev_ratio)].head(cfg["n_pts"])
        if len(cand_c) > 0:
            picks_src = cand_c
            matched_rule = "custom"

    sp = calc_portfolio(picks_src, cfg["manual_budget"], cfg["alloc_mode"]) if len(picks_src) > 0 else None
    return sp, matched_rule


def build_v52_picks(eng, p120, odds: dict, info: dict, cfg: dict):
    tbl = build_ranked_table(eng, p120, odds)
    sp, matched_rule = select_v52_picks_from_top15(tbl.head(15), info, cfg)
    return tbl, sp, matched_rule


def evaluate_recommended_bet(sp_raw, matched_rule: str, info: dict, cfg: dict):
    """直前スキャンと朝イチ答え合わせで完全同一の参戦可否・最終配分を算出"""
    if sp_raw is None:
        return None, None
    if cfg.get("exclude_chaos_scan", True) and info["top1_prob"] < 0.05:
        return None, None

    plan = judge_bet_plan_v52(
        sp_raw["picks"], cfg["max_loss"], cfg["target_ev"], cfg["max_item_ev"],
        cfg["alloc_mode"], info["top1_prob"], cfg["manual_budget"],
    )
    if not plan or plan["status"] == "skip":
        return None, plan

    eff_budget = (
        plan["rec_budget"]
        if (cfg["use_auto_budget"] and plan["rec_budget"] > 0)
        else cfg["manual_budget"]
    )
    sp_fin = calc_portfolio(sp_raw["picks"], eff_budget, cfg["alloc_mode"]) or sp_raw
    min_ev_need = 100.0 if matched_rule == "honmei" else float(cfg["target_ev"])
    if sp_fin["weighted_ev"] * 100.0 < min_ev_need:
        return None, plan

    return sp_fin, plan


def analyze_single_race(eng, hd: str, jcd: int, rno: int, cfg: dict, fallback_dl: str = "", fetch_result: bool = False):
    try:
        rl = fetch_racelist(hd, jcd, rno)
        bf = fetch_beforeinfo(hd, jcd, rno)
    except Exception as e:
        return {"error": str(e)}

    if not bf["bf_ok"]:
        return {"error": "展示情報がまだ公開されていません"}

    result = fetch_raceresult(hd, jcd, rno) if fetch_result else None

    try:
        odds = fetch_odds3t(hd, jcd, rno)
    except Exception as e:
        odds = {}
        if result is None:
            return {"error": f"オッズ取得エラー: {e}"}

    if len(odds) < 100:
        if result is None:
            return {"error": "3連単オッズを取得できませんでした"}
        odds = {}

    p1, p120, info = predict_v50(eng, jcd, rno, rl, bf)
    tbl, sp, matched_rule = build_v52_picks(eng, p120, odds, info, cfg)

    return {
        "error": None,
        "hd": hd,
        "jcd": jcd,
        "venue": JCD_NAMES.get(jcd, str(jcd)),
        "rno": rno,
        "deadline": rl["deadline"] or fallback_dl,
        "race_name": rl["race_name"],
        "race_class": rl["race_class"],
        "day_label": rl["day_label"],
        "wind_speed": bf["wind_speed"],
        "wave_height": bf["wave_height"],
        "p1": p1,
        "info": info,
        "rl": rl,
        "bf": bf,
        "tbl": tbl,
        "sp": sp,
        "matched_rule": matched_rule,
        "result": result,
    }


# ==============================================================================
# 朝イチ時刻表（ボタン①：出走表ベースのみ）＆ 差分答え合わせ（ボタン②：終了分のみ）
# ==============================================================================
def fetch_morning_base_one(eng, hd: str, jcd: int, rno: int, dl_str: str):
    """ボタン①用：出走表のみで『直前推奨になりやすいレース（1頭妙味帯・本命戦）』を漏れなく拾い出す"""
    try:
        rl = fetch_racelist(hd, jcd, rno)
    except Exception:
        return None

    bf_neutral = make_neutral_beforeinfo()
    _, p120, info = predict_v50(eng, jcd, rno, rl, bf_neutral)
    vm = get_venue_meta(jcd)

    top1_pct = info["top1_prob"] * 100.0
    b1_pct = info["b1_prob"] * 100.0
    theo1 = 0.75 / max(info["top1_prob"], 1e-4)
    theo5 = 0.75 / max(info["top5_prob_5th"], 1e-4)

    # 仮Top15に含まれる1号艇頭(1-*-*)の合算確率（直前の「1頭合算15%↑」達成ポテンシャル）
    order_120 = np.argsort(p120)[::-1]
    head1_top15_prob = float(
        sum(p120[idx] for idx in order_120[:15] if eng["combos_120"][idx].startswith("1-"))
    )
    head1_top15_pct = head1_top15_prob * 100.0

    has_form_gap = len(info["form_gap_boats"]) > 0
    has_shobugake = any(sd["status_str"] in ("勝負駆け", "1着条件") for sd in info["boat_series_disp"])

    is_chaos = top1_pct < 4.5
    is_honmei = top1_pct >= 14.0
    is_head1_value = (38.0 <= b1_pct < 68.0) and (head1_top15_prob >= 0.24) and (not is_chaos)
    is_head1_strong = (b1_pct >= 68.0) and (head1_top15_prob >= 0.45) and (not is_chaos)
    is_b1_under = (30.0 <= b1_pct < 38.0) and (head1_top15_prob >= 0.20) and (vm["tier"] in ("S", "A"))
    is_final_cls = rl["race_class"] >= 3

    tags = []
    if is_chaos:
        tags.append("⛔超混戦")
    elif is_honmei:
        tags.append("💎本命戦候補")

    if is_head1_value:
        tags.append(f"🏆1頭妙味(Top15内{head1_top15_pct:.0f}%)")
    elif is_head1_strong:
        tags.append("🏆1頭強イン(オッズ注意)")
    elif is_b1_under:
        tags.append("⚡1号艇30-38%")

    if is_final_cls:
        tags.append(f"🏅{RACE_CLASS_LABELS[rl['race_class']]}")
    if has_form_gap:
        b_s = ",".join(str(b) for b in info["form_gap_boats"])
        tags.append(f"🔥今節ズレ({b_s}号)")
    if has_shobugake:
        tags.append("💪勝負駆け")

    # タイムスケジュール掲載判定（grade_rank <= 1 がメイン時刻表に掲載）
    if is_chaos or vm["tier"] == "C":
        grade = "× 見送り"
        grade_rank = 3
    elif is_honmei and vm["tier"] in ("S", "A"):
        grade = "★S 最優先"
        grade_rank = 0
    elif is_head1_value and vm["tier"] == "S":
        grade = "★S 最優先"
        grade_rank = 0
    elif is_honmei or is_head1_value:
        # 🟢標準・⚠️様子見場でも本命戦や1頭妙味帯は漏れ防止のため時刻表へ掲載
        grade = "★A 注目"
        grade_rank = 1
    elif is_head1_strong and vm["tier"] in ("S", "A"):
        grade = "★A 注目"
        grade_rank = 1
    elif vm["tier"] in ("S", "A") and (is_b1_under or has_form_gap or is_final_cls):
        grade = "★A 注目"
        grade_rank = 1
    else:
        grade = "・B 通常"
        grade_rank = 2

    dl_use = rl["deadline"] or dl_str or "99:99"
    try:
        hh, mm = map(int, dl_use.split(":"))
        dl_min = hh * 60 + mm
    except Exception:
        dl_min = 9999

    return {
        "key": f"{hd}_{jcd:02d}_{rno:02d}",
        "dl_min": dl_min,
        "grade_rank": grade_rank,
        "jcd": jcd,
        "rno": rno,
        "rl": rl,
        "締切": dl_use,
        "場名": f"{vm['icon']}{JCD_NAMES[jcd]}",
        "R": f"{rno}R",
        "レース": rl["race_name"],
        "狙い度": grade,
        "注目ポイント": " / ".join(tags) if tags else "-",
        "仮AI1位": f"{top1_pct:.1f}%",
        "仮1号艇": f"{b1_pct:.1f}%",
        "仮1頭Top15": f"{head1_top15_pct:.0f}%",
        "理論オッズ目安(1〜5位)": f"{theo1:.1f}〜{theo5:.1f}倍",
    }


def fetch_confirmed_diff_one(eng, hd: str, base_rec: dict):
    """ボタン②用：締切済・未精査レースのみ確定結果→展示→確定オッズを取得し、本番Top15を算出"""
    jcd, rno, rl = base_rec["jcd"], base_rec["rno"], base_rec["rl"]
    key = base_rec["key"]

    res_data = fetch_raceresult(hd, jcd, rno)
    if not res_data or not res_data.get("results_3t"):
        return {
            "key": key,
            "status": "waiting",
            "result_str": "結果待ち",
            "judge_str": "締切済(結果待ち)",
        }

    res_parts = [f"{r['combo']} ({r['payout']:,}円)" for r in res_data["results_3t"]]
    ref_suffix = f" [返還:{','.join(res_data['refund_boats'])}]" if res_data.get("refund_boats") else ""
    result_str = " / ".join(res_parts) + ref_suffix

    try:
        bf_live = fetch_beforeinfo(hd, jcd, rno)
    except Exception:
        bf_live = make_neutral_beforeinfo()

    try:
        odds_live = fetch_odds3t(hd, jcd, rno)
    except Exception:
        odds_live = {}

    if len(odds_live) < 100:
        return {
            "key": key,
            "status": "error",
            "result_str": result_str,
            "judge_str": "⚠️オッズ取得失敗",
        }
    if not bf_live.get("bf_ok"):
        return {
            "key": key,
            "status": "error",
            "result_str": result_str,
            "judge_str": "⚠️展示情報不足",
        }

    _, p120_ev, info_ev = predict_v50(eng, jcd, rno, rl, bf_live)
    top15_ev = build_ranked_table(eng, p120_ev, odds_live).head(15).copy()

    return {
        "key": key,
        "status": "confirmed",
        "result_str": result_str,
        "res_data": res_data,
        "info_ev": info_ev,
        "top15_ev": top15_ev,
    }


def build_morning_dataframe(m_venues: list, hd: str, now_hm: int, morning_cfg: dict, store: dict, temp_status: dict) -> pd.DataFrame:
    """キャッシュ済みベース＋確定データから、現在の設定で通信ゼロ即時集計"""
    rows = []
    for jcd in m_venues:
        for rno in range(1, 13):
            key = f"{hd}_{jcd:02d}_{rno:02d}"
            base = store["base"].get(key)
            if base is None:
                continue

            result_str = "-"
            judge_str = "未確定"
            rec_picks_str = "-"
            is_confirmed = False
            is_bet = False
            is_hit = False
            bet_invest = 0
            bet_pay = 0
            bet_profit = 0
            outcome_cat = "pending"
            is_scheduled = base["grade_rank"] <= 1

            c_rec = store["confirmed"].get(key)
            if c_rec is not None:
                is_confirmed = True
                result_str = c_rec["result_str"]
                sp_raw, matched_rule = select_v52_picks_from_top15(c_rec["top15_ev"], c_rec["info_ev"], morning_cfg)
                sp_fin, _ = evaluate_recommended_bet(sp_raw, matched_rule, c_rec["info_ev"], morning_cfg)

                if sp_fin is not None:
                    is_bet = True
                    ev_out = eval_bet_payout(sp_fin["picks"], c_rec["res_data"])
                    bet_invest = ev_out["invest"]
                    bet_pay = ev_out["total_pay"]
                    bet_profit = ev_out["profit"]
                    is_hit = ev_out["is_hit"]
                    rec_picks_str = ", ".join(
                        f"{r['combo']}({int(r['bet'])}円)" for _, r in sp_fin["picks"].iterrows()
                    )

                    if ev_out["is_full_refund"]:
                        judge_str = "↺ 全返還(±0円)"
                        outcome_cat = "refund"
                    elif is_hit and bet_profit > 0:
                        judge_str = f"◎ 増({bet_profit:+,}円)"
                        outcome_cat = "plus"
                    elif is_hit:
                        judge_str = f"○ 元返/損({bet_profit:+,}円)"
                        outcome_cat = "even_or_loss_hit"
                    elif ev_out["refund_amt"] > 0:
                        judge_str = f"✕ 負({bet_profit:+,}円・一部返還)"
                        outcome_cat = "miss"
                    else:
                        judge_str = f"✕ 負(-{bet_invest:,}円)"
                        outcome_cat = "miss"
                else:
                    judge_str = "− 見送り"
                    outcome_cat = "skip"
            elif base["dl_min"] <= now_hm:
                t_st = temp_status.get(key)
                if t_st:
                    result_str = t_st["result_str"]
                    judge_str = t_st["judge_str"]
                    outcome_cat = t_st["status"]
                    if t_st["status"] == "error":
                        is_confirmed = True
                else:
                    result_str = "未取得"
                    judge_str = "⏳未精査(②で更新)"
                    outcome_cat = "unchecked"

            rows.append({
                "dl_min": base["dl_min"],
                "grade_rank": base["grade_rank"],
                "is_scheduled": is_scheduled,
                "jcd": jcd,
                "rno": rno,
                "is_confirmed": is_confirmed,
                "is_bet": is_bet,
                "is_hit": is_hit,
                "bet_invest": bet_invest,
                "bet_pay": bet_pay,
                "bet_profit": bet_profit,
                "outcome_cat": outcome_cat,
                "締切": base["締切"],
                "場名": base["場名"],
                "R": base["R"],
                "レース": base["レース"],
                "時刻表": "✅掲載" if is_scheduled else "⚠️漏れ",
                "狙い度": base["狙い度"],
                "注目ポイント": base["注目ポイント"],
                "確定結果": result_str,
                "推奨収支判定": judge_str,
                "推奨買い目": rec_picks_str,
                "仮AI1位": base["仮AI1位"],
                "仮1号艇": base["仮1号艇"],
                "仮1頭Top15": base.get("仮1頭Top15", "-"),
                "理論オッズ目安(1〜5位)": base["理論オッズ目安(1〜5位)"],
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["dl_min", "jcd", "rno"]).reset_index(drop=True)


def format_tilt(val: float) -> str:
    if np.isnan(val):
        return "-"
    if val > 0:
        return f"+{val:.1f}"
    return f"{val:.1f}"


def format_ev_label(ev_ratio: float, cap_pct: int = 135) -> str:
    if pd.isna(ev_ratio):
        return "-"
    pct = int(round(ev_ratio * 100.0))
    if pct > cap_pct:
        return f"⚠️乖離 {pct}%"
    if pct >= 100:
        return f"🔥 {pct}%"
    return f"{pct}%"


def format_picks_df(picks: pd.DataFrame, cap_pct: int = 135, show_role: bool = False) -> pd.DataFrame:
    cols = ["rank", "combo", "odds", "prob_ai", "ev_ai", "bet", "exp_return"]
    if show_role and "role" in picks.columns:
        cols = ["rank", "role", "combo", "odds", "prob_ai", "ev_ai", "bet", "exp_return"]
    disp = picks[cols].copy()
    disp["prob_ai"] = (disp["prob_ai"] * 100).round(1).astype(str) + "%"
    disp["ev_ai"] = disp["ev_ai"].apply(lambda x: format_ev_label(x, cap_pct))
    disp["odds"] = disp["odds"].round(1).astype(str) + "倍"
    disp["bet"] = disp["bet"].map(lambda x: f"{x:,}円")
    disp["exp_return"] = disp["exp_return"].map(lambda x: f"{x:,}円")
    if show_role and "role" in picks.columns:
        disp.columns = ["AI順", "区分", "買い目", "実オッズ", "AI確率", "期待値", "賭け金", "的中払戻"]
    else:
        disp.columns = ["AI順", "買い目", "実オッズ", "AI確率", "期待値", "賭け金", "的中払戻"]
    return disp


def render_confirmed_result_box(res: dict):
    result = res.get("result")
    if not result:
        return

    tbl = res["tbl"]
    km_txt = f" ／ 決まり手: **{result['kimarite']}**" if result.get("kimarite") else ""
    ref_txt = (
        f" ／ ⚠️ 返還艇: **{','.join(result['refund_boats'])}号艇**"
        if result.get("refund_boats") else ""
    )

    with st.container(border=True):
        st.markdown(f"#### 🏁 確定レース結果（答え合わせ）{km_txt}{ref_txt}")
        for r_item in result["results_3t"]:
            combo = r_item["combo"]
            payout = r_item["payout"]
            pop = r_item.get("popularity")
            pop_txt = f"{pop}番人気" if pop else ""
            final_odds = payout / 100.0

            row_m = tbl[tbl["combo"] == combo]
            if len(row_m) > 0:
                ai_rank = int(row_m.iloc[0]["rank"])
                ai_prob = float(row_m.iloc[0]["prob_ai"])
                ev_confirmed = ai_prob * final_odds * 100.0
                rank_str = f"{ai_rank}位 / 120"
                prob_str = f"{ai_prob*100:.1f}%"
                ev_str = f"{ev_confirmed:.0f}%"
                if ev_confirmed > 135:
                    ev_delta = "⚠️乖離帯(135%↑)"
                elif ev_confirmed >= 100:
                    ev_delta = "🔥適正プラス帯"
                else:
                    ev_delta = "100%未満"
            else:
                rank_str, prob_str, ev_str, ev_delta = "-", "-", "-", ""

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("確定出目", combo, pop_txt or "確定", delta_color="off")
            c2.metric("3連単払戻", f"{payout:,}円", f"{final_odds:.1f}倍", delta_color="off")
            c3.metric("v5.0 AI順位 / 確率", rank_str, f"AI確率 {prob_str}", delta_color="off")
            c4.metric("確定期待値", ev_str, ev_delta, delta_color="off")


def render_race_card(res: dict, cfg: dict):
    sp_base = res["sp"]
    inf = res["info"]
    sig = get_race_signals(res["jcd"], inf)
    plan = judge_bet_plan_v52(
        sp_base["picks"], cfg["max_loss"], cfg["target_ev"], cfg["max_item_ev"],
        cfg["alloc_mode"], inf["top1_prob"], cfg["manual_budget"],
    )
    eff_budget = plan["rec_budget"] if (cfg["use_auto_budget"] and plan["rec_budget"] > 0) else cfg["manual_budget"]
    sp = calc_portfolio(sp_base["picks"], eff_budget, cfg["alloc_mode"]) or sp_base

    cls_tag = RACE_CLASS_LABELS.get(res["race_class"], "一般")
    wind_tag = f"{inf['wind_dir_label']} {res['wind_speed']:.0f}m"
    move_tag = f" 🔥枠崩れ({inf['order_str']})" if inf["has_move"] else ""
    tilt_tag = f" ⚠️チルト{inf['max_tilt']:+.1f}" if inf["max_tilt"] >= 0.5 else ""
    if plan["win_code"] == "honmei":
        head_icon = "💎"
    elif plan["win_code"] == "head1":
        head_icon = "🏆"
    elif plan["status"] == "skip":
        head_icon = "⛔"
    else:
        head_icon = "🎯"
    tags_str = " ｜ ".join(sig["tags"])
    cap_disp = 155 if plan["win_code"] == "honmei" else cfg["max_item_ev"]

    with st.container(border=True):
        st.markdown(
            f"### {head_icon} **{res['venue']} {res['rno']}R**（{res['race_name']}・{res['day_label']} / 締切 {res['deadline']}）{move_tag}{tilt_tag}"
        )
        st.caption(f"🏷️ {tags_str}")
        render_plan_banner(plan)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("合算AI的中率", f"{sp['hit_prob']*100:.1f}%")
        c2.metric("実投資期待値", f"{sp['weighted_ev']*100:.1f}%", f"期待利益 {sp['exp_profit']:+,}円", delta_color="off")
        c3.metric("合成オッズ", f"{sp['synth_odds']:.2f}倍", f"{sp['n_pts']}点買い", delta_color="off")
        ret_label = f"本線最低 {sp['main_min_return']:,}円" if sp["actual_mode"] == "honsen_gaeshi" else f"最低 {sp['min_return']:,}円"
        c4.metric("投資 / 払戻目安", f"{sp['invest']:,}円", ret_label)

        dash_txt = "ダッシュST速め" if inf["dash_st"] > 0.01 else "スローST優位"
        tilts_summary = "/".join(format_tilt(res["bf"]["boats"][b]["tilt"]) for b in range(1, 7))
        st.caption(
            f"🌬️ {wind_tag}（波 {res['wave_height']:.0f}cm） ｜ 格: {cls_tag} ｜ 展示並び: {inf['order_str']} ｜ チルト: {tilts_summary} ｜ {dash_txt} ｜ "
            f"1号艇AI勝率 **{res['p1'][0]*100:.1f}%**"
        )
        st.dataframe(
            format_picks_df(sp["picks"], cap_pct=cap_disp, show_role=(sp["actual_mode"] == "honsen_gaeshi")),
            hide_index=True,
            use_container_width=True,
        )


# ==============================================================================
# メイン画面
# ==============================================================================
eng = load_v50_bundle()
if eng is None:
    st.error(
        f"モデルファイル `{BUNDLE_PATH}` が見つかりません。"
        "GitHubに `kyotei_v50_bundle.json.gz` をアップロードしてから再読み込みしてください。"
    )
    st.stop()

now_jst = datetime.now(JST)
hd_today = now_jst.strftime("%Y%m%d")
now_hm_now = now_jst.hour * 60 + now_jst.minute
store = ensure_store_today(hd_today)

try:
    today_venues = fetch_today_venues(hd_today)
except Exception:
    today_venues = []

st.title("🚤 競艇AI v5.2 3連単スナイパー")
st.caption(
    f"頭脳: {eng['version']}（2,257R実測反映：地雷135%カット・1号艇頭/本命1〜5位の勝ち筋判定・差分答え合わせ）"
    f" ｜ {now_jst.strftime('%Y-%m-%d %H:%M JST')}"
)

with st.sidebar:
    st.header("⚙️ 資金管理・配分設定")
    max_loss = st.slider("防衛ライン（許容負け上限・円）", min_value=10000, max_value=100000, value=30000, step=5000)
    target_ev = st.slider("目標 期待値（%・未満は見送り）", min_value=100, max_value=125, value=105, step=5)
    alloc_label = touch_single_select(
        "資金配分モード",
        ["均等払戻", "本線厚め＋押さえ元返し"],
        "均等払戻",
        key="alloc_mode_pick",
    )
    alloc_mode = "honsen_gaeshi" if alloc_label == "本線厚め＋押さえ元返し" else "equal"
    use_auto_budget = st.toggle("実測DD基準の推奨予算を自動適用", value=True)
    manual_budget = st.slider("手動予算（自動OFF時・参考用）", min_value=500, max_value=20000, value=1000, step=500)

    st.divider()
    st.header("🎯 買い目・地雷乖離ガード")
    max_item_ev = st.slider(
        "地雷乖離カット上限（単体期待値 % 超を警告/除外）",
        min_value=120, max_value=300, value=135, step=5,
        help="2,257R検証で135%超えは逆選択（実測が予測の半分以下）と判明したため135%推奨",
    )
    min_item_ev = st.slider("下限カット（カスタム時・単体期待値 % 未満）", 0, 115, 100, step=5)
    n_pts = st.slider("最大点数", 3, 12, 8)
    exclude_chaos_scan = st.toggle("超混戦（AI1位 5%未満）をスキャン除外", value=True)

    venue_labels_today = [f"{j:02d}:{JCD_NAMES[j]}{get_venue_meta(j)['icon']}" for j in today_venues]
    sel_scan_venues = touch_multi_select(
        "スキャン対象場を手動固定（空欄ならタブ内フィルタ使用）",
        venue_labels_today,
        key="scan_venues_pills",
    )
    scan_max_min = st.slider("直前スキャン範囲（締切○分前まで）", 10, 45, 30, step=5)

cfg_base = {
    "max_loss": max_loss,
    "target_ev": target_ev,
    "alloc_mode": alloc_mode,
    "use_auto_budget": use_auto_budget,
    "manual_budget": manual_budget,
    "n_pts": n_pts,
    "min_item_ev": min_item_ev,
    "max_item_ev": max_item_ev,
    "exclude_chaos_scan": exclude_chaos_scan,
    "scan_mode": "win_auto",
}

tab_morning, tab_scan, tab_single = st.tabs([
    "☀️ 朝イチ時刻表",
    "🚀 直前スキャン",
    "🔍 個別分析＆カスタム",
])

# ==============================================================================
# タブ1：☀️ 朝イチ時刻表（①当日1回の出走表作成 ＋ ②終了レースの差分答え合わせ）
# ==============================================================================
with tab_morning:
    st.write(
        "①で当日分のタイムスケジュールを1回だけ作成し（1頭妙味帯 38〜68%・本命戦候補を漏れなく拾い出し）、"
        "②で**締切を過ぎた未精査レースだけ**を差分取得して推奨収支と時刻表カバー率を検証します。"
    )

    m_scope = touch_single_select(
        "調査する開催場ランク",
        ["🏆主戦場のみ", "🏆主戦場＋🟢標準", "本日全場(⛔除く)", "本日全場"],
        "🏆主戦場＋🟢標準",
        key="morning_scope_pick",
    )
    m_rule_label = touch_single_select(
        "答え合わせに使う推奨ルール（切替時は通信ゼロで即時再集計）",
        [
            "🏆勝ち筋自動(本命1-5位 / 1頭135%)",
            "🏆1号艇頭(100〜135%)のみ",
            "💎本命戦(16%↑・1〜5位)のみ",
            "⚙️カスタム(下限〜上限)",
        ],
        "🏆勝ち筋自動(本命1-5位 / 1頭135%)",
        key="morning_rule_pick",
    )
    m_rule_map = {
        "🏆勝ち筋自動(本命1-5位 / 1頭135%)": "win_auto",
        "🏆1号艇頭(100〜135%)のみ": "head1_only",
        "💎本命戦(16%↑・1〜5位)のみ": "honmei_only",
        "⚙️カスタム(下限〜上限)": "custom",
    }
    m_hide_finished = st.checkbox(
        "時刻表から締切済みのレースを隠す（OFFのままなら締切後も残して答え合わせを表示）",
        value=False,
        key="morning_hide_finished",
    )

    m_venues = filter_venues_by_scope(today_venues, m_scope)
    if "v52_temp_status" not in st.session_state or st.session_state.get("v52_temp_hd") != hd_today:
        st.session_state["v52_temp_status"] = {}
        st.session_state["v52_temp_hd"] = hd_today
    temp_status = st.session_state["v52_temp_status"]

    cached_base_keys = [
        f"{hd_today}_{j:02d}_{r:02d}"
        for j in m_venues for r in range(1, 13)
        if f"{hd_today}_{j:02d}_{r:02d}" in store["base"]
    ]
    missing_venues_for_base = [
        j for j in m_venues
        if not any(f"{hd_today}_{j:02d}_{r:02d}" in store["base"] for r in range(1, 13))
    ]
    pending_diff_keys = [
        k for k in cached_base_keys
        if store["base"][k]["dl_min"] <= now_hm_now and k not in store["confirmed"]
    ]
    confirmed_cnt = sum(1 for k in cached_base_keys if k in store["confirmed"])

    if m_venues:
        v_txt = "・".join(f"{get_venue_meta(j)['icon']}{JCD_NAMES[j]}" for j in m_venues)
        st.caption(
            f"対象（{len(m_venues)}場）：{v_txt} ｜ "
            f"時刻表キャッシュ: **{len(cached_base_keys)}R**（未取得場: {len(missing_venues_for_base)}場） ／ "
            f"答え合わせ精査済: **{confirmed_cnt}R** ／ 終了済・未精査: **{len(pending_diff_keys)}R**"
        )
    else:
        st.info(f"本日の開催場に「{m_scope}」に該当する場がありません。上のランクを広げてみてください。")

    col_b1, col_b2 = st.columns(2)
    btn1_label = (
        f"☀️ ① 朝イチ時刻表を作成（未取得 {len(missing_venues_for_base)}場）"
        if missing_venues_for_base else "☀️ ① 朝イチ時刻表（全対象場 作成済）"
    )
    btn2_label = f"🏁 ② 終了レースの答え合わせを更新（差分 {len(pending_diff_keys)}R）"

    click_base = col_b1.button(
        btn1_label,
        type="primary",
        use_container_width=True,
        disabled=(len(m_venues) == 0),
    )
    click_diff = col_b2.button(
        btn2_label,
        type="primary" if (len(cached_base_keys) > 0 and len(pending_diff_keys) > 0) else "secondary",
        use_container_width=True,
        disabled=(len(cached_base_keys) == 0),
    )

    # ボタン①：未取得の場・レースのみ出走表を取得してキャッシュ保存
    if click_base:
        now_jst = datetime.now(JST)
        hd = now_jst.strftime("%Y%m%d")
        jobs = []
        target_v_fetch = [
            j for j in m_venues
            if any(f"{hd}_{j:02d}_{r:02d}" not in store["base"] for r in range(1, 13))
        ]
        if not target_v_fetch:
            st.info("✅ 選択中の開催場はすべて朝イチ時刻表を作成済みです（キャッシュから表示中）。")
        else:
            with st.spinner(f"未取得 {len(target_v_fetch)}場 の締切時刻を取得中..."):
                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = {ex.submit(fetch_venue_deadlines, hd, jcd): jcd for jcd in target_v_fetch}
                    for fut in as_completed(futs):
                        jcd = futs[fut]
                        try:
                            dls = fut.result()
                            for rno in range(1, 13):
                                key = f"{hd}_{jcd:02d}_{rno:02d}"
                                if key not in store["base"]:
                                    jobs.append((jcd, rno, dls.get(rno, "")))
                        except Exception:
                            continue

            if not jobs:
                st.warning("新規に取得するレースが見つかりませんでした。")
            else:
                new_recs = []
                prog = st.progress(0.0, text=f"出走表のみ高速取得中... (0/{len(jobs)}R)")
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {
                        ex.submit(fetch_morning_base_one, eng, hd, jcd, rno, hm): (jcd, rno)
                        for jcd, rno, hm in jobs
                    }
                    done = 0
                    for fut in as_completed(futs):
                        done += 1
                        prog.progress(done / len(jobs), text=f"出走表のみ高速取得中... ({done}/{len(jobs)}R)")
                        try:
                            r_out = fut.result()
                            if r_out is not None:
                                new_recs.append(r_out)
                        except Exception:
                            continue
                prog.empty()

                for rec in new_recs:
                    store["base"][rec["key"]] = rec
                store["base_ts"] = datetime.now(JST).strftime("%H:%M")
                st.rerun()

    # ボタン②：締切済み＆未精査のレースだけ差分取得してキャッシュ保存
    if click_diff:
        now_jst = datetime.now(JST)
        hd = now_jst.strftime("%Y%m%d")
        now_hm = now_jst.hour * 60 + now_jst.minute

        diff_targets = [
            store["base"][k]
            for k in cached_base_keys
            if store["base"][k]["dl_min"] <= now_hm and k not in store["confirmed"]
        ]

        if not diff_targets:
            st.info(f"✅ 新しく終了した未精査レースはありません（精査済キャッシュ: {confirmed_cnt}R）。")
        else:
            diff_results = []
            prog = st.progress(0.0, text=f"終了済み差分 {len(diff_targets)}R の結果・確定オッズを精査中... (0/{len(diff_targets)}R)")
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(fetch_confirmed_diff_one, eng, hd, rec): rec["key"] for rec in diff_targets}
                done = 0
                for fut in as_completed(futs):
                    done += 1
                    prog.progress(
                        done / len(diff_targets),
                        text=f"終了済み差分 {len(diff_targets)}R の結果・確定オッズを精査中... ({done}/{len(diff_targets)}R)",
                    )
                    try:
                        out = fut.result()
                        if out is not None:
                            diff_results.append(out)
                    except Exception:
                        continue
            prog.empty()

            newly_ok = 0
            for out in diff_results:
                k = out["key"]
                if out["status"] == "confirmed":
                    store["confirmed"][k] = out
                    temp_status.pop(k, None)
                    newly_ok += 1
                else:
                    temp_status[k] = out

            store["conf_ts"] = datetime.now(JST).strftime("%H:%M")
            st.session_state["v52_diff_notice"] = (
                f"差分更新完了：新規確定 **{newly_ok}R** ／ 結果待ち・未取得 **{len(diff_results) - newly_ok}R**"
            )
            st.rerun()

    diff_notice = st.session_state.pop("v52_diff_notice", None)
    if diff_notice:
        st.toast(diff_notice)

    # キャッシュから即時レンダリング（サイドバー・ルール切替時は通信ゼロ）
    morning_cfg = dict(cfg_base)
    morning_cfg["scan_mode"] = m_rule_map[m_rule_label]
    mdf = build_morning_dataframe(m_venues, hd_today, now_hm_now, morning_cfg, store, temp_status)

    if len(mdf) > 0:
        disp_cols = [
            "締切", "場名", "R", "レース", "狙い度", "注目ポイント",
            "確定結果", "推奨収支判定", "推奨買い目", "仮AI1位", "仮1号艇",
        ]

        # 確定済みレースで「推奨買い目を買っていた場合」の収支サマリー＆時刻表カバー率
        conf_all = mdf[mdf["is_confirmed"]]
        bet_all = conf_all[conf_all["is_bet"]]
        err_cnt = int((conf_all["outcome_cat"] == "error").sum()) if len(conf_all) > 0 else 0

        if len(conf_all) > 0:
            conf_ts_txt = f" ／ 最終精査 {store['conf_ts']}" if store["conf_ts"] else ""
            if len(bet_all) > 0:
                n_b = len(bet_all)
                n_plus = int((bet_all["outcome_cat"] == "plus").sum())
                n_even = int((bet_all["outcome_cat"] == "even_or_loss_hit").sum())
                n_ref = int((bet_all["outcome_cat"] == "refund").sum())
                n_miss = int((bet_all["outcome_cat"] == "miss").sum())
                tot_inv = int(bet_all["bet_invest"].sum())
                tot_pay = int(bet_all["bet_pay"].sum())
                tot_prof = tot_pay - tot_inv
                roi_pct = (tot_pay / tot_inv * 100.0) if tot_inv > 0 else 0.0
                ref_part = f" ・ ↺全返還 {n_ref}R" if n_ref > 0 else ""
                err_part = f"（※取得失敗 {err_cnt}R除く）" if err_cnt > 0 else ""

                # 時刻表掲載分のカバー率と掲載分のみの収支
                cov_df = bet_all[bet_all["is_scheduled"]]
                leak_df = bet_all[~bet_all["is_scheduled"]]
                cov_rate = (len(cov_df) / n_b) * 100.0
                cov_inv = int(cov_df["bet_invest"].sum()) if len(cov_df) > 0 else 0
                cov_pay = int(cov_df["bet_pay"].sum()) if len(cov_df) > 0 else 0
                cov_prof = cov_pay - cov_inv
                cov_roi = (cov_pay / cov_inv * 100.0) if cov_inv > 0 else 0.0

                summary_msg = (
                    f"💰 **確定済み答え合わせ（推奨買い目を買っていた場合 / 全{len(conf_all)}R中{err_part}{conf_ts_txt}）**："
                    f"推奨参戦 **{n_b}R**（◎増 **{n_plus}R** ・ ○元返/損 {n_even}R{ref_part} ・ ✕負 {n_miss}R）｜ "
                    f"総投資 {tot_inv:,}円 → 総払戻 {tot_pay:,}円（収支 **{tot_prof:+,}円** / 回収率 **{roi_pct:.1f}%**）\n\n"
                    f"📌 **朝イチ時刻表カバー率**：**{len(cov_df)}/{n_b}R（{cov_rate:.0f}%）**"
                    f"（掲載分のみの収支 **{cov_prof:+,}円** / 回収率 **{cov_roi:.1f}%** ｜ 時刻表外からの漏れ: **{len(leak_df)}R**）"
                )
                if tot_prof >= 0:
                    st.success(summary_msg)
                else:
                    st.warning(summary_msg)

                st.markdown(f"#### 🎯 本日の推奨参戦レース一覧（答え合わせ：{n_b}レース）")
                bet_cols = [
                    "締切", "場名", "R", "レース", "時刻表", "狙い度",
                    "仮AI1位", "仮1号艇", "確定結果", "推奨収支判定", "推奨買い目",
                ]
                st.dataframe(bet_all[bet_cols], hide_index=True, use_container_width=True)
            else:
                st.info(
                    f"💰 確定済み {len(conf_all)}R{conf_ts_txt} のうち、現在のルールで推奨（参戦対象）となったレースは 0R（すべて見送り）でした。"
                )

        view_df = mdf[mdf["dl_min"] > now_hm_now - 2].copy() if m_hide_finished else mdf
        hot_df = view_df[view_df["grade_rank"] <= 1].copy()
        base_ts_txt = f"時刻表作成 {store['base_ts']}" if store["base_ts"] else ""
        st.markdown(f"#### ⏰ 本日の狙い目タイムスケジュール（★S・★A：{len(hot_df)}レース ／ {base_ts_txt}）")
        if len(hot_df) == 0:
            st.info("該当する★S・★Aレースはありませんでした。下の全レース一覧から確認できます。")
        else:
            st.dataframe(hot_df[disp_cols], hide_index=True, use_container_width=True)

        with st.expander(f"📋 調査した全レース一覧（計 {len(view_df)}レース）"):
            st.dataframe(view_df[disp_cols], hide_index=True, use_container_width=True)

# ==============================================================================
# タブ2：🚀 直前スキャン（2,257R勝ち筋モード搭載）
# ==============================================================================
with tab_scan:
    st.write(
        f"防衛ライン **{max_loss:,}円**・地雷乖離カット上限 **{max_item_ev}%** で締切直前のレースを抽出します"
        "（※3:3以外の変則進入はAI前提外のため見送り推奨）。"
    )
    scan_mode_label = touch_single_select(
        "スキャン抽出ルール",
        [
            "🏆勝ち筋自動(本命1-5位 / 1頭135%)",
            "🏆1号艇頭(100〜135%)のみ",
            "💎本命戦(16%↑・1〜5位)のみ",
            "⚙️カスタム(下限〜上限)",
        ],
        "🏆勝ち筋自動(本命1-5位 / 1頭135%)",
        key="live_scan_mode_pick",
    )
    scan_mode_map = {
        "🏆勝ち筋自動(本命1-5位 / 1頭135%)": "win_auto",
        "🏆1号艇頭(100〜135%)のみ": "head1_only",
        "💎本命戦(16%↑・1〜5位)のみ": "honmei_only",
        "⚙️カスタム(下限〜上限)": "custom",
    }
    scan_scope = touch_single_select(
        "直前スキャン対象ランク（サイドバー手動選択時はそちらを優先）",
        ["🏆主戦場のみ", "🏆主戦場＋🟢標準", "本日全場(⛔除く)", "本日全場"],
        "本日全場(⛔除く)",
        key="live_scan_scope_pick",
    )

    if st.button("🚀 締切が近いレースをスキャン", type="primary", use_container_width=True):
        now_jst = datetime.now(JST)
        hd = now_jst.strftime("%Y%m%d")
        now_hm = now_jst.hour * 60 + now_jst.minute

        scan_cfg = dict(cfg_base)
        scan_cfg["scan_mode"] = scan_mode_map[scan_mode_label]

        if sel_scan_venues:
            venues = [int(v.split(":")[0]) for v in sel_scan_venues]
        else:
            venues = filter_venues_by_scope(today_venues, scan_scope)

        if not venues:
            st.warning("該当する開催中のレース場が見つかりませんでした。")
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
            st.info(f"対象開催場 {len(venues)}場 ／ 締切{scan_max_min}分以内のレース: {len(targets)}件")

            if targets:
                found, skipped_cnt, filtered_cnt, chaos_cnt = [], 0, 0, 0
                prog = st.progress(0.0, text="v5.0で各レースを解析中...")
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = {
                        ex.submit(analyze_single_race, eng, hd, jcd, rno, scan_cfg, hm, False): (jcd, rno)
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
                                continue
                            if exclude_chaos_scan and r["info"]["top1_prob"] < 0.05:
                                chaos_cnt += 1
                                continue
                            sp_fin, _ = evaluate_recommended_bet(r["sp"], r["matched_rule"], r["info"], scan_cfg)
                            if sp_fin is not None:
                                r["sp"] = sp_fin
                                found.append(r)
                            else:
                                filtered_cnt += 1
                        except Exception:
                            skipped_cnt += 1
                prog.empty()

                if not found:
                    st.warning(
                        f"対象{len(targets)}レースを解析しましたが、条件を満たすレースはありませんでした"
                        f"（条件外: {filtered_cnt}件 / 超混戦除外: {chaos_cnt}件 / 展示未公開等: {skipped_cnt}件）。"
                    )
                else:
                    rule_pri = {"honmei": 0, "head1": 1, "custom": 2, "none": 3}
                    found.sort(key=lambda x: (rule_pri.get(x["matched_rule"], 3), -x["sp"]["weighted_ev"]))
                    st.success(
                        f"抽出完了：{len(found)}レース（条件外 {filtered_cnt}件・超混戦 {chaos_cnt}件を除外）"
                    )
                    for res in found:
                        render_race_card(res, scan_cfg)

# ==============================================================================
# タブ3：🔍 個別分析＆買い目カスタム（勝ち筋プリセット・乖離警告・結果答え合わせ）
# ==============================================================================
with tab_single:
    if today_venues:
        tier_ord = {"S": 0, "A": 1, "B": 2, "C": 3}
        sorted_today = sorted(today_venues, key=lambda j: (tier_ord[get_venue_meta(j)["tier"]], j))
        single_venue_opts = [f"{j:02d}:{JCD_NAMES[j]}{get_venue_meta(j)['icon']}" for j in sorted_today]
    else:
        single_venue_opts = [f"{k:02d}:{v}{get_venue_meta(k)['icon']}" for k, v in JCD_NAMES.items()]

    sel_v = touch_single_select("競艇場（本日開催・相性順）", single_venue_opts, single_venue_opts[0], key="single_venue_pick")
    rno_opts = [f"{i}R" for i in range(1, 13)]
    sel_r_label = touch_single_select("レース番号", rno_opts, "1R", key="single_rno_pick")

    sel_jcd = int(sel_v.split(":")[0])
    sel_rno = int(sel_r_label.replace("R", ""))

    if st.button("🔍 このレースをv5.0で分析（確定済みなら結果も表示）", type="primary", use_container_width=True):
        with st.spinner("出走表・今節成績・展示・風向き・オッズ・結果を取得してv5.0で解析中..."):
            st.session_state["v50_single_res"] = analyze_single_race(
                eng, hd_today, sel_jcd, sel_rno, cfg_base, fetch_result=True
            )

    res = st.session_state.get("v50_single_res")
    if res:
        if res.get("error"):
            st.warning(res["error"])
        else:
            inf = res["info"]
            sig = get_race_signals(res["jcd"], inf)
            wind_tag = f"{inf['wind_dir_label']} {res['wind_speed']:.0f}m（波 {res['wave_height']:.0f}cm）"
            st.subheader(
                f"🚤 {res['venue']} {res['rno']}R ｜ {res['race_name']}（{res['day_label']} / 締切 {res['deadline']}）"
            )
            st.caption(
                f"🏷️ {' ｜ '.join(sig['tags'])} ｜ 🌬️ {wind_tag} ｜ 展示並び: **{inf['order_str']}** ｜ "
                f"1号艇逃げ率 {inf['c1_nige']}% / 2コース壁 {inf['c2_nigashi']}% "
                f"{'｜ 🔥枠崩れあり' if inf['has_move'] else ''}"
            )

            render_confirmed_result_box(res)

            for n_txt in sig["notes"]:
                if n_txt.startswith("⛔") or n_txt.startswith("⚠️"):
                    st.warning(n_txt)
                elif n_txt.startswith("💎") or n_txt.startswith("🏆"):
                    st.info(n_txt)

            if inf["has_move"] or inf["max_tilt"] >= 0.5:
                st.warning(
                    f"進入変化（{inf['order_str']}）またはチルト跳ね（最大 {inf['max_tilt']:+.1f}）あり。"
                    "展示で3:3以外（3カド・5カド・単騎ガマシ等）になっている場合は見送り推奨です。"
                )

            b_rows = []
            for bi, b in enumerate(res["rl"]["boats"]):
                sd = inf["boat_series_disp"][bi]
                b_bf = res["bf"]["boats"][b["boat_no"]]
                b_rows.append({
                    "艇番": f"{b['boat_no']}号艇",
                    "選手名 (級)": f"{b['name']} ({b['grade_str']})",
                    "進入": int(round(b_bf["ex_course"])),
                    "チルト": format_tilt(b_bf["tilt"]),
                    "展示": f"{b_bf['exhibit']:.2f}" if not np.isnan(b_bf["exhibit"]) else "-",
                    "部品": b_bf.get("parts_str", "-"),
                    "今節着順": sd["rank_str"],
                    "今節得点率": sd["rate_str"],
                    "勝負駆け": sd["status_str"],
                    "1着AI勝率": f"{res['p1'][bi]*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(b_rows), hide_index=True, use_container_width=True)

            st.markdown("#### ✂️ 買い目カスタム（タップでON/OFF・135%超えは⚠️乖離警告表示）")
            top15 = res["tbl"].head(15).copy().reset_index(drop=True)
            default_sel = set(res["sp"]["picks"]["combo"].tolist()) if res["sp"] else set()
            win_combos = (
                {r["combo"] for r in res["result"]["results_3t"]}
                if res.get("result") else set()
            )
            race_uid = f"{res['hd']}_{res['jcd']}_{res['rno']}_{n_pts}_{max_item_ev}"

            init_flag = f"init_{race_uid}"
            if not st.session_state.get(init_flag, False):
                for _, row in top15.iterrows():
                    st.session_state[f"cb_{race_uid}_{row['combo']}"] = (row["combo"] in default_sel)
                st.session_state[init_flag] = True

            def _apply_preset(mode: str):
                for _, r_row in top15.iterrows():
                    k = f"cb_{race_uid}_{r_row['combo']}"
                    ev_v = r_row["ev_ai"]
                    ok_ev = pd.notna(ev_v)
                    if mode == "head1":
                        st.session_state[k] = (
                            r_row["combo"].startswith("1-")
                            and ok_ev and (1.00 <= ev_v <= max_item_ev / 100.0)
                        )
                    elif mode == "honmei5":
                        st.session_state[k] = (
                            int(r_row["rank"]) <= 5
                            and ok_ev and (1.00 <= ev_v <= 1.55)
                        )
                    elif mode == "safe_ev":
                        st.session_state[k] = (
                            ok_ev and (1.00 <= ev_v <= max_item_ev / 100.0)
                        )
                    elif mode == "clear":
                        st.session_state[k] = False

            b1, b2, b3, b4 = st.columns(4)
            b1.button("🏆 1頭(100-135%)", key=f"btn_h1_{race_uid}", on_click=_apply_preset, args=("head1",), use_container_width=True)
            b2.button("💎 本命1〜5位", key=f"btn_hm_{race_uid}", on_click=_apply_preset, args=("honmei5",), use_container_width=True)
            b3.button(f"🔥 100-{max_item_ev}%", key=f"btn_ev_{race_uid}", on_click=_apply_preset, args=("safe_ev",), use_container_width=True)
            b4.button("🧹 全解除", key=f"btn_clr_{race_uid}", on_click=_apply_preset, args=("clear",), use_container_width=True)

            chosen_combos = []
            for _, row in top15.iterrows():
                combo = row["combo"]
                od_txt = f"{row['odds']:.1f}倍" if pd.notna(row["odds"]) else "売切"
                pr_txt = f"{row['prob_ai']*100:.1f}%"
                ev_txt = format_ev_label(row["ev_ai"], cap_pct=max_item_ev)
                hit_mark = " 🏁【確定的中】" if combo in win_combos else ""
                cb_label = f"{int(row['rank']):2d}位  **{combo}** ｜ {od_txt} ｜ AI {pr_txt} ｜ 期待値 {ev_txt}{hit_mark}"
                if st.checkbox(cb_label, key=f"cb_{race_uid}_{combo}"):
                    chosen_combos.append(combo)

            st.divider()
            st.markdown(
                f"#### 📍 最終買い目： **{res['venue']} {res['rno']}R**（{res['race_name']} / 締切 {res['deadline']}）"
            )

            if not chosen_combos:
                st.info("買いたい目にチェックを入れるか、上のワンタップボタン（🏆 1頭 / 💎 本命1〜5位）を押してください。")
            else:
                chosen_src = top15[top15["combo"].isin(chosen_combos)].copy()
                plan = judge_bet_plan_v52(
                    chosen_src, max_loss, target_ev, max_item_ev, alloc_mode, inf["top1_prob"], manual_budget
                )
                if plan:
                    render_plan_banner(plan)

                    if use_auto_budget and plan["rec_budget"] > 0:
                        eff_budget = plan["rec_budget"]
                        budget_note = f"推奨予算（{eff_budget:,}円）× {alloc_label} を自動適用中"
                    elif plan["status"] == "skip":
                        eff_budget = manual_budget
                        budget_note = f"見送り推奨のため、下表は手動予算（{manual_budget:,}円）× {alloc_label} の参考配分です"
                    else:
                        eff_budget = manual_budget
                        budget_note = f"手動予算（{manual_budget:,}円）× {alloc_label} を適用中（推奨額：{plan['rec_budget']:,}円）"

                    custom_sp = calc_portfolio(chosen_src, eff_budget, alloc_mode)
                    if custom_sp:
                        st.caption(f"💰 {budget_note}")
                        if custom_sp.get("gaeshi_note"):
                            st.caption(f"ℹ️ {custom_sp['gaeshi_note']}")

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("合算AI的中率", f"{custom_sp['hit_prob']*100:.1f}%")
                        c2.metric(
                            "実投資期待値",
                            f"{custom_sp['weighted_ev']*100:.1f}%",
                            f"期待利益 {custom_sp['exp_profit']:+,}円",
                            delta_color="off",
                        )
                        c3.metric("合成オッズ", f"{custom_sp['synth_odds']:.2f}倍", f"{custom_sp['n_pts']}点買い", delta_color="off")
                        ret_txt = (
                            f"本線最低 {custom_sp['main_min_return']:,}円"
                            if custom_sp["actual_mode"] == "honsen_gaeshi"
                            else f"最低 {custom_sp['min_return']:,}円"
                        )
                        c4.metric("投資 / 払戻目安", f"{custom_sp['invest']:,}円", ret_txt)

                        if res.get("result"):
                            ev_out = eval_bet_payout(custom_sp["picks"], res["result"])
                            ref_note = f" ／ 返還: {'・'.join(ev_out['refund_list'])}" if ev_out["refund_list"] else ""
                            if ev_out["is_full_refund"]:
                                st.info(f"↺ **全点返還（±0円）**{ref_note}")
                            elif ev_out["is_hit"]:
                                st.success(
                                    f"🎉 **この選択で的中！** {' / '.join(ev_out['hit_list'])}{ref_note} ｜ 収支 **{ev_out['profit']:+,}円**"
                                )
                            else:
                                win_str = "・".join(r["combo"] for r in res["result"]["results_3t"])
                                st.info(
                                    f"📝 この選択は不的中（確定出目：{win_str}{ref_note} ／ 収支 **{ev_out['profit']:+,}円**）"
                                )

                        cap_disp = 155 if plan["win_code"] == "honmei" else max_item_ev
                        st.dataframe(
                            format_picks_df(
                                custom_sp["picks"],
                                cap_pct=cap_disp,
                                show_role=(custom_sp["actual_mode"] == "honsen_gaeshi"),
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )
