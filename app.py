import gzip
import json
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

st.set_page_config(
    page_title="競艇AI 120通りEVスキャナー",
    page_icon="🚤",
    layout="wide",
    initial_sidebar_state="collapsed",
)

VENUES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}
GRADE_MAP = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}
HEADERS = {"User-Agent": "Mozilla/5.0"}

_tls = threading.local()


@st.cache_resource
def load_ai_models():
    with gzip.open("kyotei_lgb_120.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    m1 = lgb.Booster(model_str=data["m1_str"])
    m2 = lgb.Booster(model_str=data["m2_str"])
    m3 = lgb.Booster(model_str=data["m3_str"])
    feature_cols = data["feature_cols"]
    combos_120 = data["combos_120"]
    combo_to_idx = {c: i for i, c in enumerate(combos_120)}
    return m1, m2, m3, feature_cols, combos_120, combo_to_idx


def now_jst():
    return datetime.now(timezone(timedelta(hours=9)))


def fetch_html(url):
    if not hasattr(_tls, "session"):
        s = requests.Session()
        s.headers.update(HEADERS)
        _tls.session = s
    for _ in range(2):
        try:
            r = _tls.session.get(url, timeout=20)
            if r.status_code == 200 and len(r.content) > 1000:
                return r.content.decode("utf-8", errors="ignore")
        except Exception:
            time.sleep(0.4)
    return ""


@st.cache_data(ttl=1800)
def fetch_today_venues_and_deadlines(hd):
    """本日開催場と全12Rの締切時刻を30分キャッシュ（2回目以降を大幅高速化）"""
    index_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}")
    jcds = sorted({int(m) for m in re.findall(r"jcd=(\d{2})", index_html) if 1 <= int(m) <= 24})

    def get_dl(jcd):
        html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/racelist?rno=1&jcd={jcd:02d}&hd={hd}")
        m = re.search(r"締切予定時刻[\s\S]*?</tr>", html)
        if not m:
            return jcd, {}
        times = re.findall(r"(\d{1,2}:\d{2})", m.group(0))
        dl_map = {idx: f"{int(t.split(':')[0]):02d}:{t.split(':')[1]}" for idx, t in enumerate(times[:12], 1)}
        return jcd, dl_map

    deadlines = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for jcd, dl_map in ex.map(get_dl, jcds):
            deadlines[jcd] = dl_map
    return jcds, deadlines


def parse_racelist_html(html):
    soup = BeautifulSoup(html, "lxml")
    boats = {}
    for idx, tb in enumerate(soup.select("tbody.is-fs12")[:6], 1):
        txt = tb.get_text(" ", strip=True)
        m_grade = re.search(r"(A1|A2|B1|B2)", txt)
        grade = m_grade.group(1) if m_grade else "B1"
        name_div = tb.select_one("div.is-fs18")
        name = re.sub(r"[\s\u3000]+", "", name_div.get_text(strip=True)) if name_div else f"{idx}号艇"
        m_age = re.search(r"(\d{2})歳", txt)
        age = int(m_age.group(1)) if m_age else 35
        m_wt = re.search(r"(\d{2}(?:\.\d)?)kg", txt)
        weight = float(m_wt.group(1)) if m_wt else 52.0

        win_trips, mot_trips = [], []
        for td in tb.find_all("td"):
            lines = [s.strip() for s in td.get_text("\n").splitlines() if s.strip()]
            if len(lines) == 3 and re.match(r"^(\d\.\d{2}|-)$", lines[0]) and re.match(r"^(\d{1,3}\.\d{2}|-)$", lines[1]):
                win_trips.append(lines)
            elif len(lines) == 3 and re.match(r"^\d{1,3}$", lines[0]) and re.match(r"^(\d{1,3}\.\d{2}|-)$", lines[1]):
                mot_trips.append(lines)

        def to_f(v, default=0.0):
            try:
                return float(v)
            except Exception:
                return default

        nat_win = to_f(win_trips[0][0], 4.5) if len(win_trips) > 0 else 4.5
        nat_2ren = to_f(win_trips[0][1], 25.0) if len(win_trips) > 0 else 25.0
        loc_win = to_f(win_trips[1][0], nat_win) if len(win_trips) > 1 else nat_win
        loc_2ren = to_f(win_trips[1][1], nat_2ren) if len(win_trips) > 1 else nat_2ren
        mot_2ren = to_f(mot_trips[0][1], 30.0) if len(mot_trips) > 0 else 30.0
        boa_2ren = to_f(mot_trips[1][1], 30.0) if len(mot_trips) > 1 else 30.0

        boats[idx] = {
            "name": name, "grade": grade, "age": age, "weight": weight,
            "nat_win": nat_win, "nat_2ren": nat_2ren,
            "loc_win": loc_win, "loc_2ren": loc_2ren,
            "motor_2ren": mot_2ren, "boat_2ren": boa_2ren,
        }
    return boats


def parse_beforeinfo_html(html):
    soup = BeautifulSoup(html, "lxml")
    wind_speed, wave_height = 0, 0
    for unit in soup.select("div.weather1_bodyUnit"):
        t = unit.get_text(" ", strip=True)
        if "風速" in t:
            m = re.search(r"(\d+)\s*m", t)
            if m:
                wind_speed = int(m.group(1))
        if "波高" in t:
            m = re.search(r"(\d+)\s*cm", t)
            if m:
                wave_height = int(m.group(1))

    exhibits = {}
    for idx, tb in enumerate(soup.select("tbody.is-fs12")[:6], 1):
        tr = tb.find("tr")
        if not tr:
            continue
        tds = tr.find_all("td")
        ex_val = np.nan
        if len(tds) > 4:
            s = tds[4].get_text(strip=True)
            if re.match(r"^\d\.\d{2}$", s):
                v = float(s)
                if 5.8 <= v <= 8.5:
                    ex_val = v
        if np.isnan(ex_val):
            for td in tds:
                s = td.get_text(strip=True)
                if re.match(r"^[67]\.\d{2}$", s):
                    ex_val = float(s)
                    break
        exhibits[idx] = ex_val
    return wind_speed, wave_height, exhibits


def parse_odds3t_html(html):
    soup = BeautifulSoup(html, "lxml")
    cells = soup.select("td.oddsPoint")
    if len(cells) != 120:
        return {}
    vals = []
    for c in cells:
        try:
            vals.append(float(c.get_text(strip=True)))
        except Exception:
            vals.append(np.nan)
    odds_map = {}
    for first in range(1, 7):
        s_list = [n for n in range(1, 7) if n != first]
        for s_idx, second in enumerate(s_list):
            t_list = [n for n in range(1, 7) if n != first and n != second]
            for t_idx, third in enumerate(t_list):
                odds_map[f"{first}-{second}-{third}"] = vals[(s_idx * 4 + t_idx) * 6 + (first - 1)]
    return odds_map


def build_features_one_safe(jcd, rno, wind_speed, wave_height, boats, exhibits, feature_cols):
    valid_exhs = [v for v in exhibits.values() if not pd.isna(v)]
    fallback_exh = float(np.mean(valid_exhs)) if valid_exhs else 6.80
    safe_exh = {b: (exhibits.get(b) if not pd.isna(exhibits.get(b, np.nan)) else fallback_exh) for b in range(1, 7)}

    row = {"jcd": jcd, "rno": rno, "wind_speed": wind_speed, "wave_height": wave_height}
    for b in range(1, 7):
        bd = boats[b]
        row[f"b{b}_grade"] = bd["grade"]
        for col in ["age", "weight", "nat_win", "nat_2ren", "loc_win", "loc_2ren", "motor_2ren", "boat_2ren"]:
            row[f"b{b}_{col}"] = bd[col]
        row[f"b{b}_exhibit"] = safe_exh[b]

    src_df = pd.DataFrame([row])
    X = pd.DataFrame(index=src_df.index)
    X["jcd"] = src_df["jcd"].astype("int32")
    X["rno"] = src_df["rno"].astype("int32")
    X["wind_speed"] = src_df["wind_speed"].astype("float32")
    X["wave_height"] = src_df["wave_height"].astype("float32")

    for b in range(1, 7):
        X[f"b{b}_grade_num"] = src_df[f"b{b}_grade"].map(GRADE_MAP).fillna(2).astype("float32")
        for col in ["age", "weight", "nat_win", "nat_2ren", "loc_win", "loc_2ren", "motor_2ren", "boat_2ren", "exhibit"]:
            X[f"b{b}_{col}"] = pd.to_numeric(src_df[f"b{b}_{col}"], errors="coerce").astype("float32")

    win_cols = [f"b{b}_nat_win" for b in range(1, 7)]
    mot_cols = [f"b{b}_motor_2ren" for b in range(1, 7)]
    exh_cols = [f"b{b}_exhibit" for b in range(1, 7)]

    win_mean = X[win_cols].mean(axis=1)
    win_std = X[win_cols].std(axis=1).fillna(0)
    mot_mean = X[mot_cols].mean(axis=1)
    exh_mean = X[exh_cols].mean(axis=1)
    win_ranks = X[win_cols].rank(axis=1, ascending=False, method="min")
    exh_ranks = X[exh_cols].rank(axis=1, ascending=True, method="min")

    X["race_win_mean"] = win_mean.astype("float32")
    X["race_win_std"] = win_std.astype("float32")
    for b in range(1, 7):
        X[f"b{b}_nat_win_diff"] = (X[f"b{b}_nat_win"] - win_mean).astype("float32")
        X[f"b{b}_motor_diff"] = (X[f"b{b}_motor_2ren"] - mot_mean).astype("float32")
        X[f"b{b}_exhibit_diff"] = (X[f"b{b}_exhibit"] - exh_mean).astype("float32")
        X[f"b{b}_nat_win_rank"] = win_ranks[f"b{b}_nat_win"].astype("float32")
        X[f"b{b}_exhibit_rank"] = exh_ranks[f"b{b}_exhibit"].astype("float32")

    X["b1_vs_b2_win"] = (X["b1_nat_win"] - X["b2_nat_win"]).astype("float32")
    X["b1_vs_max_out_win"] = (X["b1_nat_win"] - X[[f"b{b}_nat_win" for b in range(2, 7)]].max(axis=1)).astype("float32")
    X["b1_vs_b2_exh"] = (X["b1_exhibit"] - X["b2_exhibit"]).astype("float32")
    return X[feature_cols]


def add_selected_boat_features(X_base, boat_idx_arr, prefix):
    n = len(X_base)
    rows = np.arange(n)
    idx = np.asarray(boat_idx_arr, dtype=int)
    out = pd.DataFrame(index=X_base.index)
    out[f"{prefix}_boat"] = idx.astype("int32")
    for suffix in ["grade_num", "nat_win", "nat_win_diff", "loc_win", "motor_2ren", "exhibit_diff"]:
        mat = np.column_stack([X_base[f"b{b}_{suffix}"].to_numpy() for b in range(1, 7)])
        out[f"{prefix}_{suffix}"] = mat[rows, idx].astype("float32")
    return out


def predict_120_batch(X_part, m1, m2, m3, combo_to_idx):
    n = len(X_part)
    p1 = np.atleast_2d(m1.predict(X_part))
    probs = np.zeros((n, 120), dtype=np.float64)
    for i in range(6):
        f_df = add_selected_boat_features(X_part, np.full(n, i, dtype=int), "first")
        p2 = np.atleast_2d(m2.predict(pd.concat([X_part, f_df], axis=1)))
        p2[:, i] = 0.0
        p2 /= np.clip(p2.sum(axis=1, keepdims=True), 1e-12, None)
        for j in range(6):
            if j == i:
                continue
            s_df = add_selected_boat_features(X_part, np.full(n, j, dtype=int), "second")
            p3 = np.atleast_2d(m3.predict(pd.concat([X_part, f_df, s_df], axis=1)))
            p3[:, i] = 0.0
            p3[:, j] = 0.0
            p3 /= np.clip(p3.sum(axis=1, keepdims=True), 1e-12, None)
            for k in range(6):
                if k == i or k == j:
                    continue
                probs[:, combo_to_idx[f"{i+1}-{j+1}-{k+1}"]] = p1[:, i] * p2[:, j] * p3[:, k]
    probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    return p1, probs


# ============================================================================
# UI メイン画面
# ============================================================================
m1, m2, m3, FEATURE_COLS, COMBOS_120, COMBO_TO_IDX = load_ai_models()
now_dt = now_jst()
hd = now_dt.strftime("%Y%m%d")

st.markdown("### 🚤 競艇AI 120通りEVスキャナー")
st.caption(f"LightGBM 3段階モデル（全120通り=100%） ｜ {now_dt.strftime('%Y/%m/%d %H:%M')} JST")

tab_scan, tab_race = st.tabs(["🔥 全場EVスキャン", "🔍 個別レース詳細"])

# --- タブ1: 全場EVスキャン ---
with tab_scan:
    with st.expander("⚙️ 抽出条件の設定（タップで変更）", expanded=False):
        c1, c2 = st.columns(2)
        min_ev = c1.number_input("最低期待値 EV (%)", min_value=100, max_value=500, value=200, step=10)
        min_prob = c2.number_input("最低AI確率 (%)", min_value=1.0, max_value=20.0, value=3.0, step=0.5)
        c3, c4 = st.columns(2)
        max_wait = c3.slider("締切まで（分以内）", min_value=15, max_value=120, value=45, step=5)
        only_exh = c4.checkbox("展示発表済みのみ（推奨）", value=True)
        one_per_race = st.checkbox("1レースにつき最高EVの1点のみ表示", value=False)

    if st.button("🚀 全場をスキャンしてEV抽出", type="primary", use_container_width=True):
        t0 = time.time()
        status = st.status("本日の開催場・締切時刻を確認中...", expanded=True)
        jcds, dl_all = fetch_today_venues_and_deadlines(hd)

        now_cur = now_jst()
        tasks = []
        for jcd in jcds:
            dl_map = dl_all.get(jcd, {})
            for rno in range(1, 13):
                dl_str = dl_map.get(rno, "")
                if not dl_str:
                    continue
                hh, mm = map(int, dl_str.split(":"))
                dl_dt = now_cur.replace(hour=hh, minute=mm, second=0, microsecond=0)
                rem_min = int((dl_dt - now_cur).total_seconds() // 60)
                if 0 < rem_min <= max_wait:
                    tasks.append((jcd, rno, hd, dl_str, rem_min))

        if not tasks:
            status.update(label="対象レースがありませんでした", state="complete")
            st.warning(f"これから{max_wait}分以内に締切のレースがありません。設定で時間を延ばすか、開催時間中に実行してください。")
        else:
            tasks.sort(key=lambda x: x[4])
            status.write(f"📡 候補 {len(tasks)}R の展示・全120通りオッズを取得中...")

            def fetch_pack(task):
                jcd, rno, d_str, dl_str, rem_min = task
                b_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={d_str}")
                if not b_html:
                    return None
                wind, wave, exhibits = parse_beforeinfo_html(b_html)
                has_exh = sum(1 for v in exhibits.values() if not pd.isna(v)) == 6
                if only_exh and not has_exh:
                    return None
                o_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd:02d}&hd={d_str}")
                odds_map = parse_odds3t_html(o_html) if o_html else {}
                if not odds_map or all(pd.isna(v) for v in odds_map.values()):
                    return None
                r_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd:02d}&hd={d_str}")
                boats = parse_racelist_html(r_html) if r_html else {}
                if len(boats) != 6:
                    return None
                X_one = build_features_one_safe(jcd, rno, wind, wave, boats, exhibits, FEATURE_COLS)
                return {
                    "jcd": jcd, "venue": VENUES.get(jcd, f"場{jcd}"), "rno": rno,
                    "deadline": dl_str, "rem_min": rem_min,
                    "wind": wind, "wave": wave, "has_exh": has_exh,
                    "b1": f"{boats[1]['grade']}({boats[1]['nat_win']:.2f})",
                    "odds_map": odds_map, "X_one": X_one,
                }

            packs = []
            with ThreadPoolExecutor(max_workers=4) as ex:
                for res in ex.map(fetch_pack, tasks):
                    if res is not None:
                        packs.append(res)

            if not packs:
                status.update(label="展示発表済み・発売中レースなし", state="complete")
                st.info("現在、展示発表済みでオッズ発売中のレースがありませんでした。数分後に再度お試しください。")
            else:
                status.write(f"🧮 {len(packs)}R × 120通りのAI確率を一括計算中...")
                X_all = pd.concat([p["X_one"] for p in packs], ignore_index=True)
                _, probs_all = predict_120_batch(X_all, m1, m2, m3, COMBO_TO_IDX)

                rows = []
                for idx, p in enumerate(packs):
                    probs_120 = probs_all[idx]
                    r_hits = []
                    for c_idx, combo in enumerate(COMBOS_120):
                        prob_pct = probs_120[c_idx] * 100.0
                        if prob_pct < min_prob:
                            continue
                        odds = p["odds_map"].get(combo, np.nan)
                        if pd.isna(odds) or odds < 1.0:
                            continue
                        ev = prob_pct * odds
                        r_hits.append({
                            "展示": "✅" if p["has_exh"] else "⏳",
                            "場R": f"{p['venue']}{p['rno']}R",
                            "締切": f"{p['deadline']}(残{p['rem_min']}分)",
                            "買い目": combo,
                            "EV%": round(ev, 1),
                            "AI%": round(prob_pct, 2),
                            "オッズ": round(odds, 1),
                            "適正": round(100.0 / prob_pct, 1),
                            "市場%": round(75.0 / odds, 2),
                            "1号艇": p["b1"],
                            "水面": f"風{p['wind']}m/波{p['wave']}cm",
                            "_rem": p["rem_min"],
                        })
                    if r_hits:
                        r_hits.sort(key=lambda x: x["EV%"], reverse=True)
                        rows.append(r_hits[0]) if one_per_race else rows.extend(r_hits)

                status.update(label=f"✅ 完了（{time.time()-t0:.1f}秒 / 解析 {len(packs)}R）", state="complete", expanded=False)

                df_all = pd.DataFrame(rows)
                df_ev = df_all[df_all["EV%"] >= min_ev].sort_values(["_rem", "EV%"], ascending=[True, False])

                if len(df_ev) > 0:
                    st.success(f"🔥 期待値 {min_ev}%超：{len(df_ev)}点ヒット！")
                    st.dataframe(df_ev.drop(columns=["_rem"]), use_container_width=True, hide_index=True)
                else:
                    max_ev = df_all["EV%"].max() if len(df_all) > 0 else 0.0
                    st.warning(f"🛑 現在 EV {min_ev}%超 はありません（現在の最高EV: {max_ev:.1f}%）")

                st.markdown(f"#### 📊 現在の期待値ランキング TOP15（解析 {len(packs)}R）")
                df_top = df_all.sort_values("EV%", ascending=False).head(15).drop(columns=["_rem"])
                st.dataframe(df_top, use_container_width=True, hide_index=True)

# --- タブ2: 個別レース詳細 ---
with tab_race:
    jcds_today, _ = fetch_today_venues_and_deadlines(hd)
    if not jcds_today:
        st.warning("本日の開催場を取得できませんでした。")
    else:
        col_v, col_r = st.columns(2)
        sel_jcd = col_v.selectbox("開催場", jcds_today, format_func=lambda c: f"{c:02d}: {VENUES.get(c, c)}")
        sel_rno = col_r.selectbox("レース番号", list(range(1, 13)), format_func=lambda r: f"{r}R")
        min_p_single = st.slider("EV表示の最低AI確率 (%)", 0.5, 10.0, 2.0, 0.5)

        if st.button("🔍 このレースの120通りを解析", type="primary", use_container_width=True):
            with st.spinner("出走表・展示・全120通りオッズを取得＆AI計算中..."):
                r_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={sel_rno}&jcd={sel_jcd:02d}&hd={hd}")
                boats = parse_racelist_html(r_html) if r_html else {}
                if len(boats) != 6:
                    st.error("出走表を取得できませんでした。")
                else:
                    b_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={sel_rno}&jcd={sel_jcd:02d}&hd={hd}")
                    wind, wave, exhibits = parse_beforeinfo_html(b_html) if b_html else (0, 0, {})
                    has_exh = sum(1 for v in exhibits.values() if not pd.isna(v)) == 6
                    o_html = fetch_html(f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={sel_rno}&jcd={sel_jcd:02d}&hd={hd}")
                    odds_map = parse_odds3t_html(o_html) if o_html else {}

                    X_one = build_features_one_safe(sel_jcd, sel_rno, wind, wave, boats, exhibits, FEATURE_COLS)
                    p1_mat, probs_mat = predict_120_batch(X_one, m1, m2, m3, COMBO_TO_IDX)
                    p1, probs_120 = p1_mat[0], probs_mat[0]

                    exh_badge = "✅ 展示反映済み" if has_exh else "⚠️ 展示未発表（展示後に再解析推奨）"
                    st.info(f"**{VENUES[sel_jcd]} {sel_rno}R** ｜ 風{wind}m / 波{wave}cm ｜ {exh_badge}")

                    b_rows = [{
                        "枠": b, "選手": boats[b]["name"], "級": boats[b]["grade"],
                        "勝率": boats[b]["nat_win"], "ﾓｰﾀｰ": boats[b]["motor_2ren"],
                        "展示": exhibits.get(b, np.nan), "1着AI%": round(p1[b - 1] * 100, 1),
                    } for b in range(1, 7)]
                    st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

                    rows_120 = []
                    for idx, combo in enumerate(COMBOS_120):
                        p_pct = probs_120[idx] * 100.0
                        odds = odds_map.get(combo, np.nan)
                        rows_120.append({
                            "買い目": combo,
                            "AI%": round(p_pct, 2),
                            "適正": round(100.0 / p_pct, 1) if p_pct > 0 else np.nan,
                            "オッズ": round(odds, 1) if not pd.isna(odds) else np.nan,
                            "EV%": round(p_pct * odds, 1) if not pd.isna(odds) else np.nan,
                        })
                    df_120 = pd.DataFrame(rows_120)

                    if df_120["オッズ"].notna().any():
                        st.markdown(f"#### 🔥 期待値(EV)ランキング TOP15（AI {min_p_single}%以上）")
                        df_ev_top = df_120[df_120["AI%"] >= min_p_single].dropna(subset=["EV%"]).sort_values("EV%", ascending=False).head(15)
                        st.dataframe(df_ev_top, use_container_width=True, hide_index=True)

                    st.markdown("#### 📊 AI確率ランキング TOP15（全120通り合計 100.0%）")
                    st.dataframe(df_120.sort_values("AI%", ascending=False).head(15), use_container_width=True, hide_index=True)
