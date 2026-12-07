import gzip
import json
import os
import re
import sys
import threading
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from requests.adapters import HTTPAdapter

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

JST = timezone(timedelta(hours=9))
OUT_DIR = "data/daily_odds"
GRADE_MAP = {"A1": 4.0, "A2": 3.0, "B1": 2.0, "B2": 1.0}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.boatrace.jp/",
    "Connection": "keep-alive",
}

_tls = threading.local()


def get_session():
    sess = getattr(_tls, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.headers.update(HEADERS)
        _tls.sess = sess
    return sess


def _to_float(s, default=None):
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


def _get_soup(sess, url: str):
    r = sess.get(url, timeout=15)
    r.raise_for_status()
    return BeautifulSoup(r.content, "lxml")


def fetch_day_venues(hd: str):
    sess = get_session()
    soup = _get_soup(sess, f"https://www.boatrace.jp/owpc/pc/race/index?hd={hd}")
    jcds = set()
    for a in soup.find_all("a", href=True):
        m = re.search(r"jcd=(\d{2})", a["href"])
        if m and ("racelist" in a["href"] or "raceindex" in a["href"]):
            v = int(m.group(1))
            if 1 <= v <= 24:
                jcds.add(v)
    return sorted(jcds)


def fetch_one_race_full(hd: str, jcd: int, rno: int):
    sess = get_session()
    try:
        # 1) 出走表
        soup_rl = _get_soup(sess, f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={rno}&jcd={jcd:02d}&hd={hd}")
        r_title_el = soup_rl.select_one("h3.title16_titleDetail__add2020")
        raw_title = r_title_el.get_text(" ", strip=True) if r_title_el else ""
        race_name = re.sub(r"\s*\d{3,4}m\s*", "", raw_title).strip() or "一般"
        race_class = classify_race_name(race_name)

        day_in_series = 3
        for idx_t, li in enumerate(soup_rl.select("ul.tab2_tabs li"), 1):
            cls = li.get("class", [])
            if "is-active2" in cls or "is-active" in cls:
                t_txt = li.get_text(" ", strip=True)
                if "初日" in t_txt:
                    day_in_series = 1
                elif "最終日" in t_txt:
                    day_in_series = min(max(idx_t, 4), 7)
                else:
                    m_d = re.search(r"(\d+)日目", t_txt)
                    if m_d:
                        day_in_series = int(m_d.group(1))
                break

        tbodies = soup_rl.select("tbody.is-fs12")
        if len(tbodies) < 6:
            return None
        boats = []
        for idx, tb in enumerate(tbodies[:6], 1):
            trs = tb.find_all("tr")
            tds = trs[0].find_all("td") if trs else []
            if len(tds) < 8:
                return None
            info_td = tds[2]
            fs11 = info_td.select("div.is-fs11")
            id_g = fs11[0].get_text(" ", strip=True) if len(fs11) >= 1 else ""
            m_id = re.search(r"(\d{4})", id_g)
            m_gr = re.search(r"(A1|A2|B1|B2)", id_g)
            age_w = fs11[1].get_text(" ", strip=True) if len(fs11) >= 2 else ""
            m_age = re.search(r"(\d{2})歳", age_w)
            m_wgt = re.search(r"(\d{2}\.\d)kg", age_w)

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

            grade_str = m_gr.group(1) if m_gr else "B1"
            boats.append({
                "boat_no": idx,
                "racer_id": int(m_id.group(1)) if m_id else -1,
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

        # 2) 直前情報
        soup_bf = _get_soup(sess, f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}")
        bf = {
            "wind_speed": 2.0, "wave_height": 2.0, "wind_num": 17,
            "boats": {
                str(b): {
                    "exhibit": None, "tilt": -0.5, "parts": 0.0, "parts_ring": 0.0,
                    "parts_cnt": 0.0, "ex_course": float(b), "ex_st": None, "ex_f": 0.0, "ex_l": 0.0,
                }
                for b in range(1, 7)
            },
        }
        ex_cnt, crs_cnt = 0, 0
        for idx, tb in enumerate(soup_bf.select("tbody.is-fs12")[:6], 1):
            tr0 = tb.find("tr")
            tds = tr0.find_all("td") if tr0 else []
            if len(tds) >= 8:
                ev = _to_float(tds[4].get_text(strip=True), None)
                if ev is not None and 6.0 <= ev <= 8.0:
                    bf["boats"][str(idx)]["exhibit"] = ev
                    ex_cnt += 1
                tv = _to_float(tds[5].get_text(strip=True), -0.5)
                bf["boats"][str(idx)]["tilt"] = tv if tv is not None else -0.5
                items = [li.get_text(strip=True) for li in tds[7].find_all("li") if li.get_text(strip=True)]
                if not items:
                    rp = tds[7].get_text(" ", strip=True)
                    if rp and rp not in ("-", "－"):
                        items = [x for x in re.split(r"[\s ]+", rp) if x]
                if items:
                    pt = " ".join(items)
                    bf["boats"][str(idx)]["parts"] = 1.0
                    bf["boats"][str(idx)]["parts_cnt"] = float(len(items))
                    bf["boats"][str(idx)]["parts_ring"] = 1.0 if ("リング" in pt or "ﾘﾝｸﾞ" in pt) else 0.0

        for c_idx, div in enumerate(soup_bf.select("div.table1_boatImage1")[:6], 1):
            num_el = div.select_one("span.table1_boatImage1Number")
            tim_el = div.select_one("span.table1_boatImage1Time")
            if not num_el:
                continue
            mb = re.search(r"([1-6])", num_el.get_text(strip=True))
            if not mb:
                continue
            bno = mb.group(1)
            bf["boats"][bno]["ex_course"] = float(c_idx)
            crs_cnt += 1
            if tim_el:
                tt = tim_el.get_text(strip=True).upper()
                if "F" in tt:
                    bf["boats"][bno]["ex_f"] = 1.0
                    bf["boats"][bno]["ex_st"] = -abs(_to_float(tt, 0.02))
                elif "L" in tt:
                    bf["boats"][bno]["ex_l"] = 1.0
                    bf["boats"][bno]["ex_st"] = 1.0
                else:
                    val = _to_float(tt, None)
                    if val is not None:
                        bf["boats"][bno]["ex_st"] = val

        wb = soup_bf.select_one("div.weather1")
        if wb:
            wt = wb.get_text(" ", strip=True)
            mw = re.search(r"風速\s*(\d+(?:\.\d+)?)\s*m", wt)
            mh = re.search(r"波高\s*(\d+(?:\.\d+)?)\s*cm", wt)
            if mw:
                bf["wind_speed"] = float(mw.group(1))
            if mh:
                bf["wave_height"] = float(mh.group(1))
            for el in wb.select("p.weather1_bodyUnitImage"):
                for cls in el.get("class", []):
                    mwn = re.match(r"^is-wind(\d+)$", cls)
                    if mwn and 1 <= int(mwn.group(1)) <= 17:
                        bf["wind_num"] = int(mwn.group(1))
        if ex_cnt < 5 or crs_cnt < 5:
            return None

        # 3) 確定結果
        soup_res = _get_soup(sess, f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd:02d}&hd={hd}")
        if "データがありません" in soup_res.get_text(" ", strip=True):
            return None
        res_3t = []
        for tb in soup_res.find_all("tbody"):
            trs = tb.find_all("tr")
            if not trs:
                continue
            ftds = trs[0].find_all("td")
            if not ftds or unicodedata.normalize("NFKC", ftds[0].get_text(strip=True)) != "3連単":
                continue
            for tr in trs:
                rnums = tr.select("div.numberSet1_row")
                pels = tr.select("span.is-payout1")
                for ir, rel in enumerate(rnums):
                    ns = [unicodedata.normalize("NFKC", s.get_text(strip=True)) for s in rel.select("span.numberSet1_number")]
                    ns = [n for n in ns if re.match(r"^[1-6]$", n)]
                    if len(ns) != 3:
                        continue
                    pay = 0
                    if ir < len(pels):
                        mp = re.search(r"(\d[\d,]*)", unicodedata.normalize("NFKC", pels[ir].get_text(strip=True)))
                        if mp:
                            pay = int(mp.group(1).replace(",", ""))
                    if pay > 0:
                        res_3t.append({"combo": f"{ns[0]}-{ns[1]}-{ns[2]}", "payout": pay})
            if res_3t:
                break
        if not res_3t:
            return None

        refund_boats = []
        for table in soup_res.find_all("table"):
            if "返還" in table.get_text(" ", strip=True):
                tb = table.find("tbody")
                if tb:
                    for sp in tb.select("span.numberSet1_number"):
                        d = unicodedata.normalize("NFKC", sp.get_text(strip=True))
                        if re.match(r"^[1-6]$", d) and d not in refund_boats:
                            refund_boats.append(d)
                break

        # 4) 120通り最終オッズ
        soup_od = _get_soup(sess, f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={rno}&jcd={jcd:02d}&hd={hd}")
        tbody = soup_od.select_one("tbody.is-p3-0")
        if tbody is None:
            for tb in soup_od.find_all("tbody"):
                if len(tb.find_all("tr")) == 20:
                    tbody = tb
                    break
        if tbody is None:
            return None
        trs = tbody.find_all("tr")
        if len(trs) < 20:
            return None
        odds = {}
        cur2 = [0] * 6
        for ridx, tr in enumerate(trs[:20]):
            tds = tr.find_all("td")
            if ridx % 4 == 0:
                if len(tds) < 18:
                    continue
                for fst in range(1, 7):
                    base = (fst - 1) * 3
                    s2t, s3t, odt = tds[base].get_text(strip=True), tds[base + 1].get_text(strip=True), tds[base + 2].get_text(strip=True)
                    if s2t.isdigit():
                        cur2[fst - 1] = int(s2t)
                    if s3t.isdigit() and cur2[fst - 1]:
                        v = _to_float(odt, None)
                        if v is not None and v > 0:
                            odds[f"{fst}-{cur2[fst - 1]}-{int(s3t)}"] = v
            else:
                if len(tds) < 12:
                    continue
                for fst in range(1, 7):
                    base = (fst - 1) * 2
                    s3t, odt = tds[base].get_text(strip=True), tds[base + 1].get_text(strip=True)
                    if s3t.isdigit() and cur2[fst - 1]:
                        v = _to_float(odt, None)
                        if v is not None and v > 0:
                            odds[f"{fst}-{cur2[fst - 1]}-{int(s3t)}"] = v
        if len(odds) < 100:
            return None

        return {
            "hd": hd, "jcd": jcd, "rno": rno,
            "rl": {"race_name": race_name, "race_class": race_class, "day_in_series": day_in_series, "boats": boats},
            "bf": bf, "odds": odds, "results_3t": res_3t, "refund_boats": refund_boats,
        }
    except Exception:
        return None


def main():
    if len(sys.argv) > 1 and re.match(r"^\d{8}$", sys.argv[1]):
        hd = sys.argv[1]
    else:
        now_jst = datetime.now(JST)
        # 22時より前に起動した場合（遅延で日付をまたいだ場合など）は自動で前日分を取得
        target_dt = now_jst - timedelta(days=1) if now_jst.hour < 22 else now_jst
        hd = target_dt.strftime("%Y%m%d")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{hd}.json.gz")

    venues = fetch_day_venues(hd)
    print(f"Target date: {hd} / Open venues: {venues}", flush=True)
    if not venues:
        print("No open venues found.")
        return

    jobs = [(jcd, rno) for jcd in venues for rno in range(1, 13)]
    records = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one_race_full, hd, jcd, rno): (jcd, rno) for jcd, rno in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            jcd, rno = futs[fut]
            rec = fut.result()
            if rec is not None:
                records[f"{hd}_{jcd:02d}_{rno:02d}"] = rec
            if done % 30 == 0 or done == len(jobs):
                print(f"Progress: {done}/{len(jobs)} (valid: {len(records)})", flush=True)

    if records:
        with gzip.open(out_path, "wt", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, separators=(",", ":"))
        print(f"Saved {len(records)} races to {out_path}")
    else:
        print("No valid races collected.")


if __name__ == "__main__":
    main()
