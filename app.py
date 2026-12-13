import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from sklearn.cluster import KMeans
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler
    HAS_SK = True
except ImportError:
    HAS_SK = False

st.set_page_config(
    page_title="WeekendFinder Lampung",
    page_icon="🏖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLAUDE_MODEL = "claude-sonnet-5-5"
CL_COLORS = ["#1F77B4", "#D62728", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B"]
CL_NAMES_K3 = {1: "Popularitas digital sedang", 2: "Ulasan rendah, rating tinggi", 3: "Popularitas digital sangat tinggi"}
OFFICIAL_TRIPS = {2019: 17022530, 2020: 8525722, 2021: 9176866, 2022: 10925704, 2023: 13760697, 2024: 17875613}
CAT_ICONS = {"Semua": "🧭", "Pantai": "🏖️", "Pulau": "🏝️", "Air Terjun": "💦",
             "Bukit & Gunung": "⛰️", "Taman & Kolam": "🌳", "Lainnya": "📍"}
CAT_GRADS = {"Pantai": "linear-gradient(135deg,#7BDFF2,#1B98B8)", "Pulau": "linear-gradient(135deg,#A0E7E5,#2E8BC0)",
             "Air Terjun": "linear-gradient(135deg,#B8E1FF,#3D7EA6)", "Bukit & Gunung": "linear-gradient(135deg,#B5E48C,#52796F)",
             "Taman & Kolam": "linear-gradient(135deg,#FFE5A5,#6CB17A)", "Lainnya": "linear-gradient(135deg,#CDE7F0,#7AA6B8)"}
SCENES = [("Pagi", "linear-gradient(160deg,#FFD6A5,#7BDFF2 60%,#1B98B8)", "🌅"),
          ("Siang", "linear-gradient(160deg,#5EC8F2,#2EC4B6 55%,#0B6E99)", "☀️"),
          ("Senja", "linear-gradient(160deg,#FF9A6B,#E64A8A 50%,#4B3F9E)", "🌇"),
          ("Malam", "linear-gradient(160deg,#16335B,#2E4A8C 55%,#6C5CE7)", "🌙")]
SHADE = "linear-gradient(180deg,rgba(6,40,66,.5),rgba(6,40,66,.28) 55%,rgba(6,40,66,.6))"
GENERIC = {"pantai", "pulau", "wisata", "taman", "air", "terjun", "bukit", "gunung", "curug", "curup", "kolam",
           "lampung", "indah", "beach", "bay", "teluk", "desa", "kota", "the", "dan"}

CENTROIDS = {
    "Bandar Lampung": (-5.4292, 105.2610), "Metro": (-5.1131, 105.3067),
    "Lampung Selatan": (-5.6762, 105.5540), "Pesawaran": (-5.5364, 105.1342),
    "Pringsewu": (-5.3582, 104.9744), "Tanggamus": (-5.4150, 104.6230),
    "Pesisir Barat": (-5.1930, 103.9310), "Lampung Barat": (-5.0270, 104.1010),
    "Lampung Tengah": (-4.8750, 105.2350), "Lampung Timur": (-5.1130, 105.6800),
    "Lampung Utara": (-4.8250, 104.8800), "Way Kanan": (-4.4840, 104.5250),
    "Tulang Bawang": (-4.4420, 105.4580), "Tulang Bawang Barat": (-4.5270, 105.0520),
    "Mesuji": (-4.0430, 105.4010),
}
ALIASES = {
    "balam": "Bandar Lampung", "bandar lampung": "Bandar Lampung", "metro": "Metro",
    "lamsel": "Lampung Selatan", "lampung selatan": "Lampung Selatan", "pesawaran": "Pesawaran",
    "pringsewu": "Pringsewu", "tanggamus": "Tanggamus", "pesibar": "Pesisir Barat",
    "pesisir barat": "Pesisir Barat", "lambar": "Lampung Barat", "lampung barat": "Lampung Barat",
    "lamteng": "Lampung Tengah", "lampung tengah": "Lampung Tengah", "lamtim": "Lampung Timur",
    "lampung timur": "Lampung Timur", "lamut": "Lampung Utara", "lampung utara": "Lampung Utara",
    "way kanan": "Way Kanan", "tuba": "Tulang Bawang", "tulang bawang": "Tulang Bawang",
    "tubaba": "Tulang Bawang Barat", "tulang bawang barat": "Tulang Bawang Barat", "mesuji": "Mesuji",
}
CATS = {
    "Pantai": ["pantai", "beach", "bay", "teluk"],
    "Pulau": ["pulau", "island"],
    "Air Terjun": ["air terjun", "curug", "curup", "waterfall"],
    "Bukit & Gunung": ["bukit", "gunung", "hill"],
    "Taman & Kolam": ["taman", "kolam", "water park", "waterpark"],
}
SORTS = {"Rating tertinggi": ("rating", False), "Ulasan terbanyak": ("jumlah_ulasan", False), "Abjad A-Z": ("tempat", True)}
COLORS = ["#0FA3B1", "#FF7A59", "#0B4F6C", "#F7B538", "#6C9A8B", "#E4572E", "#5B8DEF", "#A66DD4",
          "#2EC4B6", "#FF9F1C", "#3D5A80", "#EE6C4D", "#98C1D9", "#8AC926", "#C77DFF"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', sans-serif; color: #0F2A3A; }
.stApp { background: #F3F9FB; }
header[data-testid="stHeader"] {
  position: absolute !important;
  top: 0 !important;
  background: transparent !important;
  pointer-events: none;
}
header[data-testid="stHeader"] button,
[data-testid="stSidebarCollapsedControl"] {
  pointer-events: auto;
}
/* Sembunyikan Share ★ ✏️ saat tidak disentuh, muncul saat kursor di pojok kanan atas */
[data-testid="stToolbar"] {
  opacity: 0 !important;
  pointer-events: auto !important;
  transition: opacity 0.2s ease;
}
[data-testid="stToolbar"]:hover {
  opacity: 1 !important;
}
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 100% !important;
  padding-top: 0rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
  padding-bottom: 3rem;
}
/* Sejajarkan tombol tutup (<<) satu baris dengan WisataFinder Lampung */
[data-testid="stSidebarHeader"] {
  position: absolute !important;
  top: 0.75rem !important;
  right: 0.55rem !important;
  left: auto !important;
  width: auto !important;
  height: auto !important;
  padding: 0 !important;
  z-index: 10 !important;
  background: transparent !important;
}
[data-testid="stSidebarUserContent"] {
  padding-top: 0.85rem !important;
}
.topbar { display:flex; align-items:center; justify-content:space-between; padding:.2rem .3rem .9rem; }
.brand { font-weight:800; font-size:1.35rem; color:#0B4F6C; }
.brand span { color:#FF7A59; }
.topnote { font-size:.85rem; color:#4B6A7A; font-weight:600; }

.hero {
  position: relative;
  overflow: hidden;
  border-radius: 0;
  margin: 0 -1.5rem 1rem;
  padding: 3.4rem 1.5rem 7rem;
  text-align: center;
  color: #fff;
  background: linear-gradient(125deg,#FF9A6B,#FF7A8E 28%,#1FB5BF 62%,#0B5F86);
  background-size: 300% 300%;
  animation: seaShift 22s ease infinite;
}
.hero.photo { background-size:cover; background-position:center; animation:pan 40s ease-in-out infinite alternate; }
@keyframes seaShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes pan { from{background-position:0% 50%} to{background-position:100% 50%} }
.hero::before, .hero::after { content:""; position:absolute; left:0; right:0; bottom:-1px; height:64px;
  background-repeat:repeat-x; background-size:1200px 64px; }
.hero::before { background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 60' preserveAspectRatio='none'%3E%3Cpath d='M0 30 Q150 0 300 30 T600 30 T900 30 T1200 30 V60 H0Z' fill='%23ffffff' fill-opacity='0.45'/%3E%3C/svg%3E");
  height:78px; background-size:1200px 78px; animation:wave 26s linear infinite reverse; }
.hero::after { background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 60' preserveAspectRatio='none'%3E%3Cpath d='M0 30 Q150 0 300 30 T600 30 T900 30 T1200 30 V60 H0Z' fill='%23F3F9FB'/%3E%3C/svg%3E");
  animation:wave 16s linear infinite; }
@keyframes wave { from{background-position-x:0} to{background-position-x:1200px} }
.hero > * { position:relative; z-index:1; }
.hero-badge { display:inline-block; background:rgba(11,79,108,.45); backdrop-filter:blur(8px); border:1px solid rgba(255,255,255,.35);
  border-radius:999px; padding:.4rem 1rem; font-size:.85rem; font-weight:700; }
.hero h1 { font-size:clamp(2rem,4.6vw,3.6rem); font-weight:800; line-height:1.1; margin:1.1rem auto .9rem; max-width:860px;
  text-shadow:0 3px 18px rgba(0,40,70,.35); color:#fff; }
.hero h1 .grad { background:linear-gradient(90deg,#9CF6F6,#FFF3B0); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; text-shadow:none; }
.hero p { max-width:640px; margin:0 auto 1.4rem; font-size:1.02rem; font-weight:500; line-height:1.6; color:#fff; }
.picks { display:flex; flex-wrap:wrap; justify-content:center; gap:.6rem; }
.pick { background:rgba(11,79,108,.5); backdrop-filter:blur(8px); border:1px solid rgba(255,255,255,.3);
  border-radius:999px; padding:.45rem .95rem; font-size:.86rem; font-weight:700;
  color:#fff !important; text-decoration:none !important; transition:transform .15s, background .15s; }
a.pick:hover { background:rgba(11,79,108,.85); transform:translateY(-2px); color:#fff !important; }
.pick b { color:#FFD166; }

.feat { background:#fff; border:1px solid #DCEBF1; border-radius:16px; padding:.9rem 1rem; height:100%; }
.feat .t { font-weight:800; color:#0B4F6C; font-size:.95rem; }
.feat .d { font-size:.82rem; color:#4B6A7A; margin-top:.15rem; }

[data-testid="stVerticalBlockBorderWrapper"] { border-radius:18px; border-color:#DCEBF1; background:#fff; }
.badge { display:inline-block; background:#E3F5F7; color:#0B6E78; font-size:.74rem; font-weight:700; border-radius:8px; padding:.15rem .55rem; }
.c-title { font-size:1.05rem; font-weight:800; color:#0F2A3A; margin:.5rem 0 .15rem; line-height:1.3; min-height:2.7rem; }
.c-sub { font-size:.84rem; color:#4B6A7A; font-weight:500; }
.c-rate { margin-top:.4rem; font-size:.92rem; }
.stars { color:#F7A400; letter-spacing:1px; }

.stTabs [data-baseweb="tab-list"] { gap:6px; background:#fff; padding:6px; border-radius:16px; border:1px solid #DCEBF1; }
.stTabs [data-baseweb="tab"] { border-radius:11px; padding:8px 16px; font-weight:700; color:#35566A; background:transparent; }
.stTabs [aria-selected="true"] { background:#0B4F6C !important; color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stButton > button, .stDownloadButton > button, .stLinkButton > a { border-radius:12px !important; font-weight:700 !important; }
.stButton > button[kind="primary"] { background:#FF7A59; border-color:#FF7A59; }

.hero > .slides { position:absolute; inset:0; z-index:0; overflow:hidden; }
.hero::before, .hero::after { z-index:2; }
.slide { position:absolute; inset:0; background-size:cover; background-position:center; opacity:0;
  animation:slideFade 28s linear infinite; animation-delay:calc(var(--i) * 7s); }
@keyframes slideFade { 0%{opacity:0;transform:scale(1)} 4%{opacity:1} 25%{opacity:1} 30%{opacity:0;transform:scale(1.12)} 100%{opacity:0;transform:scale(1.12)} }
.slide .cap { position:absolute; left:9%; bottom:5.2rem; background:rgba(11,79,108,.55); backdrop-filter:blur(6px);
  color:#fff; font-size:.8rem; font-weight:700; border-radius:999px; padding:.3rem .8rem; }
.panel-title { font-weight:800; font-size:1.05rem; color:#0B4F6C; margin-bottom:.3rem; }
.c-wrap { position:relative; }
.c-wrap .badge { position:absolute; top:.6rem; left:.6rem; background:rgba(255,255,255,.93); box-shadow:0 2px 8px rgba(0,40,70,.18); }
.c-img { height:170px; border-radius:14px; background-size:cover; background-position:center; }
.c-img.big { height:260px; }
.c-img.ph { display:flex; align-items:center; justify-content:center; }
.c-img.ph span { font-size:3.4rem; filter:drop-shadow(0 4px 10px rgba(0,0,0,.25)); }
label[data-testid="stWidgetLabel"] p { font-weight:700; font-size:.85rem; color:#35566A; }
[data-baseweb="input"], [data-baseweb="select"] > div { border-radius:12px !important; background:#F7FBFC !important; border-color:#CFE3EA !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within { border-color:#0FA3B1 !important; box-shadow:0 0 0 3px rgba(15,163,177,.18) !important; }
[data-testid="stSlider"] [role="slider"] { background:#0FA3B1 !important; box-shadow:0 0 0 4px rgba(15,163,177,.2) !important; }
[data-testid="stButtonGroup"] button { border-radius:999px !important; font-weight:700 !important; }
[data-testid="stButtonGroup"] button[kind="pillsActive"] { background:#0B4F6C !important; color:#fff !important; border-color:#0B4F6C !important; }
.stButton > button, .stLinkButton > a, .stDownloadButton > button { transition:transform .15s, box-shadow .15s; }
.stButton > button:hover, .stLinkButton > a:hover, .stDownloadButton > button:hover { transform:translateY(-1px); box-shadow:0 6px 14px rgba(11,79,108,.16); border-color:#0FA3B1 !important; }
[data-testid="stVerticalBlockBorderWrapper"] .stButton > button, [data-testid="stVerticalBlockBorderWrapper"] .stLinkButton > a { font-size:.82rem; padding:.3rem .5rem; min-height:2.3rem; }
@media (prefers-reduced-motion: reduce) { .hero, .hero::before, .hero::after, .slide { animation:none; } .slide:first-child { opacity:1; } }

/* Tombol Chatbot mengambang di pojok kanan bawah */
[data-testid="stPopover"] {
  position: fixed !important;
  top: 56px !important;
  bottom: auto !important;
  right: 24px !important;
  left: auto !important;
  width: fit-content !important;
  max-width: fit-content !important;
  z-index: 9999 !important;
}

@keyframes chatPulse {
  0%   { box-shadow: 0 6px 20px rgba(255, 122, 89, 0.45), 0 0 0 0 rgba(255, 122, 89, 0.55); }
  70%  { box-shadow: 0 6px 20px rgba(255, 122, 89, 0.45), 0 0 0 12px rgba(255, 122, 89, 0); }
  100% { box-shadow: 0 6px 20px rgba(255, 122, 89, 0.45), 0 0 0 0 rgba(255, 122, 89, 0); }
}

[data-testid="stPopover"] button {
  width: auto !important;
  min-width: unset !important;
  background: linear-gradient(135deg, #FF9A6B, #FF5E62) !important;
  color: #fff !important;
  border: 2px solid rgba(255, 255, 255, 0.85) !important;
  border-radius: 999px !important;
  padding: 0.7rem 1.35rem !important;
  animation: chatPulse 2.4s infinite !important;
  transition: transform 0.2s ease !important;
}

[data-testid="stPopover"] > button:hover {
  transform: translateY(-3px) scale(1.03) !important;
}
[data-testid="stPopover"] > button p {
  color: #fff !important;
  font-weight: 700 !important;
}

</style>
"""
# ============================== DATA ==============================
def categorize(name: str) -> str:
    low = name.lower()
    for cat, kws in CATS.items():
        if any(k in low for k in kws):
            return cat
    return "Lainnya"


def parse_rating(raw: object) -> Tuple[Optional[float], Optional[int]]:
    """'4.2 (5506)', '4,5 (1,292)', '4,3 (5,6 rb)' -> (rating, jumlah_ulasan)."""
    if pd.isna(raw):
        return None, None
    head, _, tail = str(raw).strip().partition("(")
    m = re.search(r"\d+(?:\.\d+)?", head.replace(",", "."))
    rating = float(m.group()) if m else None
    if rating is not None and 10 <= rating <= 50:
        rating = round(rating / 10, 2)
    if rating is not None and not 0 <= rating <= 5:
        rating = None
    reviews, tl = None, tail.lower()
    if tl:
        if "rb" in tl or "k" in tl:
            m2 = re.search(r"\d+(?:[.,]\d+)?", tl)
            if m2:
                reviews = int(round(float(m2.group().replace(",", ".")) * 1000))
        else:
            digits = re.sub(r"\D", "", tl)
            reviews = int(digits) if digits else None
    return rating, reviews


def find_dataset() -> Optional[Path]:
    base = Path(__file__).resolve().parent
    for name in ("data_rating.xlsx", "data rating.xlsx"):
        for folder in (base, Path(".")):
            if (folder / name).exists():
                return folder / name
    return None


@st.cache_data(show_spinner=False)
def load_data(path: str) -> Tuple[pd.DataFrame, int]:
    p = Path(path)
    preview = pd.read_excel(p, header=None, nrows=10, engine="openpyxl")
    header = 0
    for i, row in preview.iterrows():
        if "tempat" in " ".join(str(v).lower() for v in row.dropna()):
            header = int(i)
            break
    raw = pd.read_excel(p, header=header, engine="openpyxl")
    raw.columns = [re.sub(r"\s+", " ", str(c)).strip().lower() for c in raw.columns]
    cmap = {}
    for c in raw.columns:
        if c.startswith("no"):
            cmap[c] = "no"
        elif "kota" in c or "daerah" in c or "kabupaten" in c:
            cmap[c] = "kabupaten_kota"
        elif "tempat" in c or "wisata" in c:
            cmap[c] = "tempat"
        elif "foto" in c or "gambar" in c:
            cmap[c] = "foto"
        elif "rating" in c:
            cmap[c] = "rating_mentah"
    df = raw.rename(columns=cmap)
    need = ["no", "kabupaten_kota", "tempat", "rating_mentah"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom {missing} tidak ditemukan. Kolom terbaca: {list(df.columns)}")
    df = df[need + (["foto"] if "foto" in df.columns else [])].dropna(subset=["kabupaten_kota", "tempat"]).copy()
    if "foto" not in df.columns:
        df["foto"] = ""
    df["foto"] = df["foto"].fillna("").astype(str).str.strip()
    for c in ("kabupaten_kota", "tempat"):
        df[c] = df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    parsed = df["rating_mentah"].apply(parse_rating)
    df["rating"] = parsed.apply(lambda x: x[0])
    df["jumlah_ulasan"] = parsed.apply(lambda x: x[1])
    df = df.dropna(subset=["rating"]).copy()
    df["rating"] = df["rating"].astype(float)
    df["jumlah_ulasan"] = df["jumlah_ulasan"].fillna(0).astype(int)
    df["no"] = pd.to_numeric(df["no"], errors="coerce").fillna(0).astype(int)
    df["kategori"] = df["tempat"].apply(categorize)
    df["valid_artikel"] = df["rating_mentah"].astype(str).str.contains(r"\)")
    df["latitude"] = df["kabupaten_kota"].map(lambda k: CENTROIDS.get(k, (None, None))[0])
    df["longitude"] = df["kabupaten_kota"].map(lambda k: CENTROIDS.get(k, (None, None))[1])
    return df.reset_index(drop=True), len(raw)


# ============================== FOTO WISATA ==============================
def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 4 and t not in GENERIC}


def parse_wiki(data: dict, name: str) -> Optional[str]:
    """Ambil thumbnail halaman Wikipedia yang judulnya memuat kata khas dari nama tempat."""
    need = _tokens(name)
    for pg in ((data.get("query") or {}).get("pages") or {}).values():
        src = (pg.get("thumbnail") or {}).get("source")
        if src and need & _tokens(pg.get("title", "")):
            return src
    return None


def _get_json(url: str, headers: Optional[dict] = None, timeout: int = 4) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "WeekendFinderLampung/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_commons(data: dict, name: str) -> Optional[str]:
    need = _tokens(name)
    for pg in ((data.get("query") or {}).get("pages") or {}).values():
        info = (pg.get("imageinfo") or [{}])[0]
        url, title = info.get("thumburl") or info.get("url"), pg.get("title", "")
        if url and need & _tokens(title) and re.search(r"\.(jpe?g|png|webp)$", title.lower()):
            return url
    return None


def parse_brave(data: dict) -> Optional[str]:
    for it in data.get("results") or []:
        src = (it.get("thumbnail") or {}).get("src") or (it.get("properties") or {}).get("url")
        if src:
            return src
    return None

def _post_json(url: str, payload: dict, headers: dict, timeout: int = 6) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "WeekendFinderLampung/1.0", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_serper(data: dict) -> Optional[str]:
    for it in data.get("images") or []:
        src = it.get("imageUrl") or it.get("thumbnailUrl")
        if src:
            return src
    return None

def fetch_photo(name: str, region: str, brave_key: Optional[str], serper_key: Optional[str] = None) -> Optional[str]:
    """Urutan: Serper Google Images -> Brave -> Wikipedia -> Wikimedia Commons."""
    wp = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": f"{name} {region} Lampung", "gsrnamespace": 0,
        "gsrlimit": 3, "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 960, "format": "json"})
    cm = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": f"{name} Lampung", "gsrnamespace": 6, "gsrlimit": 5,
        "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 960, "format": "json"})
    steps = []
    if serper_key:
        steps.append(lambda: parse_serper(_post_json(
            "https://google.serper.dev/images",
            {"q": f"{name} {region} Lampung", "gl": "id", "hl": "id", "num": 3},
            {"X-API-KEY": serper_key},
        )))
    if brave_key:
        bq = urllib.parse.urlencode({"q": f"{name} {region} Lampung", "count": 3, "safesearch": "strict"})
        steps.append(lambda: parse_brave(_get_json("https://api.search.brave.com/res/v1/images/search?" + bq,
                                                   {"X-Subscription-Token": brave_key, "Accept": "application/json"})))
    steps.append(lambda: parse_wiki(_get_json("https://id.wikipedia.org/w/api.php?" + wp), name))
    steps.append(lambda: parse_commons(_get_json("https://commons.wikimedia.org/w/api.php?" + cm), name))
    for step in steps:
        try:
            url = step()
        except Exception:
            url = None
        if url:
            return url
    return None

@st.cache_resource
def photo_store() -> dict:
    return {}


def _norm_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@st.cache_resource
def local_photo_index() -> dict:
    """Peta nama_normalisasi -> Path file gambar di folder assets/wisata."""
    folder = Path("assets/wisata")
    if not folder.exists():
        return {}
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return {
        _norm_name(p.stem): p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    }


def _find_local_photo(name: str) -> Optional[str]:
    idx = local_photo_index()
    if not idx:
        return None
    key = _norm_name(name)
    path = idx.get(key)
    if path is None:
        # Cadangan: cocokkan jika nama file memuat kata kunci utama nama tempat
        tokens = _tokens(name)
        for k, p in idx.items():
            if tokens and all(t in k for t in tokens):
                path = p
                break
    if path is None:
        return None
    mime = "image/png" if path.suffix.lower() == ".png" else ("image/webp" if path.suffix.lower() == ".webp" else "image/jpeg")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def get_photos(items: list) -> dict:
    """Urutan prioritas: Excel -> folder lokal assets/wisata -> pencarian online."""
    store = photo_store()
    local_hits = {}
    todo = []
    for n, r, f in items:
        if f:
            continue
        if (n, r) in store:
            continue
        local_uri = _find_local_photo(n)
        if local_uri:
            local_hits[(n, r)] = local_uri
            store[(n, r)] = local_uri
        else:
            todo.append((n, r))

    if todo:
        try:
            brave_key = st.secrets.get("BRAVE_API_KEY") or os.environ.get("BRAVE_API_KEY")
        except Exception:
            brave_key = os.environ.get("BRAVE_API_KEY")
        try:
            serper_key = st.secrets.get("SERPER_API_KEY") or os.environ.get("SERPER_API_KEY")
        except Exception:
            serper_key = os.environ.get("SERPER_API_KEY")
        with ThreadPoolExecutor(max_workers=4) as ex:
            for key, url in zip(todo, ex.map(lambda x: fetch_photo(x[0], x[1], brave_key, serper_key), todo)):
                store[key] = url

    return {(n, r): (f or local_hits.get((n, r)) or store.get((n, r))) for n, r, f in items}

def safe_url(u: str) -> str:
    return html.escape(u.replace("'", "%27").replace('"', "%22"))


def img_html(url: Optional[str], kategori: str, name: str, big: bool = False) -> str:
    cls = "c-img big" if big else "c-img"
    if url:
        return f'<div class="{cls}" role="img" aria-label="{html.escape(name)}" style="background-image:url(\'{safe_url(url)}\')"></div>'
    return f'<div class="{cls} ph" style="background:{CAT_GRADS.get(kategori, CAT_GRADS["Lainnya"])}"><span>{CAT_ICONS.get(kategori, "📍")}</span></div>'


def maps_url(name: str, region: str) -> str:
    return "https://www.google.com/maps/search/?api=1&query=" + urllib.parse.quote(f"{name} {region} Lampung")


@st.dialog("Detail wisata")
def show_detail(r: dict, url: Optional[str]) -> None:
    st.markdown(img_html(url, r["kategori"], r["tempat"], big=True), unsafe_allow_html=True)
    st.subheader(r["tempat"])
    st.write(f"📍 {r['kabupaten_kota']}, Lampung • {r['kategori']}")
    a, b = st.columns(2)
    a.metric("Rating", f"{r['rating']:.1f} ★")
    b.metric("Jumlah ulasan", f"{r['jumlah_ulasan']:,}")
    st.link_button("Buka di Google Maps", maps_url(r["tempat"], r["kabupaten_kota"]), icon=":material/map:", width="stretch")


# ============================== GRAFIK ==============================
def style_fig(fig, title: str, height: int = 470):
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#0F2A3A")), height=height,
        paper_bgcolor="#FFFFFF", plot_bgcolor="#F7FBFC", font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F2A3A"),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def scatter_chart(df: pd.DataFrame, log_y: bool):
    fig = px.scatter(
        df, x="rating", y="jumlah_ulasan", color="kabupaten_kota", hover_name="tempat",
        hover_data={"kategori": True, "rating": ":.1f", "jumlah_ulasan": ":,"}, log_y=log_y,
        color_discrete_sequence=COLORS,
        labels={"rating": "Rating", "jumlah_ulasan": "Jumlah ulasan", "kabupaten_kota": "Kabupaten/Kota"},
    )
    fig.update_traces(marker=dict(size=10, opacity=0.8, line=dict(width=1, color="white")))
    return style_fig(fig, "Rating vs jumlah ulasan", 500)


def bar_chart(df: pd.DataFrame, metric: str):
    agg = df.groupby("kabupaten_kota", as_index=False).agg(
        jumlah_wisata=("tempat", "count"), rata_rata_rating=("rating", "mean"), total_ulasan=("jumlah_ulasan", "sum"))
    agg["rata_rata_rating"] = agg["rata_rata_rating"].round(2)
    y = "rata_rata_rating" if metric == "Rata-rata rating" else "jumlah_wisata"
    agg = agg.sort_values(y, ascending=False)
    fig = px.bar(agg, x="kabupaten_kota", y=y, color=y, text=y, color_continuous_scale=["#BFE9EE", "#0FA3B1", "#0B4F6C"],
                 hover_data={"jumlah_wisata": ":,", "total_ulasan": ":,"},
                 labels={"kabupaten_kota": "Kabupaten/Kota", "rata_rata_rating": "Rata-rata rating", "jumlah_wisata": "Jumlah wisata"})
    fig.update_traces(textposition="outside")
    fig.update_xaxes(tickangle=-30)
    if y == "rata_rata_rating":
        fig.update_yaxes(range=[0, 5.4])
    return style_fig(fig, f"{metric} per kabupaten/kota")


def map_chart(df: pd.DataFrame):
    m = df.dropna(subset=["latitude"]).groupby(["kabupaten_kota", "latitude", "longitude"], as_index=False).agg(
        rata_rata_rating=("rating", "mean"), total_ulasan=("jumlah_ulasan", "sum"), jumlah_wisata=("tempat", "count"))
    m["rata_rata_rating"] = m["rata_rata_rating"].round(2)
    m["ukuran"] = m["total_ulasan"].clip(lower=1)
    fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"
    fig = fn(m, lat="latitude", lon="longitude", color="rata_rata_rating", size="ukuran", size_max=44,
             hover_name="kabupaten_kota",
             hover_data={"latitude": False, "longitude": False, "ukuran": False, "rata_rata_rating": ":.2f",
                         "total_ulasan": ":,", "jumlah_wisata": ":,"},
             color_continuous_scale=["#5B8DEF", "#F7B538", "#FF7A59"], zoom=7.4,
             center={"lat": -4.95, "lon": 104.95}, **{style_key: "open-street-map"})
    return style_fig(fig, "Peta tematik (warna: rata-rata rating, ukuran: total ulasan)", 540)


# ============================== ANALISIS K-MEANS (JURNAL) ==============================
def idn(n) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def region_aggregate(df: pd.DataFrame, exact: bool) -> pd.DataFrame:
    """Agregasi per kabupaten/kota seperti Tabel 5 jurnal (3 baris format tidak lengkap dikeluarkan)."""
    valid = df[df["valid_artikel"]].copy()
    if exact:
        valid.loc[valid["no"] == 641, "rating"] = 1.0  # jurnal membaca '41 (80)' sebagai rating 1,0
    agg = valid.groupby("kabupaten_kota", as_index=False).agg(
        total_ulasan=("jumlah_ulasan", "sum"), rata_rating=("rating", "mean"))
    agg.insert(1, "objek_wisata", agg["kabupaten_kota"].map(df.groupby("kabupaten_kota").size()))
    return agg


def _scaled(agg: pd.DataFrame):
    return StandardScaler().fit_transform(agg[["total_ulasan", "rata_rating"]])


@st.cache_data(show_spinner=False)
def evaluate_k(agg: pd.DataFrame) -> pd.DataFrame:
    X, rows = _scaled(agg), []
    for k in range(2, 7):
        m = KMeans(k, init="k-means++", n_init=20, random_state=42).fit(X)
        rows.append({"K": k, "WCSS": m.inertia_, "Silhouette": silhouette_score(X, m.labels_),
                     "DBI": davies_bouldin_score(X, m.labels_)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def run_kmeans(agg: pd.DataFrame, k: int):
    labels = KMeans(k, init="k-means++", n_init=20, random_state=42).fit_predict(_scaled(agg))
    out = agg.copy()
    out["_c"] = labels
    cent = out.groupby("_c")[["total_ulasan", "rata_rating"]].mean()
    if k == 3:  # urutan seperti jurnal: 1 sedang, 2 ulasan rendah-rating tinggi, 3 sangat tinggi
        hi = cent["total_ulasan"].idxmax()
        hr = cent.drop(hi)["rata_rating"].idxmax()
        order = [[c for c in cent.index if c not in (hi, hr)][0], hr, hi]
    else:
        order = list(cent["total_ulasan"].sort_values().index)
    remap = {old: i + 1 for i, old in enumerate(order)}
    out["klaster"] = out["_c"].map(remap)
    cent.index = cent.index.map(remap)
    return out.drop(columns="_c"), cent.sort_index()


def cluster_label(k: int, c: int) -> str:
    return f"Klaster {c} - {CL_NAMES_K3[c]}" if k == 3 else f"Klaster {c}"


def trips_text() -> str:
    rows = ", ".join(f"{y}: {idn(v)}" for y, v in OFFICIAL_TRIPS.items())
    return ("Perjalanan wisatawan nusantara ke Lampung (data resmi Satu Data Lampung, dikutip jurnal): " + rows +
            ". Bandar Lampung 2024: 3.672.889 perjalanan. Jumlah ulasan online BUKAN jumlah kunjungan sebenarnya.")


def km_text(df: pd.DataFrame, regs: Optional[list] = None) -> str:
    if not HAS_SK:
        return "Analisis K-Means butuh paket scikit-learn. Tambahkan `scikit-learn` ke requirements.txt."
    agg = region_aggregate(df, True)
    ev, (res, cent) = evaluate_k(agg), run_kmeans(agg, 3)
    out = []
    for r in regs or []:
        row = res[res["kabupaten_kota"] == r]
        if not row.empty:
            c = int(row["klaster"].iloc[0])
            out.append(f"**{r}** masuk **Klaster {c} ({CL_NAMES_K3[c]})**: {idn(row['total_ulasan'].iloc[0])} ulasan, rata-rata rating {row['rata_rating'].iloc[0]:.3f}.")
    out.append("Hasil K-Means (K=3, StandardScaler, 15 kabupaten/kota):")
    for c in (3, 2, 1):
        names = ", ".join(res[res["klaster"] == c].sort_values("total_ulasan", ascending=False)["kabupaten_kota"])
        out.append(f"- **Klaster {c} ({CL_NAMES_K3[c]})**: {names}")
    s2, s3 = (ev.loc[ev["K"] == k, "Silhouette"].iloc[0] for k in (2, 3))
    out.append(f"Silhouette Score: K=2 → {s2:.3f}, K=3 → {s3:.3f}. K=3 dipilih agar segmentasi lebih rinci, walau K=2 skornya lebih tinggi.")
    return "\n\n".join(out) if regs else "\n".join(out)


def km_eval_charts(ev: pd.DataFrame, k: int) -> list:
    figs = []
    for col, title in (("WCSS", "Elbow Method (WCSS)"), ("Silhouette", "Silhouette Score"), ("DBI", "Davies-Bouldin Index")):
        fig = px.line(ev, x="K", y=col, markers=True, text=col)
        fig.update_traces(texttemplate="%{text:.3f}", textposition="top center", line_color="#0B4F6C", marker_size=9)
        fig.add_vline(x=k, line_dash="dot", line_color="#FF7A59")
        fig.update_xaxes(dtick=1, title="Jumlah klaster (K)")
        figs.append(style_fig(fig, title, 330))
    return figs


def km_scatter(res: pd.DataFrame, cent: pd.DataFrame, k: int):
    cmap = {cluster_label(k, c): CL_COLORS[c - 1] for c in res["klaster"].unique()}
    fig = px.scatter(res, x="total_ulasan", y="rata_rating", color="label", text="kabupaten_kota", color_discrete_map=cmap,
                     hover_data={"objek_wisata": True, "total_ulasan": ":,", "rata_rating": ":.3f", "label": False},
                     labels={"total_ulasan": "Total ulasan", "rata_rating": "Rata-rata rating", "label": "Klaster"})
    fig.update_traces(textposition="top center", marker=dict(size=13, line=dict(width=1, color="white")))
    fig.add_scatter(x=cent["total_ulasan"], y=cent["rata_rating"], mode="markers", name="Centroid (X)",
                    marker=dict(symbol="x", size=16, color="#111", line=dict(width=2, color="white")))
    fig.update_xaxes(range=[-35000, float(res["total_ulasan"].max()) * 1.2])
    return style_fig(fig, "Scatter plot hasil K-Means (tanda X = centroid)", 480)


def km_bars(res: pd.DataFrame, k: int):
    cmap = {cluster_label(k, c): CL_COLORS[c - 1] for c in res["klaster"].unique()}
    d = res.sort_values("total_ulasan", ascending=False)
    fig = px.bar(d, x="kabupaten_kota", y="total_ulasan", color="label", color_discrete_map=cmap,
                 labels={"kabupaten_kota": "Kabupaten/Kota", "total_ulasan": "Total ulasan", "label": "Klaster"})
    fig.update_xaxes(tickangle=-40)
    return style_fig(fig, "Total ulasan per kabupaten/kota berdasarkan klaster", 430)


def km_dist(res: pd.DataFrame, k: int):
    cnt = res.groupby("klaster", as_index=False).size().rename(columns={"size": "jumlah"})
    cnt["label"] = cnt["klaster"].map(lambda c: f"Klaster {c}")
    fig = px.bar(cnt, x="label", y="jumlah", text="jumlah", color="label",
                 color_discrete_sequence=[CL_COLORS[c - 1] for c in cnt["klaster"]],
                 labels={"label": "", "jumlah": "Jumlah kabupaten/kota"})
    fig.update_layout(showlegend=False)
    return style_fig(fig, "Distribusi anggota klaster", 480)


def km_map(res: pd.DataFrame, k: int):
    d = res.copy()
    d["lat"] = d["kabupaten_kota"].map(lambda x: CENTROIDS[x][0])
    d["lon"] = d["kabupaten_kota"].map(lambda x: CENTROIDS[x][1])
    cmap = {cluster_label(k, c): CL_COLORS[c - 1] for c in d["klaster"].unique()}
    fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style_key = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"
    fig = fn(d, lat="lat", lon="lon", color="label", size="total_ulasan", size_max=50, hover_name="kabupaten_kota",
             hover_data={"lat": False, "lon": False, "label": False, "total_ulasan": ":,", "rata_rating": ":.3f", "objek_wisata": True},
             color_discrete_map=cmap, zoom=7.4, center={"lat": -4.95, "lon": 104.95}, **{style_key: "open-street-map"})
    return style_fig(fig, "Peta tematik klaster (warna: klaster, ukuran: total ulasan)", 540)


def trips_chart():
    d = pd.DataFrame({"Tahun": list(OFFICIAL_TRIPS), "Perjalanan": list(OFFICIAL_TRIPS.values())})
    fig = px.bar(d, x="Tahun", y="Perjalanan", text="Perjalanan", color_discrete_sequence=["#0FA3B1"])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, 21_000_000])
    return style_fig(fig, "Perjalanan wisatawan nusantara ke Lampung (data resmi)", 400)


# ============================== CHATBOT ==============================
def detect_regions(q: str, avail: list) -> list:
    out = []
    for a in sorted(ALIASES, key=len, reverse=True):
        c = ALIASES[a]
        if c in avail and c not in out and re.search(rf"\b{re.escape(a)}\b", q):
            out.append(c)
    return out


def fmt(sub: pd.DataFrame, n: int = 5) -> str:
    return "\n".join(f"- **{r.tempat}** ({r.kabupaten_kota}): ⭐ **{r.rating:.1f}** ({r.jumlah_ulasan:,} ulasan)"
                     for r in sub.head(n).itertuples())


def answer_pandas(query: str, df: pd.DataFrame) -> str:
    q = query.lower()
    regs = detect_regions(q, df["kabupaten_kota"].unique().tolist())
    cat = next((c for c, kws in CATS.items() if any(k in q for k in kws)), None)
    if any(k in q for k in ("klaster", "cluster", "k-means", "kmeans", "silhouette", "elbow", "centroid", "dbi", "jurnal", "artikel")):
        return km_text(df, regs)
    if any(k in q for k in ("wisatawan", "kunjungan", "perjalanan")):
        return trips_text()
    w, scope = df, "seluruh Lampung"
    if regs:
        w, scope = w[w["kabupaten_kota"].isin(regs)], ", ".join(regs)
    if cat and not w[w["kategori"] == cat].empty:
        w, scope = w[w["kategori"] == cat], f"kategori {cat} di {scope}"
    if w.empty:
        return "Maaf, tidak ada data yang cocok dengan pertanyaan itu."

    if any(k in q for k in ("per kabupaten", "tiap kabupaten", "setiap kabupaten", "per kota", "masing-masing")):
        g = df.groupby("kabupaten_kota").agg(n=("tempat", "count"), r=("rating", "mean")).sort_values("n", ascending=False)
        lines = [f"{i}. **{k}**: {int(v.n)} wisata (rata-rata ⭐ {v.r:.2f})" for i, (k, v) in enumerate(g.iterrows(), 1)]
        return f"Total **{len(df):,}** destinasi di **{len(g)}** kabupaten/kota:\n\n" + "\n".join(lines)
    if "rata" in q:
        return f"Rata-rata rating **{scope}**: ⭐ **{w['rating'].mean():.2f}** dari **{len(w):,}** destinasi."
    if any(k in q for k in ("berapa", "jumlah", "banyak wisata")):
        return f"Ada **{len(w):,}** destinasi di **{scope}**, rata-rata rating ⭐ **{w['rating'].mean():.2f}**."
    if any(k in q for k in ("ulasan terbanyak", "populer", "paling ramai", "terbanyak")):
        return f"Ulasan terbanyak di **{scope}**:\n\n" + fmt(w.sort_values(["jumlah_ulasan", "rating"], ascending=False))
    if any(k in q for k in ("terendah", "terburuk", "paling rendah")):
        return f"Rating terendah di **{scope}**:\n\n" + fmt(w.sort_values(["rating", "jumlah_ulasan"], ascending=[True, False]))
    if any(k in q for k in ("tertinggi", "terbaik", "rekomen", "bagus", "favorit", "top")):
        pop = w[w["jumlah_ulasan"] >= 100].sort_values(["rating", "jumlah_ulasan"], ascending=False)
        base = pop if not pop.empty else w.sort_values(["rating", "jumlah_ulasan"], ascending=False)
        note = "(minimal 100 ulasan)" if not pop.empty else ""
        return f"Rekomendasi rating tertinggi di **{scope}** {note}:\n\n" + fmt(base)
    stop = {"wisata", "tempat", "lampung", "rating", "dimana", "berapa", "yang", "untuk"}
    tokens = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) >= 4 and t not in stop]
    if tokens:
        hit = w[w["tempat"].str.lower().str.contains("|".join(map(re.escape, tokens)), na=False)]
        if not hit.empty:
            return f"Ditemukan **{len(hit)}** tempat yang cocok:\n\n" + fmt(hit.sort_values("jumlah_ulasan", ascending=False))
    if regs or cat:
        return f"**{scope}**: {len(w):,} destinasi, rata-rata ⭐ {w['rating'].mean():.2f}.\n\n" + fmt(w.sort_values(["rating", "jumlah_ulasan"], ascending=False))
    return ("Halo! Coba tanyakan:\n- *Wisata rating tertinggi di Pesawaran?*\n- *Berapa jumlah wisata per kabupaten?*\n"
            "- *Pantai paling banyak ulasan di Lampung Selatan*\n- *Rekomendasi air terjun terbaik*")
def get_gemini_key() -> Optional[str]:
    try:
        return st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


def answer_gemini(prompt: str, df: pd.DataFrame, key: str) -> Optional[str]:
    if not key:
        return None

    # 1. Cari baris data yang cocok dengan kata kunci pertanyaan user
    stop = {"wisata", "tempat", "lampung", "rating", "dimana", "berapa", "yang", "untuk", "apa", "ada", "rekomendasi", "paling"}
    tokens = [t for t in re.findall(r"[a-z0-9]+", prompt.lower()) if len(t) >= 3 and t not in stop]

    matched_txt = "Tidak ada kecocokan langsung di dataset."
    if tokens:
        pola = "|".join(map(re.escape, tokens))
        mask = (
            df["tempat"].str.lower().str.contains(pola, na=False)
            | df["kabupaten_kota"].str.lower().str.contains(pola, na=False)
            | df["kategori"].str.lower().str.contains(pola, na=False)
        )
        hit = df[mask].sort_values(["jumlah_ulasan", "rating"], ascending=False).head(15)
        if not hit.empty:
            matched_txt = "; ".join(
                f"{r.tempat} ({r.kabupaten_kota}, {r.kategori}, {r.rating:.1f}★, {r.jumlah_ulasan:,} ulasan)"
                for r in hit.itertuples()
            )

    # 2. Ringkasan per kabupaten/kota + destinasi terpopuler
    rekap_kab = "; ".join(
        f"{k}: {int(v.n)} wisata ({v.r:.2f}★)"
        for k, v in df.groupby("kabupaten_kota").agg(n=("tempat", "count"), r=("rating", "mean")).sort_values("n", ascending=False).iterrows()
    )
    top_places = ", ".join(
        f"{r.tempat} ({r.kabupaten_kota}, {r.rating:.1f}★, {r.jumlah_ulasan:,} ulasan)"
        for r in df.sort_values(["jumlah_ulasan", "rating"], ascending=False).head(8).itertuples()
    )

    sys_ctx = (
        f"Kamu asisten cerdas dashboard WisataFinder Lampung. Jawab singkat dan jelas dalam bahasa Indonesia "
        f"berdasarkan data berikut:\n"
        f"- Total dataset: {len(df):,} destinasi di {df['kabupaten_kota'].nunique()} kabupaten/kota, rata-rata rating {df['rating'].mean():.2f}.\n"
        f"- Data yang cocok dengan pertanyaan: {matched_txt}\n"
        f"- Destinasi terpopuler: {top_places}.\n"
        f"- Sebaran per kabupaten/kota: {rekap_kab}.\n"
        f"- Klaster K-Means (K=3): Klaster popularitas sangat tinggi = Bandar Lampung; "
        f"ulasan rendah rating tinggi = Lampung Barat & Pesisir Barat; lainnya popularitas sedang.\n\n"
        f"Utamakan menjawab dari 'Data yang cocok dengan pertanyaan' jika tersedia. "
        f"Pertanyaan pengguna: {prompt}"
    )

    for model in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"):
        try:
            res = _post_json(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"contents": [{"parts": [{"text": sys_ctx}]}]},
                {"x-goog-api-key": key},
                timeout=12,
            )
            parts = (((res.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text
        except Exception:
            continue
    return None
def get_api_key(manual: str) -> Optional[str]:
    if manual.strip():
        return manual.strip()
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.environ.get("ANTHROPIC_API_KEY")


def answer_claude(query: str, df: pd.DataFrame, key: str) -> Optional[str]:
    regs = detect_regions(query.lower(), df["kabupaten_kota"].unique().tolist())
    ctx = df[df["kabupaten_kota"].isin(regs)] if regs else df
    cols = ["kabupaten_kota", "tempat", "rating", "jumlah_ulasan"]
    summary = df.groupby("kabupaten_kota").agg(jumlah=("tempat", "count"), rating=("rating", "mean")).round(2).to_string()
    body = (f"Total: {len(df)} destinasi\n{summary}\n\nRating tertinggi:\n"
            f"{ctx.sort_values(['rating', 'jumlah_ulasan'], ascending=False).head(15)[cols].to_string(index=False)}\n\n"
            f"Ulasan terbanyak:\n{ctx.sort_values('jumlah_ulasan', ascending=False).head(15)[cols].to_string(index=False)}\n\n"
            f"Hasil analisis jurnal:\n{km_text(df, regs)}\n\n{trips_text()}\n\nPertanyaan: {query}")
    payload = json.dumps({
        "model": CLAUDE_MODEL, "max_tokens": 600,
        "system": "Kamu asisten wisata Lampung. Jawab singkat dalam Bahasa Indonesia, HANYA berdasarkan data dan hasil analisis yang diberikan. Ingatkan bahwa jumlah ulasan bukan jumlah kunjungan.",
        "messages": [{"role": "user", "content": body}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=payload, method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            blocks = json.loads(resp.read().decode("utf-8")).get("content", [])
            return "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip() or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


# ============================== KOMPONEN UI ==============================
def toggle_fav(idx: int) -> None:
    favs = st.session_state.favs
    favs.discard(idx) if idx in favs else favs.add(idx)


def reset_filters(lo: float, hi: float) -> None:
    st.session_state.q = ""
    st.session_state.regions = []
    st.session_state.cat = "Semua"
    st.session_state.sort = "Rating tertinggi"
    st.session_state.rr = (lo, hi)
    st.session_state.shown = 12


def render_cards(sub: pd.DataFrame, prefix: str) -> None:
    rows = list(sub.itertuples())
    with st.spinner("Memuat foto wisata…"):
        photos = get_photos([(r.tempat, r.kabupaten_kota, r.foto) for r in rows])
    for i in range(0, len(rows), 3):
        for col, r in zip(st.columns(3), rows[i:i + 3]):
            url = photos.get((r.tempat, r.kabupaten_kota))
            n = int(round(r.rating))
            saved = r.Index in st.session_state.favs
            with col, st.container(border=True):
                st.markdown(
                    f'<div class="c-wrap">{img_html(url, r.kategori, r.tempat)}'
                    f'<span class="badge">{CAT_ICONS.get(r.kategori, "📍")} {html.escape(r.kategori)}</span></div>'
                    f'<div class="c-title">{html.escape(r.tempat)}</div>'
                    f'<div class="c-sub">📍 {html.escape(r.kabupaten_kota)}</div>'
                    f'<div class="c-rate"><span class="stars">{"★" * n}{"☆" * (5 - n)}</span> <b>{r.rating:.1f}</b> '
                    f'<span class="c-sub">({r.jumlah_ulasan:,} ulasan)</span></div>', unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3)
                b1.button("Tersimpan" if saved else "Simpan", key=f"{prefix}_{r.Index}", on_click=toggle_fav, args=(r.Index,),
                          icon=":material/favorite:" if saved else ":material/favorite_border:", width="stretch")
                if b2.button("Detail", key=f"{prefix}_d{r.Index}", icon=":material/visibility:", width="stretch"):
                    show_detail(r._asdict(), url)
                b3.link_button("Maps", maps_url(r.tempat, r.kabupaten_kota), icon=":material/map:", width="stretch")

# ============================== APLIKASI ==============================
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    path = find_dataset()
    if path is None:
        st.error("File `data_rating.xlsx` tidak ditemukan. Letakkan di folder yang sama dengan `app.py`.")
        st.stop()
    df, raw_rows = load_data(str(path))
    lo, hi = float(df["rating"].min()), float(df["rating"].max())

    for k, v in {"q": "", "regions": [], "cat": "Semua", "sort": "Rating tertinggi", "rr": (lo, hi), "shown": 12}.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("favs", set())

    plist = list(df[df["jumlah_ulasan"] >= 100].sort_values(["rating", "jumlah_ulasan"], ascending=False).head(4).itertuples())
    with st.spinner("Menyiapkan foto…"):
        photos = get_photos([(r.tempat, r.kabupaten_kota, r.foto) for r in plist])

    # Masukkan daftar foto pilihan Anda di sini (bisa 1 foto atau beberapa foto)
    hero_files = [
        Path("assets/Air-Terjun-Way-Lalaan.webp"),
        Path("assets/Gunung-Tanggamus.jpeg"),
        Path("assets/Pulau-Pahawang-Kecil.webp"),
        Path("assets/Way-Kambas.webp"),
        # Path("assets/wisata/Labuhan-Jukung-Beach.jpg"),
        # Path("assets/wisata/Bendungan-Batu-Tagi.jpg"),
    ]
    hero_uris = []
    for hp in hero_files:
        if hp.exists():
            mime = "image/png" if hp.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(hp.read_bytes()).decode("ascii")
            label = hp.stem.replace("-", " ").replace("_", " ").title()
            hero_uris.append((f"url('data:{mime};base64,{b64}')", f"📸 {label} • Lampung"))

    slides = ""
    for i in range(4):
        sc = SCENES[i]
        if hero_uris:
            bg, cap = hero_uris[i % len(hero_uris)]
        else:
            bg, cap = sc[1], f"{sc[2]} {sc[0]} di Lampung"
        slides += f'<div class="slide" style="--i:{i};background-image:{SHADE},{bg}"><span class="cap">{cap}</span></div>'
    picks_html = "".join(
        f'<a class="pick" href="{safe_url(maps_url(r.tempat, r.kabupaten_kota))}" target="_blank" rel="noopener noreferrer">{html.escape(r.tempat)} <b>★ {r.rating:.1f}</b></a>'
        for r in plist
    )
    st.markdown(
        f'<div class="hero"><div class="slides">{slides}</div>'
        f'<span class="hero-badge">🏖️ {len(df):,} destinasi • {df["kabupaten_kota"].nunique()} kabupaten/kota</span>'
        '<h1>Rencanakan Akhir Pekan di Lampung dengan <span class="grad">Rating &amp; Ulasan Terpercaya</span></h1>'
        '<p>Cari pantai, pulau, air terjun, dan taman terbaik. Bandingkan rating, lihat peta, dan tanya asisten pintar dalam satu tempat.</p>'
        f'<div class="picks"><span class="pick">✨ Pilihan:</span>{picks_html}</div></div>', unsafe_allow_html=True)

    st.session_state.setdefault("tab", "find")
    feats = [
        ("find", "🏝️ Jelajahi Wisata", "Skor, ulasan, dan foto tiap tempat"),
        ("map", "🗺️ Peta & Grafik", "Sebaran lokasi dan diagram wisata"),
        ("km", "🔬 Analisis K-Means", "Klaster wisata per kabupaten/kota"),
        ("fav", "❤️ Favorit", "Daftar destinasi pilihan yang disimpan"),
        ("info", "📋 Informasi Dataset", "Ringkasan dan unduh data bersih (CSV)"),
    ]
    for col, (key, t, d) in zip(st.columns(5), feats):
        is_active = st.session_state.tab == key
        if col.button(f"**{t}**  \n{d}", key=f"nav_{key}", type="primary" if is_active else "secondary", width="stretch"):
            st.session_state.tab = key
            st.rerun()
    st.write("")

    with st.sidebar:
        logo_path = Path("assets/logo.png")
        logo_html = ""
        if logo_path.exists():
            b64_logo = base64.b64encode(logo_path.read_bytes()).decode("ascii")
            logo_html = (
                f'<img src="data:image/png;base64,{b64_logo}" '
                'style="width:42px;height:42px;object-fit:contain;border-radius:8px;flex-shrink:0;" alt="Logo">'
            )
        bg_path = Path("assets/background.jpg")
        if bg_path.exists():
            b64_bg = base64.b64encode(bg_path.read_bytes()).decode("ascii")
            st.markdown(
                f"""
                <style>
                section[data-testid="stSidebar"] {{
                    background-image:
                        linear-gradient(rgba(243, 249, 251, 0.35), rgba(243, 249, 251, 0.45)),
                        url("data:image/jpeg;base64,{b64_bg}");
                    background-size: cover;
                    background-position: center;
                }}
                </style>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding-right:2.2rem;padding-bottom:0.85rem;margin-bottom:0.85rem;border-bottom:1px solid #DCEBF1;">'
            '<div>'
            '<div class="brand" style="font-size:1.12rem;line-height:1.2;">🏖️ Wisata<span>Finder</span> Lampung</div>'
            '<div class="topnote" style="font-size:0.75rem;">Rating &amp; ulasan wisata sekitar Lampung</div>'
            '</div>'
            f'{logo_html}'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="panel-title">🔎 Temukan wisata akhir pekan</div>', unsafe_allow_html=True)
        st.text_input(
            "Nama tempat",
            key="q",
            placeholder="Contoh: Pahawang, Mutun, air terjun…",
            icon=":material/search:",
        )
        st.multiselect(
            "Kabupaten/Kota",
            sorted(df["kabupaten_kota"].unique()),
            key="regions",
            placeholder="Semua kabupaten/kota",
        )
        st.pills(
            "Kategori",
            ["Semua"] + list(CATS) + ["Lainnya"],
            key="cat",
            format_func=lambda c: f"{CAT_ICONS.get(c, '')} {c}",
        )
        st.slider("Rentang rating", lo, hi, step=0.1, key="rr")
        st.selectbox("Urutkan berdasarkan", list(SORTS), key="sort")
        st.button(
            "Reset filter",
            on_click=reset_filters,
            args=(lo, hi),
            icon=":material/restart_alt:",
            width="stretch",
        )
    f = df
    if st.session_state.regions:
        f = f[f["kabupaten_kota"].isin(st.session_state.regions)]
    f = f[f["rating"].between(*st.session_state.rr)]
    if st.session_state.q.strip():
        f = f[f["tempat"].str.contains(st.session_state.q.strip(), case=False, regex=False, na=False)]
    cat = st.session_state.cat or "Semua"
    if cat != "Semua":
        f = f[f["kategori"] == cat]
    col, asc = SORTS[st.session_state.sort]
    f = f.sort_values([col, "jumlah_ulasan"] if col != "jumlah_ulasan" else [col, "rating"], ascending=[asc, False])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Wisata ditemukan", f"{len(f):,}", border=True)
    k2.metric("Rata-rata rating", f"{f['rating'].mean():.2f}" if len(f) else "-", border=True)
    k3.metric("Total ulasan", f"{int(f['jumlah_ulasan'].sum()):,}", border=True)
    k4.metric("Kabupaten/kota", int(f["kabupaten_kota"].nunique()), border=True)
    

    if st.session_state.tab == "find":
        st.caption(f"Menampilkan {min(st.session_state.shown, len(f)):,} dari {len(f):,} hasil")
        if f.empty:
            st.info("Tidak ada hasil. Longgarkan filter atau klik Reset filter.")
        else:
            render_cards(f.head(st.session_state.shown), "c")
            if len(f) > st.session_state.shown:
                if st.button("Tampilkan lebih banyak", type="primary", icon=":material/expand_more:"):
                    st.session_state.shown += 12
                    st.rerun()

    elif st.session_state.tab == "map":
        if f.empty:
            st.info("Tidak ada data untuk ditampilkan. Ubah filter di atas.")
        else:
            st.plotly_chart(scatter_chart(f, st.toggle("Skala logaritmik sumbu ulasan", value=True)), width="stretch")
            metric = st.radio("Metrik diagram batang", ["Rata-rata rating", "Jumlah wisata"], horizontal=True)
            st.plotly_chart(bar_chart(f, metric), width="stretch")
            st.plotly_chart(map_chart(f), width="stretch")

    elif st.session_state.tab == "km":
        if not HAS_SK:
            st.warning("Tambahkan `scikit-learn` ke requirements.txt, lalu Reboot app, agar analisis K-Means aktif.")
        else:
            st.caption("Mengikuti jurnal: data digabung per kabupaten/kota (total ulasan dan rata-rata rating), "
                       "dinormalisasi StandardScaler, lalu K-Means (k-means++, n_init=20, random_state=42). Tidak terpengaruh filter di atas.")
            a1, a2 = st.columns([1, 2])
            k = a1.slider("Jumlah klaster (K)", 2, 6, 3)
            exact = a2.checkbox("Ikuti hitungan jurnal persis", value=True,
                                help="Jurnal membaca baris 'Bendungan Swadaya' (tertulis 41 (80)) sebagai rating 1,0. Matikan untuk memakai 4,1.")
            agg = region_aggregate(df, exact)
            ev = evaluate_k(agg)
            res, cent = run_kmeans(agg, k)
            res["label"] = res["klaster"].map(lambda c: cluster_label(k, c))
            n_valid = int(df["valid_artikel"].sum())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Data valid (dari {idn(len(df))})", idn(n_valid), border=True)
            m2.metric("Total ulasan", idn(agg["total_ulasan"].sum()), border=True)
            m3.metric("Rata-rata rating", f"{df.loc[df['valid_artikel'], 'rating'].mean():.2f}", border=True)
            m4.metric(f"Silhouette (K={k})", f"{ev.loc[ev['K'] == k, 'Silhouette'].iloc[0]:.3f}", border=True)

            st.subheader("1. Menentukan jumlah klaster")
            for col, fig in zip(st.columns(3), km_eval_charts(ev, k)):
                col.plotly_chart(fig, width="stretch")
            st.dataframe(ev.round(3), width="stretch", hide_index=True)
            st.caption("Garis putus-putus = K terpilih. Silhouette tertinggi ada di K=2, tetapi jurnal memilih K=3 agar segmentasi lebih rinci.")

            st.subheader("2. Hasil pengelompokan")
            g1, g2 = st.columns([1, 2])
            g1.plotly_chart(km_dist(res, k), width="stretch")
            g2.plotly_chart(km_scatter(res, cent, k), width="stretch")
            st.plotly_chart(km_bars(res, k), width="stretch")

            st.subheader("3. Peta tematik klaster")
            st.plotly_chart(km_map(res, k), width="stretch")
            st.caption("Titik berada di pusat tiap kabupaten/kota. Peta dengan batas wilayah resmi belum tersedia di dataset ini.")

            st.subheader("4. Tabel agregasi dan centroid")
            t1, t2 = st.columns([1.6, 1])
            t1.dataframe(res.sort_values("total_ulasan", ascending=False).rename(columns={
                "kabupaten_kota": "Kabupaten/Kota", "objek_wisata": "Objek wisata", "total_ulasan": "Total ulasan",
                "rata_rating": "Rata-rata rating", "klaster": "Klaster"})[["Kabupaten/Kota", "Objek wisata", "Total ulasan", "Rata-rata rating", "Klaster"]]
                .round({"Rata-rata rating": 3}), width="stretch", hide_index=True)
            t2.dataframe(cent.round(3).reset_index().rename(columns={"_c": "Klaster", "index": "Klaster", "total_ulasan": "Rata-rata total ulasan",
                                                                    "rata_rating": "Rata-rata rating"}), width="stretch", hide_index=True)
            for c in sorted(res["klaster"].unique(), reverse=True):
                names = ", ".join(res[res["klaster"] == c].sort_values("total_ulasan", ascending=False)["kabupaten_kota"])
                st.markdown(f"**{cluster_label(k, c)}**: {names}")

            st.subheader("5. Pembanding: perjalanan wisatawan nusantara")
            st.plotly_chart(trips_chart(), width="stretch")
            st.info("Jumlah ulasan online menggambarkan popularitas digital, bukan jumlah kunjungan sebenarnya. "
                    "Data resmi 2024 mencatat 17.875.613 perjalanan ke Lampung, dan Bandar Lampung tertinggi dengan 3.672.889 perjalanan (dikutip dari jurnal).")

    elif st.session_state.tab == "fav":
        fav_df = df.loc[sorted(st.session_state.favs)] if st.session_state.favs else df.iloc[0:0]
        if fav_df.empty:
            st.info("Belum ada favorit. Klik 🤍 Favorit pada kartu wisata untuk menyimpannya di sini.")
        else:
            st.caption(f"{len(fav_df)} tempat tersimpan")
            render_cards(fav_df, "f")

    elif st.session_state.tab == "info":
        scope = st.radio("Tampilkan untuk", ["Hasil filter", "Seluruh dataset"], horizontal=True)
        info = f if scope == "Hasil filter" else df
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah baris", f"{len(info):,}")
        m2.metric("Jumlah kolom", info.shape[1])
        m3.metric("Nilai kosong", int(info.isna().sum().sum()))
        m4.metric("Sumber file", path.name)
        st.caption(f"Dari {raw_rows:,} baris mentah, {len(df):,} baris valid dimuat. Koordinat per kabupaten ditambahkan otomatis.")
        l, r = st.columns([1, 1.2])
        l.subheader("Tipe data")
        l.dataframe(pd.DataFrame({"Kolom": info.columns, "Tipe": [str(t) for t in info.dtypes],
                                  "Non-null": [int(info[c].notna().sum()) for c in info.columns]}),
                    width="stretch", hide_index=True)
        r.subheader("Statistik deskriptif")
        if not info.empty:
            r.dataframe(info[["rating", "jumlah_ulasan"]].describe().round(2), width="stretch")
        show = ["no", "kabupaten_kota", "tempat", "kategori", "rating", "jumlah_ulasan"]
        st.subheader("Pratinjau tabel")
        st.dataframe(info[show], width="stretch", hide_index=True, height=360)
        st.download_button("Unduh CSV", info[show].to_csv(index=False).encode("utf-8-sig"),
                           "wisata_lampung_bersih.csv", "text/csv", icon=":material/download:")
    with st.popover("💬 Chatbot"):
        st.markdown("**💬 Chatbot Wisata Lampung**")
        key = get_gemini_key()

        # Kotak pertanyaan & tombol Kirim sekarang di atas
        with st.form("chatbot_form", clear_on_submit=True):
            c_in, c_btn = st.columns([4, 1])
            prompt = c_in.text_input("Tanya wisata", placeholder="Tulis pertanyaanmu…", label_visibility="collapsed")
            kirim = c_btn.form_submit_button("Kirim", type="primary", use_container_width=True)

        st.session_state.setdefault("chat", [{
            "role": "assistant",
            "content": f"Hai! Tanyakan apa saja soal **{len(df):,} destinasi wisata Lampung** 🌴",
        }])

        if kirim and prompt.strip():
            q_text = prompt.strip()
            st.session_state.chat.append({"role": "user", "content": q_text})
            reply = (answer_gemini(q_text, df, key) if key else None) or answer_pandas(q_text, df)
            st.session_state.chat.append({"role": "assistant", "content": reply})

        # Riwayat chat ditampilkan di bawah kotak pertanyaan
        with st.container(height=320):
            for m in st.session_state.chat:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
if __name__ == "__main__":
    main()
# assets
from pathlib import Path
import streamlit as st

folder_wisata = Path("assets/wisata")
ekstensi_valid = {".jpg", ".jpeg", ".png", ".webp"}

# rglob("*") otomatis mencari gambar hingga ke dalam subfolder (misal: foto/)
daftar_gambar = sorted(
    [p for p in folder_wisata.rglob("*") if p.suffix.lower() in ekstensi_valid]
)

if not daftar_gambar:
    st.warning("Belum ada file gambar di folder assets/wisata.")
else:
    kolom = st.columns(3)  # Bagi tampilan menjadi 3 kolom
    for idx, path_gambar in enumerate(daftar_gambar):
        with kolom[idx % 3]:
            st.image(
                str(path_gambar),
                caption=path_gambar.stem.replace("_", " ").title(),
                use_container_width=True,
            )
