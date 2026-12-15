import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import FinanceDataReader as fdr
from datetime import datetime, timedelta
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import os, io, html, requests
from llm_analyst import generate_rag_analyst_report
from backtest_engine import match_current_setup, run_stock_backtest
from setup_signals import current_setups, normalize_price_data, SETUP_NAMES, SIGNAL_VERSION
from accumulation_scanner import scan_smart_money_stocks, evaluate_stock_accumulation_df, filter_universe_candidates


# ==========================================
# 1. 페이지 설정 및 세션 관리 (상태 꼬임 무한루프 버그 패치)
# ==========================================
st.set_page_config(
    page_title="StockMap | 퀀트 차트 분석",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'target_query' not in st.session_state:
    st.session_state.target_query = None
if 'recent_searches' not in st.session_state:
    st.session_state.recent_searches = []
if 'trigger_search' not in st.session_state:
    st.session_state.trigger_search = False
if 'search_input' not in st.session_state:
    st.session_state.search_input = ""
if 'main_menu' not in st.session_state:
    st.session_state.main_menu = "📊 단일 종목 심층 분석"
if 'nav_target' not in st.session_state:
    st.session_state.nav_target = None

# 모던 반응형 및 다크·라이트·고대비 모드 호환 스코프드 스타일 시트
st.markdown("""
    <style>
    :root {
        color-scheme: light dark;
        --sm-border: rgba(128, 128, 128, 0.28);
        --sm-surface: rgba(128, 128, 128, 0.07);
        --sm-muted: rgba(128, 128, 128, 0.85);
    }
    @media (prefers-color-scheme: dark) {
        :root {
            --sm-border: rgba(200, 210, 225, 0.22);
            --sm-surface: rgba(200, 210, 225, 0.06);
            --sm-muted: rgba(210, 220, 235, 0.78);
        }
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    [data-testid="stMetric"] {
        background-color: var(--sm-surface);
        padding: 12px 14px;
        border-radius: 12px;
        border: 1px solid var(--sm-border);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.88rem;
        font-weight: 600;
        opacity: 0.88;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.15rem, 1rem + 0.6vw, 1.55rem);
        font-weight: 700;
    }
    .sm-brand {
        padding: 8px 12px;
        border-radius: 10px;
        background-color: var(--sm-surface);
        border: 1px solid var(--sm-border);
        margin-bottom: 12px;
    }
    .sm-brand-title {
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: -0.3px;
    }
    .sm-brand-sub {
        font-size: 0.78rem;
        color: var(--sm-muted);
        margin-top: 2px;
    }
    .sm-title-row {
        font-size: clamp(1.35rem, 1.1rem + 1.2vw, 1.9rem);
        font-weight: 800;
        line-height: 1.3;
        margin: 0 0 6px 0;
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 8px;
    }
    .sm-title-mode {
        font-size: 0.92rem;
        font-weight: 500;
        color: var(--sm-muted);
    }
    .sm-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin: 4px 0 12px 0;
    }
    .sm-pill {
        display: inline-flex;
        align-items: center;
        border: 1px solid var(--sm-border);
        background-color: var(--sm-surface);
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.84rem;
        font-weight: 500;
        line-height: 1.4;
    }
    .sm-pill-bull {
        border-color: rgba(46, 160, 67, 0.45);
        background-color: rgba(46, 160, 67, 0.10);
    }
    .sm-pill-warn {
        border-color: rgba(229, 57, 53, 0.45);
        background-color: rgba(229, 57, 53, 0.10);
    }
    .sm-pill-info {
        border-color: rgba(30, 136, 229, 0.40);
        background-color: rgba(30, 136, 229, 0.08);
    }
    .sm-hero {
        padding: 16px 20px;
        border-radius: 12px;
        margin: 8px 0 16px 0;
        border: 1px solid var(--sm-border);
    }
    .sm-hero-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
    }
    .sm-hero-kicker {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    .sm-hero-badge {
        color: #fff;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .sm-hero-pos {
        font-size: clamp(1.15rem, 1rem + 0.5vw, 1.4rem);
        font-weight: 800;
        margin-bottom: 6px;
    }
    .sm-hero-strat {
        font-size: 0.98rem;
        line-height: 1.65;
        opacity: 0.95;
    }
    .sm-chip-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin: 10px 0 16px 0;
    }
    .sm-chip-label {
        font-size: 0.88rem;
        font-weight: 700;
        margin-right: 4px;
    }
    .sm-chip {
        background-color: var(--sm-surface);
        border: 1px solid var(--sm-border);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.86rem;
        font-weight: 500;
    }
    .sm-chip-bull {
        background-color: rgba(46, 160, 67, 0.12);
        border-color: rgba(46, 160, 67, 0.42);
    }
    .sm-chip-warn {
        background-color: rgba(229, 57, 53, 0.12);
        border-color: rgba(229, 57, 53, 0.42);
    }
    .sm-welcome-hero {
        padding: 22px 24px;
        border-radius: 14px;
        border: 1px solid var(--sm-border);
        background-color: var(--sm-surface);
        margin-bottom: 16px;
    }
    .sm-welcome-title {
        font-size: clamp(1.35rem, 1.1rem + 1vw, 1.8rem);
        font-weight: 800;
        margin-bottom: 6px;
    }
    .sm-welcome-sub {
        font-size: 0.96rem;
        line-height: 1.6;
        color: var(--sm-muted);
    }
    .sm-ind-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 8px;
        margin-bottom: 4px;
    }
    .sm-ind-title {
        font-size: 0.98rem;
        font-weight: 700;
    }
    .sm-ind-val {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--sm-muted);
    }
    @media (forced-colors: active) {
        [data-testid="stMetric"], .sm-brand, .sm-pill, .sm-hero, .sm-chip, .sm-welcome-hero {
            border: 1px solid CanvasText !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# 최근 검색어 선택 시 입력 폼 버퍼까지 완벽 동기화하여 레이스 컨디션 차단
def on_recent_click(query):
    st.session_state.target_query = query
    st.session_state.search_input = query
    st.session_state.trigger_search = True

# 엔터키 및 유저 직접 입력 시 독립적으로 데이터 흐름을 제어하는 콜백 함수
def on_search_input_change():
    if st.session_state.search_input:
        st.session_state.target_query = st.session_state.search_input

# 포착 종목 클릭 시 단일 종목 분석으로 화면 전환하는 콜백 함수
def on_go_analysis_click(code):
    on_recent_click(code)
    st.session_state.nav_target = "📊 단일 종목 심층 분석"

# 메뉴 바로가기 콜백 함수
def on_nav_menu_click(menu_name):
    st.session_state.nav_target = menu_name

# 최근 검색 기록 초기화 콜백 함수
def on_clear_recent_searches():
    st.session_state.recent_searches = []

# ==========================================
# 2. 공통 데이터 처리 함수 (3중 안전망 KRX 데이터베이스)
# ==========================================
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'krx_cache.csv')

def _fetch_naver_krx_listing(headers, max_pages=12):
    """네이버 증권 모바일 시가총액 API를 통한 KRX(KOSPI/KOSDAQ) 실시간 종목·시총 백업 조회"""
    rows = []
    for market in ('KOSPI', 'KOSDAQ'):
        for page in range(1, max_pages + 1):
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize=100"
            r = requests.get(url, headers=headers, timeout=4)
            if r.status_code != 200:
                break
            data = r.json()
            stocks = data.get('stocks') or []
            if not stocks:
                break
            for item in stocks:
                if item.get('stockEndType') not in (None, 'stock'):
                    continue
                code = str(item.get('itemCode', '')).strip().zfill(6)
                name = str(item.get('stockName', '')).strip()
                if not code or not name:
                    continue
                raw_cap = item.get('marketValueRaw')
                if raw_cap is not None and str(raw_cap).isdigit():
                    marcap = int(raw_cap)
                else:
                    mv_txt = str(item.get('marketValue', '0')).replace(',', '').strip()
                    marcap = int(float(mv_txt) * 1e8) if mv_txt.replace('.', '', 1).isdigit() else 0
                stop_code = str((item.get('tradeStopType') or {}).get('code', '1'))
                dept = '정지' if stop_code != '1' else ''
                rows.append({
                    'Code': code,
                    'Name': name,
                    'Market': market,
                    'Marcap': marcap,
                    'Dept': dept,
                })
            total_count = int(data.get('totalCount') or 0)
            if total_count and page * 100 >= total_count:
                break
    if not rows:
        return pd.DataFrame()
    df_naver = pd.DataFrame(rows).drop_duplicates(subset=['Code'], keep='first')
    return df_naver


@st.cache_data(ttl=86400)
def get_krx_data():
    today = datetime.now()
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

    # 1. GitHub 캐시 (오늘부터 과거 14일 역추적 — 전종목 시가총액·부서 포함, 단일 HTTP 요청)
    for i in range(14):
        dt_str = (today - timedelta(days=i)).strftime('%Y-%m-%d')
        url = f'https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx/{dt_str}.csv'
        try:
            r = requests.get(url, headers=headers, timeout=5)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text), dtype={'Code': str, 'Dept': str, 'ChangeCode': str, 'MarketId': str})
                if not df.empty and 'Marcap' in df.columns and pd.to_numeric(df['Marcap'], errors='coerce').gt(0).any():
                    df['Code'] = df['Code'].astype(str).str.zfill(6)
                    cols_save = ['Code', 'Name', 'Market', 'Marcap'] + (['Dept'] if 'Dept' in df.columns else [])
                    try:
                        df[cols_save].to_csv(CACHE_FILE, index=False)
                    except Exception:
                        pass
                    return df[cols_save]
        except Exception:
            continue

    # 2. 네이버 증권 모바일 실시간 시총 API (API 키 불필요한 실시간 백업)
    try:
        df_naver = _fetch_naver_krx_listing(headers)
        if not df_naver.empty and pd.to_numeric(df_naver['Marcap'], errors='coerce').gt(0).any():
            try:
                df_naver.to_csv(CACHE_FILE, index=False)
            except Exception:
                pass
            return df_naver
    except Exception:
        pass

    # 3. FinanceDataReader 정규 함수 (KRX 공식 엔드포인트 복구 시 자동 작동)
    try:
        df_fdr = fdr.StockListing('KRX')
        if not df_fdr.empty and 'Marcap' in df_fdr.columns and pd.to_numeric(df_fdr['Marcap'], errors='coerce').gt(0).any():
            df_fdr['Code'] = df_fdr['Code'].astype(str).str.zfill(6)
            cols = ['Code', 'Name', 'Market', 'Marcap'] + (['Dept'] if 'Dept' in df_fdr.columns else [])
            res = df_fdr[cols].copy()
            try:
                res.to_csv(CACHE_FILE, index=False)
            except Exception:
                pass
            return res
    except Exception:
        pass

    # 4. 로컬 디스크 캐시 파일 로드 (오프라인/네트워크 장애 대비 백업)
    if os.path.exists(CACHE_FILE):
        try:
            df_local = pd.read_csv(CACHE_FILE, dtype={'Code': str})
            caps = pd.to_numeric(df_local.get('Marcap', pd.Series(dtype=float)), errors='coerce')
            if caps.gt(0).any():
                df_local['Code'] = df_local['Code'].astype(str).str.zfill(6)
                return df_local
        except Exception:
            pass

    # 5. 한국거래소 KIND 공식 상장회사 목록 다운로드 + 로컬 시가총액 병합
    try:
        url = 'http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13'
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code == 200:
            dfs = pd.read_html(io.StringIO(r.text), header=0)
            df_kind = dfs[0].rename(columns={'회사명': 'Name', '종목코드': 'Code'})
            df_kind['Code'] = df_kind['Code'].astype(str).str.zfill(6)
            df_kind['Market'] = 'KRX'
            df_kind['Marcap'] = 0
            df_kind['Dept'] = ''
            if os.path.exists(CACHE_FILE):
                cached = pd.read_csv(CACHE_FILE, dtype={'Code': str})
                caps = pd.to_numeric(cached.get('Marcap', pd.Series(dtype=float)), errors='coerce')
                if caps.gt(0).any():
                    cached['Code'] = cached['Code'].astype(str).str.zfill(6)
                    df_kind = df_kind.drop(columns=['Marcap', 'Dept']).merge(
                        cached[['Code', 'Marcap'] + (['Dept'] if 'Dept' in cached else [])],
                        on='Code', how='left')
                    if 'Dept' not in df_kind:
                        df_kind['Dept'] = ''
                    st.warning('실시간 시가총액 조회 실패: 저장된 시가총액을 사용합니다. 신규 종목은 스캔에서 제외됩니다.')
            return df_kind[['Code', 'Name', 'Market', 'Marcap', 'Dept']]
    except Exception:
        pass

    raise ConnectionError("KRX 종목 목록을 가져올 수 없습니다.")

def _get_krx_data_safe():
    """KRX 데이터 로드 실패 시에도 크래시 없이 로컬 캐시 또는 빈 DataFrame 반환"""
    try:
        return get_krx_data()
    except Exception:
        if os.path.exists(CACHE_FILE):
            try:
                df_local = pd.read_csv(CACHE_FILE, dtype={'Code': str})
                df_local['Code'] = df_local['Code'].astype(str).str.zfill(6)
                return df_local
            except Exception:
                pass
        return pd.DataFrame(columns=['Code', 'Name', 'Market', 'Marcap', 'Dept'])

def parse_query(query):
    if not query:
        return "", "", "", "원", 0
    raw_query = query.strip()
    if not raw_query:
        return "", "", "", "원", 0

    query_upper = raw_query.upper()
    query_nospace = query_upper.replace(' ', '')
    is_korean = any('\uac00' <= char <= '\ud7a3' for char in raw_query)
    
    krx_df = _get_krx_data_safe()
    
    # 1. 6자리 숫자 코드 입력 (예: 005930)
    if query_upper.isdigit() and len(query_upper) == 6:
        if not krx_df.empty:
            matched = krx_df[krx_df['Code'] == query_upper]
            if not matched.empty:
                return f"{matched.iloc[0]['Name']} ({query_upper})", query_upper, raw_query, "원", 0
        return f"국내 종목 ({query_upper})", query_upper, raw_query, "원", 0
        
    # 2. 한글이 포함된 경우 (국내 종목 검색 우선)
    if is_korean:
        if not krx_df.empty:
            matched = krx_df[krx_df['Name'].str.upper() == query_upper]
            if matched.empty:
                matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper() == query_nospace]
            if matched.empty and len(query_nospace) >= 2:
                matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper().str.startswith(query_nospace)]
            if matched.empty and len(query_nospace) >= 2:
                matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper().str.contains(query_nospace, regex=False)]
            if not matched.empty:
                code = matched.iloc[0]['Code']
                name = matched.iloc[0]['Name']
                return f"{name} ({code})", code, raw_query, "원", 0
        return f"{raw_query} (국내 종목 미확인)", raw_query, raw_query, "원", 0

    # 3. 영문/기호 입력 시 국내 종목명 '완전 일치' 우선 확인 (예: SK, LG, OCI 등)
    if not krx_df.empty:
        matched = krx_df[krx_df['Name'].str.upper() == query_upper]
        if matched.empty:
            matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper() == query_nospace]
        if not matched.empty:
            code = matched.iloc[0]['Code']
            name = matched.iloc[0]['Name']
            return f"{name} ({code})", code, raw_query, "원", 0

    # 4. 순수 영문 1~5글자는 해외 티커(AAPL, TSLA, SO, NVDA 등)로 우선 처리 (국내 접두사 오매칭 차단)
    if query_upper.isalpha() and 1 <= len(query_upper) <= 5:
        return f"{query_upper} (해외)", query_upper, raw_query, "$", 2

    # 5. 영문 6글자 이상인 경우 국내 부분 일치 시도 (예: HYUNDAI 등)
    if not krx_df.empty and len(query_nospace) >= 2:
        matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper().str.startswith(query_nospace)]
        if matched.empty:
            matched = krx_df[krx_df['Name'].str.replace(' ', '').str.upper().str.contains(query_nospace, regex=False)]
        if not matched.empty:
            code = matched.iloc[0]['Code']
            name = matched.iloc[0]['Name']
            return f"{name} ({code})", code, raw_query, "원", 0

    # 6. 기본 해외 주식
    return f"{query_upper} (해외)", query_upper, raw_query, "$", 2

@st.cache_data(ttl=60)
def get_stock_data(code, days=1825):
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    df = fdr.DataReader(code, start=start_date)
    if df.empty:
        raise ConnectionError(f"'{code}' 데이터 수신 실패")
    if df.index.tz is not None:
        try:
            df.index = df.index.tz_convert(None)
        except Exception:
            df.index = df.index.tz_localize(None)
    return normalize_price_data(df)

def apply_intraday_volume_projection(df, is_krx=True, now=None):
    """KRX 정규장(09:00~15:30) 진행 중 미완성 일봉 거래량을 예상 마감 기준으로 환산할 배수를 산출"""
    out = df.copy()
    if not is_krx or out.empty:
        return out
    now_dt = now or datetime.now()
    if now_dt.weekday() >= 5:
        return out
    last_idx = out.index[-1]
    last_date = last_idx.date() if hasattr(last_idx, 'date') else None
    if last_date != now_dt.date():
        return out
    minutes_from_open = (now_dt.hour - 9) * 60 + now_dt.minute
    if 5 <= minutes_from_open < 390:
        progress = max(minutes_from_open / 390.0, 1.0 / 6.0)
        scale = min(1.0 / progress, 6.0)
        out['Vol_Scale'] = 1.0
        out.iloc[-1, out.columns.get_loc('Vol_Scale')] = scale
        out.attrs['intraday_vol_scale'] = round(scale, 2)
        out.attrs['intraday_elapsed_pct'] = int(round(progress * 100))
        out.attrs['intraday_progress'] = progress
    return out


@st.cache_data(ttl=1800)
def get_market_index_regime(benchmark_symbol):
    """대표 지수(KS11/KQ11/US500) 20·60일선 기준 시장 레짐(Risk-On/Neutral/Risk-Off) 판정"""
    label_map = {'KS11': 'KOSPI', 'KQ11': 'KOSDAQ', 'US500': 'S&P500'}
    idx_name = label_map.get(benchmark_symbol, benchmark_symbol)
    try:
        start_date = (datetime.now() - timedelta(days=130)).strftime('%Y-%m-%d')
        idx_df = fdr.DataReader(benchmark_symbol, start=start_date)
        if idx_df is None or idx_df.empty or len(idx_df) < 60:
            return None
        close_s = pd.to_numeric(idx_df['Close'], errors='coerce').dropna()
        if len(close_s) < 60:
            return None
        cur = float(close_s.iloc[-1])
        ma20 = float(close_s.rolling(20).mean().iloc[-1])
        ma60 = float(close_s.rolling(60).mean().iloc[-1])
        if cur < ma20 and cur < ma60:
            risk_off = True
            label = "🔴 하락장 경보 (Risk-Off)"
        elif cur >= ma20 and cur >= ma60:
            risk_off = False
            label = "🟢 강세장 (Risk-On)"
        else:
            risk_off = False
            label = "🟡 중립/숨고르기"
        return {
            'symbol': benchmark_symbol,
            'name': idx_name,
            'close': cur,
            'ma20': ma20,
            'ma60': ma60,
            'risk_off': risk_off,
            'label': label,
        }
    except Exception:
        return None


def _resolve_benchmark_symbol(ticker_symbol, currency):
    if currency != "원":
        return "US500"
    krx_df = _get_krx_data_safe()
    if not krx_df.empty and 'Market' in krx_df.columns:
        matched = krx_df[krx_df['Code'] == str(ticker_symbol).zfill(6)]
        if not matched.empty and 'KOSDAQ' in str(matched.iloc[0]['Market']).upper():
            return "KQ11"
    return "KS11"


def calculate_indicators(df):
    from setup_signals import compute_core_indicators
    return compute_core_indicators(df)

def calculate_quant_score(df, is_short_term):
    if len(df) < 5: return 0
    latest, prev = df.iloc[-1], df.iloc[-2]
    score = 0
    if is_short_term:
        # 1. 추세 구조 (20점)
        trend_pts = 0
        ma20_val = latest.get('MA20', np.nan)
        ma60_val = latest.get('MA60', np.nan)
        ma200_val = latest.get('MA200', np.nan)
        if not pd.isna(ma20_val) and latest['Close'] > ma20_val:
            trend_pts += 10
        if not pd.isna(ma60_val) and latest['Close'] > ma60_val:
            trend_pts += 10
        elif pd.isna(ma60_val) and not pd.isna(ma20_val) and latest['Close'] > ma20_val:
            trend_pts += 5
        if not pd.isna(ma200_val) and latest['Close'] < ma200_val:
            trend_pts = min(trend_pts, 10)
        score += trend_pts

        # 2. RSI 모멘텀 (20점)
        if not pd.isna(latest.get('RSI', np.nan)):
            rsi_val = float(latest['RSI'])
            is_rising = latest['Close'] > prev['Close']
            is_bull_bar = latest['Close'] >= latest['Open']
            if 50 <= rsi_val <= 68:
                score += 20
            elif rsi_val < 35 and is_rising and is_bull_bar:
                score += 18
            elif 35 <= rsi_val < 50 and is_rising:
                score += 12
            elif rsi_val > 68:
                score += 10
            elif 35 <= rsi_val < 50:
                score += 4
            else:
                score += 2

        # 3. MACD 모멘텀 (20점)
        if not pd.isna(latest.get('MACD', np.nan)) and not pd.isna(latest.get('Signal', np.nan)):
            if latest['MACD'] > latest['Signal']:
                score += 20 if latest['MACD'] > 0 else 12

        # 4. OBV 수급 (25점)
        obv_ma10 = latest.get('OBV_MA10', np.nan)
        if not pd.isna(latest.get('OBV', np.nan)):
            if not pd.isna(obv_ma10):
                if latest['OBV'] > obv_ma10:
                    score += 25
            else:
                obv_idx = -min(6, len(df))
                if latest['OBV'] > df['OBV'].iloc[obv_idx]:
                    score += 25

        # 5. 거래량 확인 (15점)
        if not pd.isna(latest.get('Vol_Ratio', np.nan)):
            if latest['Vol_Ratio'] >= 150 and latest['Close'] > prev['Close'] and latest['Close'] >= latest['Open']:
                score += 15
            elif latest['Vol_Ratio'] >= 100 and latest['Close'] > prev['Close']:
                score += 7
    else:
        # 중장기(주봉) 퀀트 스코어 (100점)
        if not pd.isna(latest.get('MA60', np.nan)) and latest['Close'] > latest['MA60']:
            score += 20
        if not pd.isna(latest.get('MA20', np.nan)) and not pd.isna(latest.get('MA60', np.nan)) and latest['MA20'] >= latest['MA60']:
            score += 10
        highest_60 = df['Close'].tail(60).max()
        if latest['Close'] >= highest_60 * 0.90:
            score += 20
        elif latest['Close'] >= highest_60 * 0.80:
            score += 10
        if not pd.isna(latest.get('MACD', np.nan)) and not pd.isna(latest.get('Signal', np.nan)):
            if latest['MACD'] > latest['Signal']:
                score += 20 if latest['MACD'] > 0 else 12
        obv_ma20 = latest.get('OBV_MA20', np.nan)
        if not pd.isna(latest.get('OBV', np.nan)):
            if not pd.isna(obv_ma20):
                if latest['OBV'] > obv_ma20:
                    score += 20
            else:
                obv_idx = -min(14, len(df))
                if latest['OBV'] > df['OBV'].iloc[obv_idx]:
                    score += 20
        if not pd.isna(latest.get('RSI', np.nan)):
            if 40 <= latest['RSI'] <= 70:
                score += 10
    return min(int(score), 100)

def detect_patterns_and_levels(df):
    if len(df) < 3: return [], 0, 0
    from setup_signals import detect_candle_patterns
    latest = df.iloc[-1]
    patterns = detect_candle_patterns(df)
    atr_val = float(latest['ATR']) if 'ATR' in latest and not pd.isna(latest['ATR']) else 0.0

    # 3. 지지선 / 저항선 및 신고가 산출 (최대 250봉, k=2 스윙 피벗 + 역할 전환 + 최소 이격)
    lookback = min(250, len(df))
    past_df = df.iloc[-lookback:-1] if lookback > 1 else df.iloc[:-1]
    if past_df.empty:
        return patterns, float(latest['Close']) * 0.95, float(latest['Close']) * 1.05

    cur_price = float(latest['Close'])
    tolerance = cur_price * 0.025
    min_gap = max(cur_price * 0.01, atr_val * 0.5)
    min_sup_gap = max(cur_price * 0.015, atr_val * 0.8)
    min_res_gap = max(cur_price * 0.025, atr_val * 1.5)

    def cluster_levels(prices_list):
        if not prices_list: return []
        sorted_prices = sorted(prices_list)
        clusters = []
        for p in sorted_prices:
            matched = False
            for c in clusters:
                if abs(p - c['anchor']) <= tolerance:
                    c['prices'].append(p)
                    matched = True
                    break
            if not matched:
                clusters.append({'anchor': p, 'prices': [p]})
        for c in clusters:
            c['center'] = float(np.median(c['prices']))
        return clusters

    low_series = past_df['Low']
    high_series = past_df['High']
    if len(past_df) >= 5:
        low_mask = (
            (low_series < low_series.shift(1)) & (low_series <= low_series.shift(2))
            & (low_series <= low_series.shift(-1)) & (low_series <= low_series.shift(-2))
        )
        high_mask = (
            (high_series > high_series.shift(1)) & (high_series >= high_series.shift(2))
            & (high_series >= high_series.shift(-1)) & (high_series >= high_series.shift(-2))
        )
    else:
        low_mask = (low_series < low_series.shift(1)) & (low_series <= low_series.shift(-1))
        high_mask = (high_series > high_series.shift(1)) & (high_series >= high_series.shift(-1))

    all_pivots = past_df.loc[low_mask, 'Low'].tolist() + past_df.loc[high_mask, 'High'].tolist()
    pivot_clusters = cluster_levels(all_pivots)

    # 지지선: Polarity Flip 포함, 최소 이격 거리 밖의 클러스터 우선 선택
    valid_sups = [c for c in pivot_clusters if c['center'] <= cur_price - min_sup_gap]
    if not valid_sups:
        valid_sups = [c for c in pivot_clusters if c['center'] <= cur_price - min_gap]
    if not valid_sups:
        valid_sups = [c for c in pivot_clusters if c['center'] < cur_price]
    if valid_sups:
        valid_sups.sort(key=lambda c: abs(cur_price - c['center']) / (len(c['prices']) ** 0.5))
        support = float(valid_sups[0]['center'])
    else:
        below_gap = past_df[past_df['Low'] <= cur_price - min_sup_gap]['Low']
        if below_gap.empty:
            below_gap = past_df[past_df['Low'] <= cur_price - min_gap]['Low']
        if not below_gap.empty:
            support = float(below_gap.max())
        else:
            below_lows = past_df[past_df['Low'] < cur_price]['Low']
            support = float(below_lows.max()) if not below_lows.empty else 0

    # 저항선: Polarity Flip 포함, 손절폭(1.5×ATR) 이상의 유의미한 1차 저항 우선 선택
    valid_res = [c for c in pivot_clusters if c['center'] >= cur_price + min_res_gap]
    if not valid_res:
        valid_res = [c for c in pivot_clusters if c['center'] >= cur_price + min_gap]
    if not valid_res:
        valid_res = [c for c in pivot_clusters if c['center'] > cur_price]
    if valid_res:
        valid_res.sort(key=lambda c: abs(c['center'] - cur_price) / (len(c['prices']) ** 0.5))
        resistance = float(valid_res[0]['center'])
    else:
        above_gap = past_df[past_df['High'] >= cur_price + min_res_gap]['High']
        if above_gap.empty:
            above_gap = past_df[past_df['High'] >= cur_price + min_gap]['High']
        if not above_gap.empty:
            resistance = float(above_gap.min())
        else:
            above_highs = past_df[past_df['High'] > cur_price]['High']
            resistance = 0 if above_highs.empty else float(above_highs.min())

    return patterns, support, resistance

# 4. 규칙 엔진 기반 상세 의견 및 AI 심층 진단 리포트 생성 (규칙 엔진 모듈 연동)
from rule_engine import generate_detailed_opinions


# ==========================================
# 3. 신규 스캐너 함수 (200일선 눌림목)
# ==========================================
def scan_200_pullback(top_n=200):
    krx_df = _get_krx_data_safe()
    if krx_df.empty: return pd.DataFrame()
    krx_df['Marcap'] = pd.to_numeric(krx_df['Marcap'], errors='coerce')
    krx_df = krx_df[krx_df['Marcap'].notna() & (krx_df['Marcap'] > 0)]
    if krx_df.empty:
        st.error('시가총액 자료가 없어 시총 상위 스캔을 실행할 수 없습니다.')
        return pd.DataFrame()
    candidates = filter_universe_candidates(krx_df, scan_scope=top_n)
    if not candidates:
        return pd.DataFrame()

    start_date_str = (datetime.now() - timedelta(days=400)).strftime('%Y-%m-%d')
    total = len(candidates)
    progress_bar = st.progress(0, text=f"📡 우량주 {total}개 종목 고속 병렬 스캔 중...")

    def check_stock(row_data):
        name, code = row_data['Name'], row_data['Code']
        df = fdr.DataReader(code, start=start_date_str)
        if df.empty:
            raise ValueError('시세 응답이 비어 있습니다.')
        if len(df) < 210:
            return None
        if "MA200_PULLBACK" not in current_setups(df):
            return None
        df['MA200'] = df['Close'].rolling(200).mean()
        latest, prev = df.iloc[-1], df.iloc[-2]

        disparity = (latest['Close'] / latest['MA200'] - 1) * 100
        diff_pct = ((latest['Close'] - prev['Close']) / prev['Close']) * 100
        return {
            '종목명': name,
            '종목코드': code,
            '현재가': int(latest['Close']),
            '200일선': int(latest['MA200']),
            '200일선 이격도': f"{disparity:+.1f}%",
            '당일 등락률': f"{diff_pct:+.2f}%"
        }

    found_stocks = []
    errors = []

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(check_stock, s): s for s in candidates}
        completed = 0
        for future in as_completed(futures):
            stock = futures[future]
            try:
                res = future.result()
                if res:
                    found_stocks.append(res)
            except Exception as exc:
                errors.append({
                    '종목코드': stock['Code'],
                    '종목명': stock['Name'],
                    '오류': str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                })
            completed += 1
            progress_bar.progress(completed / total, text=f"📡 고속 병렬 스캔 중... ({completed}/{total})")

    progress_bar.empty()
    out = pd.DataFrame(found_stocks)
    out.attrs['scan_summary'] = {'total': total, 'succeeded': total - len(errors), 'failed': len(errors), 'errors': errors}
    return out

# ==========================================
# 4. 사이드바 및 메인 실행 UI (멀티트랙 메뉴 적용)
# ==========================================
with st.sidebar:
    st.markdown(
        '<div class="sm-brand">'
        '<div class="sm-brand-title">📈 StockMap</div>'
        '<div class="sm-brand-sub">차트 · 수급 · 백테스트 퀀트 분석</div>'
        '</div>',
        unsafe_allow_html=True
    )
    st.header("📌 메뉴 선택")
    menu_options = ["📊 단일 종목 심층 분석", "💎 세력 매집 급등전야 포착", "🎯 200일선 눌림목 포착"]
    if st.session_state.get('nav_target'):
        st.session_state.main_menu = st.session_state.nav_target
        st.session_state.nav_target = None
    current_menu_idx = menu_options.index(st.session_state.main_menu) if st.session_state.main_menu in menu_options else 0
    app_menu = st.radio("기능을 선택하세요", menu_options, index=current_menu_idx, key="main_menu")
    st.divider()

if app_menu == "📊 단일 종목 심층 분석":
    with st.sidebar:
        st.header("⚙️ 분석 설정")
        analyze_mode = st.radio("투자 성향 설정", ["단기 스윙 (6개월 차트/일봉)", "중장기 대세 (2년 차트/주봉)"])
        st.text_input("종목명/코드 입력", placeholder="삼성전자, NVDA 등", key="search_input", on_change=on_search_input_change)
        if st.button("🚀 분석 실행", type="primary", use_container_width=True) or st.session_state.trigger_search:
            if st.session_state.search_input and not st.session_state.trigger_search:
                st.session_state.target_query = st.session_state.search_input
            st.session_state.trigger_search = False
        st.divider()
        st.subheader("🕒 최근 검색")
        if st.session_state.recent_searches:
            for idx, item in enumerate(st.session_state.recent_searches):
                st.button(f"▪️ {item['display_name']}", key=f"rs_{idx}_{item['query']}", use_container_width=True, on_click=on_recent_click, args=(item['query'],))
            st.button("🗑️ 검색 기록 비우기", key="btn_clear_recent", use_container_width=True, on_click=on_clear_recent_searches)
        else:
            st.caption("검색한 종목이 최근 5개까지 저장됩니다.")
        
        st.divider()
        gemini_connected = bool(st.session_state.get("user_gemini_key"))
        gemini_title = "🤖 Gemini AI 설정 (연결됨 ✅)" if gemini_connected else "🤖 Gemini AI 설정 (무료)"
        with st.expander(gemini_title, expanded=False):
            st.caption("구글 AI 스튜디오에서 발급받은 무료 API Key를 입력하시면 RAG 기반 심층 리포트를 생성할 수 있습니다. (미입력 시에도 룰 엔진은 100% 작동)")
            user_gemini_key = st.text_input("Gemini API Key", type="password", key="user_gemini_key", placeholder="AIzaSy...")
            st.markdown("[👉 Google AI Studio에서 무료 키 발급 (10초 소요)](https://aistudio.google.com/app/apikey)")

    if st.session_state.target_query:
        display_name, ticker_symbol, raw_query, currency, decimals = parse_query(st.session_state.target_query)
        if not ticker_symbol:
            st.warning("⚠️ 올바른 종목명 또는 티커를 입력해 주세요.")
            raw_df = pd.DataFrame()
        else:
            if {'query': raw_query, 'display_name': display_name} not in st.session_state.recent_searches:
                st.session_state.recent_searches.insert(0, {'query': raw_query, 'display_name': display_name})
                st.session_state.recent_searches = st.session_state.recent_searches[:5]
            data_val_error = False
            with st.spinner(f"📡 '{display_name}' 분석 중..."):
                try:
                    raw_df = get_stock_data(ticker_symbol)
                except ValueError as exc:
                    data_val_error = True
                    st.error(f"시세 데이터 검증 실패: {exc}")
                    raw_df = pd.DataFrame()
                except Exception:
                    raw_df = pd.DataFrame()
        if raw_df.empty: 
            if ticker_symbol and not data_val_error:
                st.error("⚠️ 데이터를 불러올 수 없습니다. 종목명/코드를 확인하거나, 잠시 후 다시 시도해 주세요. (데이터 서버 일시 장애 가능성)")
        else:
            if raw_df.attrs.get('rounding_adjusted_bars', 0):
                st.caption(f"과거 시세 {raw_df.attrs['rounding_adjusted_bars']}개 봉의 미세한 고저가 반올림 차이를 보정했습니다. 종가와 거래량은 원본을 사용합니다.")
            is_short_term = "단기" in analyze_mode
            time_unit = "일" if is_short_term else "주"
            daily_input = apply_intraday_volume_projection(raw_df, is_krx=(currency == "원"))
            chart_df_daily = calculate_indicators(daily_input)
            intraday_scale = daily_input.attrs.get('intraday_vol_scale', 1.0)
            intraday_pct = daily_input.attrs.get('intraday_elapsed_pct', 100)
            intraday_prog = daily_input.attrs.get('intraday_progress', 1.0)
            if is_short_term and intraday_scale > 1.0:
                st.caption(f"장중 실시간 시세(정규장 {intraday_pct}% 경과)입니다. 상대 거래량(Vol Ratio)은 장 마감 예상치(×{intraday_scale:.2f})로 환산 반영했습니다.")
            weekly_raw = raw_df.resample('W-FRI').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()
            weekly_days = raw_df['Close'].resample('W-FRI').count().reindex(weekly_raw.index).astype(float)
            if not weekly_days.empty and intraday_scale > 1.0:
                weekly_days.iloc[-1] = max(0.2, (weekly_days.iloc[-1] - 1.0) + intraday_prog)
            weekly_raw['Bar_Days'] = weekly_days
            chart_df_weekly = calculate_indicators(weekly_raw)
            if not is_short_term and not weekly_days.empty and float(weekly_days.iloc[-1]) < 5.0 and (raw_df.index[-1].weekday() < 4 or intraday_scale > 1.0):
                st.caption(f"진행 중인 이번 주봉({float(weekly_days.iloc[-1]):.1f}거래일 경과)은 거래량을 5거래일 기준으로 보정해 반영했습니다.")
            weekly_bullish = None
            if not chart_df_weekly.empty and len(chart_df_weekly) >= 2:
                w_latest = chart_df_weekly.iloc[-1]
                has_w_ma60 = 'MA60' in chart_df_weekly.columns and not pd.isna(w_latest['MA60'])
                has_w_ma20 = 'MA20' in chart_df_weekly.columns and not pd.isna(w_latest['MA20'])
                has_w_macd = ('MACD' in chart_df_weekly.columns and 'Signal' in chart_df_weekly.columns and 
                              not pd.isna(w_latest['MACD']) and not pd.isna(w_latest['Signal']))
                if has_w_ma60:
                    w_macd_up = (w_latest['MACD'] > w_latest['Signal']) if has_w_macd else False
                    w_ma_up = (w_latest['MA20'] >= w_latest['MA60']) if has_w_ma20 else False
                    weekly_bullish = bool((w_latest['Close'] > w_latest['MA60']) and (w_ma_up or w_macd_up))
                elif has_w_macd:
                    weekly_bullish = bool(w_latest['MACD'] > w_latest['Signal'])
            chart_df = chart_df_daily if is_short_term else chart_df_weekly
            default_days = 180 if is_short_term else 730 
            cur_price = raw_df['Close'].iloc[-1]
            prev_close = raw_df['Close'].iloc[-2] if len(raw_df) > 1 else cur_price
            diff = cur_price - prev_close if len(raw_df) > 1 else 0
            diff_pct = (diff / prev_close * 100.0) if prev_close else 0.0
            last_date_str = str(chart_df.index[-1].date()) if hasattr(chart_df.index[-1], 'date') else str(chart_df.index[-1])[:10]
            data_fingerprint = str(int(pd.util.hash_pandas_object(chart_df, index=True).sum()))
            # 1. 퀀트 스코어 및 패턴/레벨 산출
            q_score = calculate_quant_score(chart_df, is_short_term)
            pts, sup, res = detect_patterns_and_levels(chart_df)
            if len(chart_df) < 5: 
                st.warning("분석에 필요한 데이터가 부족합니다 (최소 5거래일 이상 필요).")
            else:
                bench_sym = _resolve_benchmark_symbol(ticker_symbol, currency)
                market_idx_info = get_market_index_regime(bench_sym)
                market_risk_off = market_idx_info['risk_off'] if market_idx_info else None
                pos, strat, comments = generate_detailed_opinions(
                    chart_df, sup, res, currency, decimals, is_short_term, time_unit, q_score, pts, weekly_bullish,
                    market_risk_off=market_risk_off, market_index_info=market_idx_info
                )
                
                regime_label = comments.get('regime_raw', comments.get('ADX', '').split('[')[-1].split(']')[0] if '[' in comments.get('ADX', '') else '횡보')
                is_falling_knife = comments.get('is_falling_knife_raw', False)
                bullish_div = comments.get('bullish_div_raw', False)
                rec_weight_pct = comments.get('recommended_weight_pct', 0.0)
                stop_pct_val = comments.get('stop_pct_raw', None)
                rr_ratio_val = comments.get('rr_ratio_raw', None)
                atr_val = float(chart_df['ATR'].iloc[-1]) if 'ATR' in chart_df.columns and not pd.isna(chart_df['ATR'].iloc[-1]) else 0.0
                mech_stop = max(0.0, cur_price - 1.5 * atr_val)

                # ==========================================
                # A. [결론 우선] 헤더 & 컨텍스트 배지 & Hero 포지션 카드
                # ==========================================
                st.markdown(
                    f'<div class="sm-title-row">'
                    f'<span>📑 {html.escape(str(display_name))}</span>'
                    f'<span class="sm-title-mode">| {html.escape(str(analyze_mode))}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                pill_items = [
                    (f"📅 기준일 {last_date_str}" + (f" · ⚡ 장중 {intraday_pct}%" if intraday_scale > 1.0 else ""), "sm-pill")
                ]
                if market_idx_info:
                    idx_cls = "sm-pill sm-pill-warn" if market_idx_info.get('risk_off') else ("sm-pill sm-pill-bull" if "강세장" in str(market_idx_info.get('label', '')) else "sm-pill")
                    pill_items.append((f"🏛️ {market_idx_info['name']} {market_idx_info['label']}", idx_cls))
                if rec_weight_pct > 0 and stop_pct_val is not None:
                    pill_items.append((f"💼 권장 비중(1R): 최대 {rec_weight_pct:.1f}% (손절 -{stop_pct_val:.1f}%)", "sm-pill sm-pill-info"))
                else:
                    pill_items.append(("💼 권장 비중: 신규 진입 보류 (0%)", "sm-pill"))
                if rr_ratio_val is not None:
                    rr_cls = "sm-pill sm-pill-bull" if rr_ratio_val >= 1.5 else ("sm-pill sm-pill-warn" if rr_ratio_val < 1.0 else "sm-pill")
                    pill_items.append((f"⚖️ 예상 손익비 {rr_ratio_val:.2f}:1", rr_cls))
                if is_short_term and weekly_bullish is not None:
                    wb_txt = "상승 우위" if weekly_bullish else "하락/조정"
                    wb_cls = "sm-pill sm-pill-bull" if weekly_bullish else "sm-pill sm-pill-warn"
                    pill_items.append((f"⏱️ 주봉 추세: {wb_txt}", wb_cls))

                pills_html = "".join([f'<span class="{cls}">{html.escape(str(txt))}</span>' for txt, cls in pill_items])
                st.markdown(f'<div class="sm-pill-row">{pills_html}</div>', unsafe_allow_html=True)
                
                # 포지션 성격에 따른 동적 테마 색상 결정
                if any(k in pos for k in ["🔴", "신고가", "강세", "확대", "추세 추종", "적극 매수"]):
                    theme_color = "#FF4B4B"  # 강세/매수 (레드)
                    bg_color = "rgba(255, 75, 75, 0.08)"
                    badge_bg = "#E53935"
                elif any(k in pos for k in ["🟠", "눌림목", "반등", "선취매", "하단 매수"]):
                    theme_color = "#FF8C00"  # 눌림목/선취매 (오렌지)
                    bg_color = "rgba(255, 140, 0, 0.08)"
                    badge_bg = "#FB8C00"
                elif any(k in pos for k in ["🔵", "🔷", "투매", "매도", "축소", "위험", "탈출"]):
                    theme_color = "#1E88E5"  # 매도/하락/투매 (블루)
                    bg_color = "rgba(30, 136, 229, 0.08)"
                    badge_bg = "#1976D2"
                else:
                    theme_color = "#78909C"  # 관망/중립 (그레이)
                    bg_color = "rgba(120, 144, 156, 0.08)"
                    badge_bg = "#607D8B"

                hero_card_html = f"""
                <div class="sm-hero" style="border-left: 6px solid {theme_color}; background-color: {bg_color};">
                    <div class="sm-hero-head">
                        <span class="sm-hero-kicker" style="color: {theme_color};">
                            🎯 AI 최종 포지션 & 실전 대응 전략
                        </span>
                        <span class="sm-hero-badge" style="background-color: {badge_bg};">
                            {html.escape(str(regime_label))}
                        </span>
                    </div>
                    <div class="sm-hero-pos">
                        {html.escape(str(pos))}
                    </div>
                    <div class="sm-hero-strat">
                        {html.escape(str(strat))}
                    </div>
                </div>
                """
                st.markdown(hero_card_html, unsafe_allow_html=True)

                # ==========================================
                # B. [핵심 수치 요약] 4분할 탑 메트릭 대시보드
                # ==========================================
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.metric("현재 주가", f"{cur_price:,.{decimals}f} {currency}", f"{diff:+,.{decimals}f} {currency} ({diff_pct:+.2f}%)")

                with col_m2:
                    q_label = "🔥 적극 매수권" if q_score >= 75 else ("📈 상승 우세" if q_score >= 55 else ("⚖️ 중립/관망" if q_score >= 40 else "❄️ 침체/위험"))
                    st.metric(
                        "💯 퀀트 스코어",
                        f"{q_score}점 / 100",
                        q_label,
                        delta_color="off",
                        help="추세·RSI·MACD·OBV·거래량 5대 항목 100점 환산 점수"
                    )

                with col_m3:
                    sup_help = f"기계적 ATR 손절 참고가(1.5×ATR): {mech_stop:,.{decimals}f} {currency}" if atr_val > 0 else None
                    if sup > 0:
                        sup_pct = ((sup - cur_price) / cur_price) * 100
                        st.metric("🛡️ 핵심 지지선 (손절 기준)", f"{sup:,.{decimals}f} {currency}", f"{sup_pct:+.1f}%", delta_color="off", help=sup_help)
                    elif sup == 0:
                        st.metric("🛡️ 핵심 지지선 (손절 기준)", "신저가 (하방 개방)", "지지선 미확인 ⚠️", delta_color="off", help=sup_help)
                    else:
                        st.metric("🛡️ 핵심 지지선 (손절 기준)", "데이터 부족", "", delta_color="off")

                with col_m4:
                    res_help = f"1.5×ATR 대비 예상 손익비: {rr_ratio_val:.2f}:1" if rr_ratio_val is not None else None
                    if res > 0:
                        res_pct = ((res - cur_price) / cur_price) * 100
                        st.metric("🚧 1차 저항선 (목표가)", f"{res:,.{decimals}f} {currency}", f"{res_pct:+.1f}%", delta_color="off", help=res_help)
                    elif res == 0:
                        st.metric("🚧 1차 저항선 (목표가)", "신고가 (상방 개방)", "저항 없음 ✨", delta_color="off")
                    else:
                        st.metric("🚧 1차 저항선 (목표가)", "데이터 부족", "", delta_color="off")

                # 감지된 핵심 캔들/반전 시그널 칩
                signal_chips = []
                if pts:
                    signal_chips.extend(pts)
                if bullish_div:
                    signal_chips.append("🔥 상승 다이버전스 포착")
                if is_falling_knife:
                    signal_chips.append("🚨 투매(Falling Knife) 주의")
                if comments.get('is_bull_trap_raw'):
                    signal_chips.append("🚨 가짜 돌파(Bull Trap) 주의")

                # 💎 세력 매집 징후 체크 (Phase 1~4, 국내 원화 종목 전용)
                if currency == "원":
                    try:
                        accum_info = evaluate_stock_accumulation_df(
                            chart_df_daily if is_short_term else raw_df,
                            code=ticker_symbol,
                            name=display_name.split(' (')[0],
                            min_accum_candles=1
                        )
                        if accum_info:
                            signal_chips.append(f"💎 세력 매집 감지 ({accum_info['badge']})")
                    except Exception:
                        pass

                if signal_chips:
                    chip_spans = []
                    for c_txt in signal_chips:
                        c_str = str(c_txt)
                        if any(k in c_str for k in ["🚨", "투매", "하락", "가짜 돌파", "이탈"]):
                            c_cls = "sm-chip sm-chip-warn"
                        elif any(k in c_str for k in ["💎", "🔥", "🚀", "🔨", "상승"]):
                            c_cls = "sm-chip sm-chip-bull"
                        else:
                            c_cls = "sm-chip"
                        chip_spans.append(f'<span class="{c_cls}">{html.escape(c_str)}</span>')
                    chips_html = "".join(chip_spans)
                    st.markdown(f'<div class="sm-chip-row"><span class="sm-chip-label">포착된 핵심 시그널:</span>{chips_html}</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div style="margin-bottom: 12px;"></div>', unsafe_allow_html=True)

                # ==========================================
                # C. 차트 공통 설정 및 [근거는 탭으로 정리] 4대 심층 탭 네비게이션
                # ==========================================
                chart_config = {
                    'displayModeBar': False,
                    'scrollZoom': False,
                    'doubleClick': False,
                    'showAxisDragHandles': False
                }

                tab_chart, tab_indicator, tab_backtest, tab_rag = st.tabs([
                    "📈 종합 차트 & 수급",
                    "🔬 6대 지표 정밀 진단 & 리포트",
                    "📊 통계적 백테스트 (실전 승률)",
                    "🧠 월가 AI RAG 심층 리포트"
                ])

                # --- TAB 1: 차트 및 수급 ---
                with tab_chart:
                    cc1, cc2, cc3 = st.columns([0.34, 0.33, 0.33], vertical_alignment="center")
                    with cc1:
                        period_choice = st.selectbox(
                            "차트 기간",
                            ["3개월", "6개월", "1년", "2년", "전체(최대 5년)"],
                            index=1 if is_short_term else 3,
                            key=f"chart_period_{is_short_term}"
                        )
                    with cc2:
                        show_sr = st.toggle("🛡️ 지지·저항선 표시", value=True, key=f"chart_show_sr_{is_short_term}")
                    with cc3:
                        show_bb = st.toggle("📏 볼린저 밴드 표시", value=False, key=f"chart_show_bb_{is_short_term}")

                    period_days_map = {"3개월": 90, "6개월": 180, "1년": 365, "2년": 730, "전체(최대 5년)": None}
                    sel_days = period_days_map.get(period_choice, default_days)
                    if sel_days is None:
                        p_df = chart_df.copy()
                    else:
                        f_start = max(chart_df.index[0], chart_df.index[-1] - timedelta(days=sel_days))
                        p_df = chart_df[chart_df.index >= f_start].copy()
                        if p_df.empty:
                            p_df = chart_df.tail(60).copy()

                    fig = make_subplots(
                        rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.56, 0.21, 0.23],
                        vertical_spacing=0.05,
                        subplot_titles=("주가 · 이동평균선", "RSI (14)", "거래량")
                    )
                    if show_bb and 'BB_Upper' in p_df.columns and 'BB_Lower' in p_df.columns:
                        fig.add_trace(go.Scatter(
                            x=p_df.index, y=p_df['BB_Upper'], name='BB 상단',
                            line=dict(color='rgba(100, 149, 237, 0.45)', width=1, dash='dot'),
                            showlegend=False
                        ), row=1, col=1)
                        fig.add_trace(go.Scatter(
                            x=p_df.index, y=p_df['BB_Lower'], name='볼린저 밴드',
                            line=dict(color='rgba(100, 149, 237, 0.45)', width=1, dash='dot'),
                            fill='tonexty', fillcolor='rgba(100, 149, 237, 0.12)'
                        ), row=1, col=1)
                    fig.add_trace(go.Candlestick(
                        x=p_df.index, open=p_df['Open'], high=p_df['High'], low=p_df['Low'], close=p_df['Close'],
                        name='주가',
                        increasing_line_color='#ff3333', increasing_fillcolor='#ff3333',
                        decreasing_line_color='#3366ff', decreasing_fillcolor='#3366ff'
                    ), row=1, col=1)
                    for ma, clr, dash in [('MA20', '#FFA726', 'solid'), ('MA60', '#26A69A', 'solid'), ('MA200', '#AB47BC', 'dot')]:
                        if ma in p_df.columns:
                            fig.add_trace(go.Scatter(x=p_df.index, y=p_df[ma], name=ma, line=dict(color=clr, width=1.2, dash=dash)), row=1, col=1)
                    if show_sr:
                        if sup > 0:
                            fig.add_hline(
                                y=sup, line_dash="dash", line_color="#26A69A", line_width=1.2,
                                annotation_text=f"지지 {sup:,.{decimals}f}", annotation_position="bottom right",
                                row=1, col=1
                            )
                        if res > 0:
                            fig.add_hline(
                                y=res, line_dash="dash", line_color="#EF5350", line_width=1.2,
                                annotation_text=f"저항 {res:,.{decimals}f}", annotation_position="top right",
                                row=1, col=1
                            )

                    fig.add_trace(go.Scatter(x=p_df.index, y=p_df['RSI'], name='RSI', line=dict(color='#00BFFF', width=1.6), showlegend=False), row=2, col=1)
                    fig.add_hline(y=70, line_dash="dot", line_color="rgba(239, 83, 80, 0.65)", line_width=1, row=2, col=1)
                    fig.add_hline(y=30, line_dash="dot", line_color="rgba(66, 165, 245, 0.65)", line_width=1, row=2, col=1)

                    colors = ['#ff3333' if c >= o else '#3366ff' for c, o in zip(p_df['Close'], p_df['Open'])]
                    fig.add_trace(go.Bar(x=p_df.index, y=p_df['Volume'], name='거래량', marker_color=colors, showlegend=False), row=3, col=1)
                    if 'Vol_MA20' in p_df.columns:
                        fig.add_trace(go.Scatter(
                            x=p_df.index, y=p_df['Vol_MA20'], name='20일 평균거래량',
                            line=dict(color='#FFA726', width=1.2, dash='dot')
                        ), row=3, col=1)

                    fig.update_layout(
                        height=600,
                        margin=dict(t=46, b=12, l=8, r=8),
                        hovermode='x unified',
                        showlegend=True,
                        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, font=dict(size=11)),
                        dragmode=False,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)'
                    )
                    fig.update_xaxes(rangeslider=dict(visible=False), fixedrange=True, showgrid=True, gridcolor='rgba(128,128,128,0.16)')
                    fig.update_yaxes(fixedrange=True, showgrid=True, gridcolor='rgba(128,128,128,0.16)')
                    fig.update_yaxes(range=[0, 100], row=2, col=1)
                    if is_short_term:
                        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

                    ofig = None
                    if 'OBV' in p_df.columns:
                        obv_ma_col = 'OBV_MA10' if is_short_term else 'OBV_MA20'
                        ofig = go.Figure()
                        ofig.add_trace(go.Scatter(
                            x=p_df.index, y=p_df['OBV'], name='OBV',
                            fill='tozeroy', line=dict(color='#9C27B0', width=1.6),
                            fillcolor='rgba(156, 39, 176, 0.14)'
                        ))
                        if obv_ma_col in p_df.columns:
                            ofig.add_trace(go.Scatter(
                                x=p_df.index, y=p_df[obv_ma_col], name=obv_ma_col,
                                line=dict(color='#FFA726', width=1.4, dash='dot')
                            ))
                        ofig.update_layout(
                            height=360,
                            margin=dict(t=36, b=12, l=8, r=8),
                            hovermode='x unified',
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
                            dragmode=False,
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)'
                        )
                        ofig.update_xaxes(fixedrange=True, showgrid=True, gridcolor='rgba(128,128,128,0.16)')
                        ofig.update_yaxes(fixedrange=True, showgrid=True, gridcolor='rgba(128,128,128,0.16)')
                        if is_short_term:
                            ofig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

                    c_chart1, c_chart2 = st.tabs(["🕯️ 캔들 & RSI/거래량", "🌊 OBV 누적 자금 흐름"])
                    with c_chart1:
                        st.plotly_chart(fig, use_container_width=True, config=chart_config)
                    with c_chart2:
                        if ofig:
                            st.plotly_chart(ofig, use_container_width=True, config=chart_config)
                        else:
                            st.info("OBV 데이터를 불러올 수 없습니다.")
                    
                    md_curr_ui = currency.replace('$', r'\$')
                    sup_txt = f"{sup:,.{decimals}f} {md_curr_ui}" if sup > 0 else "⚠️ 신저가 (지지선 미확인)"
                    res_txt = "✨ 신고가 (저항 없음)" if res == 0 else (f"{res:,.{decimals}f} {md_curr_ui}" if res > 0 else "데이터 부족")
                    st.caption(f"🛡️ **주요 지지선:** {sup_txt} &nbsp;|&nbsp; 🚧 **주요 저항선:** {res_txt}")

                # --- TAB 2: 6대 지표 정밀 진단 & 리포트 ---
                with tab_indicator:
                    st.markdown("#### 🔬 6대 보조지표 정밀 진단")
                    st.caption("💡 각 지표 카드의 '? 원리' 버튼을 클릭하면 초보자도 쉽게 이해할 수 있는 해석 가이드가 열립니다.")
                    desc = {
                        "ADX 추세강도": """주가의 상승/하락 방향과 무관하게 **'추세 자체의 강도(쏠림의 세기)'**를 측정합니다.

• **20 미만**: 횡보/박스권  
• **25 이상**: 유의미한 추세 형성 구간""",
                        "상대 거래량": """직전 평균 거래량 대비 당일의 **'시장 관심 집중도'**를 측정합니다.

• **평소 대비 150% 이상**: 주요 변곡점 및 돌파 시도의 신호""",
                        "OBV 누적": """주가 변동과 함께 움직이는 **'거래량의 누적 흐름'**을 추적합니다.

• **주가와 OBV 방향의 불일치(다이버전스)**를 통해 추세 전환 가능성 포착""",
                        "RSI 강도": """주가의 최근 상승폭과 하락폭을 비교한 **'단기 가격 탄력성(과열/침체) 지표'**입니다.

• **70 이상**: 과매수 권역  
• **30 이하**: 과매도 권역""",
                        "MACD 흐름": """단기·장기 이동평균선의 수렴과 확산을 이용한 **'추세의 방향 및 모멘텀 전환 신호'**입니다.

• **골든/데드크로스 및 0선 기준선 돌파**로 추세 방향 파악""",
                        "ATR 변동성": f"""주식의 최근 {'하루' if is_short_term else '한 주'} 평균 움직임인 **'실질 가격 변동폭(원/달러)'**을 나타냅니다.

• **노이즈(일시적 출렁임)에 털리지 않는 객관적 손절/익절 폭 설정**에 활용"""
                    }
                    ind_latest = chart_df.iloc[-1]
                    ind_adx = ind_latest.get('ADX', np.nan)
                    ind_vr = ind_latest.get('Vol_Ratio', np.nan)
                    ind_obv_ma_col = 'OBV_MA10' if is_short_term else 'OBV_MA20'
                    ind_obv = ind_latest.get('OBV', np.nan)
                    ind_obv_ma = ind_latest.get(ind_obv_ma_col, np.nan)
                    ind_rsi = ind_latest.get('RSI', np.nan)
                    ind_macd = ind_latest.get('MACD', np.nan)
                    ind_sig = ind_latest.get('Signal', np.nan)
                    ind_atr = ind_latest.get('ATR', np.nan)

                    ind_cards = [
                        ("ADX 추세강도", "ADX", f"{float(ind_adx):.1f}" if not pd.isna(ind_adx) else "-"),
                        ("상대 거래량", "VOL", f"{float(ind_vr):.0f}%" if not pd.isna(ind_vr) else "-"),
                        ("OBV 누적", "OBV", ("기준선 상회 ▲" if float(ind_obv) > float(ind_obv_ma) else "기준선 하회 ▼") if not pd.isna(ind_obv) and not pd.isna(ind_obv_ma) else "-"),
                        ("RSI 강도", "RSI", f"{float(ind_rsi):.1f}" if not pd.isna(ind_rsi) else "-"),
                        ("MACD 흐름", "MACD", f"{float(ind_macd - ind_sig):+,.{max(decimals, 1)}f}" if not pd.isna(ind_macd) and not pd.isna(ind_sig) else "-"),
                        ("ATR 변동성", "ATR", f"{float(ind_atr):,.{decimals}f} {currency}" if not pd.isna(ind_atr) else "-"),
                    ]
                    for idx_row in range(0, len(ind_cards), 2):
                        row_cols = st.columns(2)
                        for col_obj, (label, key, val_summary) in zip(row_cols, ind_cards[idx_row:idx_row + 2]):
                            with col_obj:
                                with st.container(border=True):
                                    h_col, p_col = st.columns([0.74, 0.26], vertical_alignment="center")
                                    h_col.markdown(
                                        f'<div class="sm-ind-head">'
                                        f'<span class="sm-ind-title">{html.escape(label)}</span>'
                                        f'<span class="sm-ind-val">{html.escape(val_summary)}</span>'
                                        f'</div>',
                                        unsafe_allow_html=True
                                    )
                                    with p_col.popover("? 원리", use_container_width=True):
                                        st.markdown(desc.get(label, '설명 없음'))
                                    st.markdown(comments.get(key, '데이터 없음'))

                    st.divider()
                    st.markdown("#### 🤖 StockMap AI 종합 심층 의견")
                    with st.container(border=True):
                        st.markdown(comments.get('AI'))

                # --- TAB 3: 통계적 백테스트 & 시뮬레이터 ---
                with tab_backtest:
                    market_ctx_dict = {
                        'regime': regime_label,
                        'patterns': pts,
                        'bullish_div': bullish_div,
                        'is_falling_knife': is_falling_knife,
                        'is_short_term': is_short_term,
                        'matched_setups': comments.get('matched_setups', [])
                    }
                    matched_key, matched_stats = match_current_setup(market_ctx_dict, patterns=pts)

                    sim_default_type = matched_key or "AUTO"
                    setup_options = ["AUTO"] + list(SETUP_NAMES.keys())
                    default_idx = setup_options.index(sim_default_type) if sim_default_type in setup_options else 0
                    if matched_key:
                        st.markdown(f"#### 🎯 감지된 셋업: **[{SETUP_NAMES.get(matched_key, matched_key)}]**")
                    else:
                        st.info("현재 공통 판정 조건을 충족한 셋업이 없습니다. 아래에서는 과거 종합 반등 셋업을 탐색할 수 있습니다.")
                    st.caption("기존 시장 평균 승률은 산출 근거가 확인되지 않아 표시하지 않습니다. 아래 종목별 계산 결과를 확인하세요.")

                    c_sim1, c_sim2 = st.columns([0.65, 0.35], vertical_alignment="bottom")
                    with c_sim1:
                        sim_setup_type = st.selectbox(
                            "검증할 셋업 선택",
                            options=setup_options,
                            index=default_idx,
                            format_func=lambda k: "종합 반등 셋업 (전체 신호)" if k == "AUTO" else SETUP_NAMES.get(k, k),
                            key=f"sel_sim_setup_{ticker_symbol}_{is_short_term}"
                        )
                    with c_sim2:
                        use_real_cost = st.checkbox(
                            "익일 시가·비용(0.3%) 반영",
                            value=False,
                            key=f"chk_sim_cost_{ticker_symbol}_{is_short_term}"
                        )
                    sim_setup_name = "종합 반등 셋업" if sim_setup_type == "AUTO" else SETUP_NAMES.get(sim_setup_type, sim_setup_type)

                    # 인터랙티브 종목별 실전 시뮬레이션
                    with st.expander(f"🎯 이 종목에서의 [{sim_setup_name}] 과거 신호 성과 계산", expanded=True):
                        entry_mode = "next_open" if use_real_cost else "close"
                        cost_pct = 0.3 if use_real_cost else 0.0
                        if use_real_cost:
                            st.caption(f"'{display_name}'의 과거 전체 차트(최대 5년)에서 신호 익일 시가에 진입하고 왕복 거래비용 0.3%를 차감한 성과입니다.")
                        else:
                            st.caption(f"'{display_name}'의 과거 전체 차트(최대 5년)에서 발생한 동일 조건의 신호 성과를 계산합니다. 신호 확정 종가에 진입한 가정이며 비용·슬리피지 미반영, 중복 보유 기간을 포함한 신호별 통계입니다.")
                        sim_btn = st.button("🚀 과거 신호 성과 계산 실행", key="btn_run_sim", use_container_width=True)
                        sim_cache_key = f"sim_v{SIGNAL_VERSION}_{data_fingerprint}_{ticker_symbol}_{sim_setup_type}_{is_short_term}_{entry_mode}_{cost_pct}_{last_date_str}"

                        if sim_btn:
                            with st.spinner("⏳ 과거 전체 차트 스캔 및 타점 역추적 시뮬레이션 중..."):
                                sim_result = run_stock_backtest(chart_df, setup_type=sim_setup_type, hold_days=20, is_short_term=is_short_term, entry_mode=entry_mode, cost_pct=cost_pct)
                                st.session_state[sim_cache_key] = sim_result

                        if sim_cache_key in st.session_state:
                            sim_res = st.session_state[sim_cache_key]
                            if 'error' in sim_res:
                                st.warning(sim_res['error'])
                            elif sim_res.get('total_trades', 0) == 0:
                                st.info(sim_res.get('message', '타점이 포착되지 않았습니다.'))
                            else:
                                if sim_res.get('is_small_sample'):
                                    st.warning(f"⚠️ 표본 수가 {sim_res['total_trades']}회(10회 미만)로 적어 통계적 유의성이 낮습니다. 참고 지표로만 활용하세요.")
                                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                                indep = sim_res.get('independent_trades', sim_res['total_trades'])
                                sc1.metric("과거 총 타점", f"{sim_res['total_trades']} 회", f"독립 신호 {indep}회", delta_color="off")
                                sc2.metric("과거 신호 승률", f"{sim_res['win_rate']}%", f"{sim_res['win_trades']}승 {sim_res['loss_trades']}패", delta_color="off")
                                sc3.metric("평균 수익률", f"{sim_res['avg_return']:+.2f}%")
                                pf_disp = "손실 없음" if sim_res.get('loss_trades', 0) == 0 else f"{sim_res['profit_factor']} : 1"
                                sc4.metric("손익비", pf_disp)
                                sc5.metric("평균 최대낙폭(MAE)", f"-{sim_res.get('avg_mae', 0.0)}%")

                                if 'recent_trades' in sim_res and sim_res['recent_trades']:
                                    hold_label = "20거래일" if is_short_term else "20주"
                                    st.markdown(f"##### 📋 최근 과거 타점 상세 내역 ({hold_label} 보유 기준)")
                                    trades_desc = sim_res['recent_trades']
                                    trade_x = [t['entry_date'] for t in trades_desc]
                                    trade_y = [t['return_pct'] for t in trades_desc]
                                    trade_clrs = ['#EF5350' if val >= 0 else '#42A5F5' for val in trade_y]
                                    tfig = go.Figure(data=[go.Bar(
                                        x=trade_x, y=trade_y, marker_color=trade_clrs,
                                        text=[f"{val:+.1f}%" for val in trade_y], textposition='outside'
                                    )])
                                    tfig.add_hline(y=0, line_width=1, line_color='rgba(128,128,128,0.45)')
                                    tfig.update_layout(
                                        height=220,
                                        margin=dict(t=20, b=10, l=8, r=8),
                                        dragmode=False,
                                        paper_bgcolor='rgba(0,0,0,0)',
                                        plot_bgcolor='rgba(0,0,0,0)',
                                        yaxis_title="수익률(%)"
                                    )
                                    tfig.update_xaxes(fixedrange=True, type='category')
                                    tfig.update_yaxes(fixedrange=True, showgrid=True, gridcolor='rgba(128,128,128,0.16)')
                                    st.plotly_chart(tfig, use_container_width=True, config=chart_config)

                                    trade_rows = []
                                    for t in trades_desc:
                                        trade_rows.append({
                                            '진입일': t['entry_date'],
                                            '진입가': f"{t['entry_price']:,.{decimals}f} {currency}",
                                            '청산일': t['exit_date'],
                                            '청산가': f"{t['exit_price']:,.{decimals}f} {currency}",
                                            '수익률': f"{t['return_pct']:+.2f}%",
                                            '최대반등(MFE)': f"+{t['mfe_pct']}%",
                                            '최대낙폭(MAE)': f"-{t['mae_pct']}%",
                                            '결과': "✅ 승리" if t['is_win'] else "❌ 패배"
                                        })
                                    st.dataframe(pd.DataFrame(trade_rows), use_container_width=True, hide_index=True)

                # --- TAB 4: 월가 AI RAG 심층 리포트 ---
                with tab_rag:
                    st.markdown("#### 🧠 월가 수석 애널리스트 RAG 심층 진단")
                    st.caption("전문 트레이딩 지식 베이스(캔들 역학, 볼린저, 다이버전스, 리스크 관리)를 실시간 검색(RAG)하여 Gemini AI가 종합 분석합니다.")
                    
                    rag_cache_key = f"rag_report_v{SIGNAL_VERSION}_{data_fingerprint}_{ticker_symbol}_{is_short_term}_{last_date_str}"
                    c_btn_l, c_btn_r = st.columns([0.32, 0.68], vertical_alignment="center")
                    with c_btn_l:
                        gen_btn = st.button("🚀 AI 심층 리포트 생성", key="btn_rag_report", type="primary", use_container_width=True)
                    with c_btn_r:
                        if not user_gemini_key:
                            st.caption("💡 사이드바의 'Gemini AI 설정'에 무료 API Key를 입력하시면 즉시 분석 가능합니다.")

                    if gen_btn:
                        with st.spinner("📚 전문 지식 베이스 검색 및 월가 수석 애널리스트 리포트 작성 중..."):
                            last_row = chart_df.iloc[-1]
                            obv_ma_col = 'OBV_MA10' if is_short_term else 'OBV_MA20'
                            obv_rising_val = None
                            if obv_ma_col in last_row and not pd.isna(last_row[obv_ma_col]) and not pd.isna(last_row.get('OBV', np.nan)):
                                obv_rising_val = bool(last_row['OBV'] > last_row[obv_ma_col])
                            stock_info_dict = {
                                'name': display_name.split(' (')[0],
                                'code': ticker_symbol,
                                'current_price': cur_price,
                                'currency': currency,
                                'decimals': decimals,
                                'quant_score': q_score,
                                'support': sup,
                                'resistance': res,
                                'open': float(last_row['Open']) if 'Open' in last_row else cur_price,
                                'high': float(last_row['High']) if 'High' in last_row else cur_price,
                                'low': float(last_row['Low']) if 'Low' in last_row else cur_price,
                                'ma20': float(last_row['MA20']) if 'MA20' in last_row and not pd.isna(last_row['MA20']) else None,
                                'ma60': float(last_row['MA60']) if 'MA60' in last_row and not pd.isna(last_row['MA60']) else None,
                                'ma200': float(last_row['MA200']) if 'MA200' in last_row and not pd.isna(last_row['MA200']) else None,
                                'adx': float(last_row['ADX']) if 'ADX' in last_row and not pd.isna(last_row['ADX']) else None,
                                'plus_di': float(last_row['+DI']) if '+DI' in last_row and not pd.isna(last_row['+DI']) else None,
                                'minus_di': float(last_row['-DI']) if '-DI' in last_row and not pd.isna(last_row['-DI']) else None,
                                'bb_upper': float(last_row['BB_Upper']) if 'BB_Upper' in last_row and not pd.isna(last_row['BB_Upper']) else None,
                                'bb_lower': float(last_row['BB_Lower']) if 'BB_Lower' in last_row and not pd.isna(last_row['BB_Lower']) else None,
                                'bbw': float(last_row['BBW']) if 'BBW' in last_row and not pd.isna(last_row['BBW']) else None,
                                'obv_trend': '상승(유입)' if obv_rising_val is True else ('하락(이탈)' if obv_rising_val is False else '미확인'),
                                'weekly_bullish': weekly_bullish,
                                'rsi': float(last_row['RSI']) if 'RSI' in chart_df.columns and not pd.isna(last_row['RSI']) else 50.0,
                                'macd_diff': float(last_row['MACD'] - last_row['Signal']) if 'MACD' in chart_df.columns and not pd.isna(last_row['MACD']) else 0.0,
                                'vol_ratio': float(last_row['Vol_Ratio']) if 'Vol_Ratio' in chart_df.columns and not pd.isna(last_row['Vol_Ratio']) else 100.0,
                                'atr': float(last_row['ATR']) if 'ATR' in chart_df.columns and not pd.isna(last_row['ATR']) else 0.0,
                                'market_index_label': f"{market_idx_info['name']} {market_idx_info['label']}" if market_idx_info else '미확인',
                                'recommended_weight_pct': rec_weight_pct,
                                'rule_position': pos
                            }
                            market_ctx_dict = {
                                'regime': regime_label,
                                'patterns': pts,
                                'bullish_div': bullish_div,
                                'is_falling_knife': is_falling_knife,
                                'is_bull_trap': comments.get('is_bull_trap_raw', False),
                                'is_bear_trap': comments.get('is_bear_trap_raw', False),
                                'weekly_bullish': weekly_bullish,
                                'is_short_term': is_short_term,
                                'matched_setups': comments.get('matched_setups', [])
                            }
                            api_key_to_use = user_gemini_key if user_gemini_key else None
                            rag_result = generate_rag_analyst_report(stock_info_dict, market_ctx_dict, api_key=api_key_to_use)
                            st.session_state[rag_cache_key] = rag_result

                    if rag_cache_key in st.session_state:
                        rag_md = st.session_state[rag_cache_key]
                        dl_col1, dl_col2 = st.columns([0.75, 0.25], vertical_alignment="center")
                        dl_col1.caption("📄 생성된 리포트를 마크다운(.md) 파일로 저장할 수 있습니다.")
                        dl_col2.download_button(
                            "📥 리포트 다운로드 (.md)",
                            data=rag_md.encode('utf-8'),
                            file_name=f"StockMap_{ticker_symbol}_{last_date_str}.md",
                            mime="text/markdown",
                            key=f"btn_dl_rag_{ticker_symbol}_{is_short_term}",
                            use_container_width=True
                        )
                        with st.container(border=True):
                            st.markdown(rag_md)
    else:
        st.markdown(
            '<div class="sm-welcome-hero">'
            '<div class="sm-welcome-title">📈 StockMap — 퀀트 차트 · 수급 · 백테스트 통합 분석</div>'
            '<div class="sm-welcome-sub">좌측 사이드바에서 국내외 종목을 검색하거나, 아래 인기 종목을 클릭해 바로 정밀 진단을 시작하세요.</div>'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown("#### ⚡ 인기 종목 원클릭 바로 분석")
        st.caption("🇰🇷 국내 대표 종목")
        kr_presets = [("삼성전자", "005930"), ("SK하이닉스", "000660"), ("두산에너빌리티", "034020"), ("NAVER", "035420")]
        kr_cols = st.columns(4)
        for col_w, (q_name, q_code) in zip(kr_cols, kr_presets):
            col_w.button(f"📊 {q_name}", key=f"quick_kr_{q_code}", use_container_width=True, on_click=on_recent_click, args=(q_name,))

        st.caption("🇺🇸 미국 대표 종목")
        us_presets = [("NVDA", "NVDA"), ("AAPL", "AAPL"), ("TSLA", "TSLA"), ("MSFT", "MSFT")]
        us_cols = st.columns(4)
        for col_w, (u_name, u_code) in zip(us_cols, us_presets):
            col_w.button(f"🌎 {u_name}", key=f"quick_us_{u_code}", use_container_width=True, on_click=on_recent_click, args=(u_code,))

        st.divider()
        st.markdown("#### 🧭 StockMap 3대 핵심 기능")
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            with st.container(border=True):
                st.markdown("##### 📊 단일 종목 심층 분석")
                st.caption("국면 히스테리시스·ATR 손절/비중·지지/저항·5년 백테스트와 RAG AI 리포트를 한 화면에서 제공합니다.")
                st.caption("👈 왼쪽 검색창에 종목명이나 티커를 입력하세요.")
        with f_col2:
            with st.container(border=True):
                st.markdown("##### 💎 세력 매집 급등전야 포착")
                st.caption("바닥권 이평 수렴·거래량 폭증 매집봉·외인/기관 20일 누적·최근 5일 이탈까지 4단계 퀀트로 발굴합니다.")
                st.button(
                    "💎 스캐너 열기 →",
                    key="home_go_smart",
                    use_container_width=True,
                    on_click=on_nav_menu_click,
                    args=("💎 세력 매집 급등전야 포착",)
                )
        with f_col3:
            with st.container(border=True):
                st.markdown("##### 🎯 200일선 눌림목 포착")
                st.caption("200일 장기 생명선 우상향 종목 중 -3%~+4% 구간 눌림 지지 후 5일선 돌파 반등을 자동 탐지합니다.")
                st.button(
                    "🎯 스캐너 열기 →",
                    key="home_go_ma200",
                    use_container_width=True,
                    on_click=on_nav_menu_click,
                    args=("🎯 200일선 눌림목 포착",)
                )

elif app_menu == "💎 세력 매집 급등전야 포착":
    st.subheader("💎 세력 매집 급등전야 발굴 스캐너")
    st.markdown("주가 폭등 직전, 바닥권에서 대량 수급과 함께 은밀히 물량을 매집 중인 종목을 **4단계 복합 퀀트 알고리즘**으로 포착합니다.")

    with st.expander("📖 **[필독] 세력 매집 4단계 정밀 알고리즘 기준 상세**", expanded=False):
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("""
            **🛡️ Phase 1. 기본 건전성 및 유동성 필터**
            - **시가총액**: 최소 1,000억 원 이상
            - **제외 대상**: 관리종목, 투자주의/환기/경고/위험/거래정지 종목
            - **상품 제외**: ETF, ETN, SPAC(스팩), 리츠(REITs), 우선주 배제
            - **최소 유동성**: 최근 20영업일 평균 거래대금 10억 원 이상

            **📐 Phase 2. 가격 위치 및 이평선 수렴 조건**
            - **장기 바닥권**: 현재 종가가 최근 1년(250영업일) 최저가 대비 **+40%~+45% 이하** (고점 설거지 패턴 원천 차단)
            - **이평선 수렴**: 20일선(MA20)과 60일선(MA60) 이격도 **±6%~6.5% 이내** 극도 밀집 (에너지 응축)
            - **기간 변동폭 억제**: 최근 20영업일 누적 등락률 **엄격 -5%~+10%, 후보 -5%~+12%** 및 기간 내 고저 변동폭 **30%~35% 이내** (급등락 설거지 차단)
            """)
        with col_p2:
            st.markdown("""
            **🌋 Phase 3. 거래량 폭증 및 매집봉 감지**
            - **평균 거래량 유지**: 최근 20영업일 평균 거래량이 직전 60영업일 대비 유지 (거래정지 해제 직후 제외)
            - **매집봉 조건**: 최근 20영업일 이내 아래 조건을 만족하는 일봉이 발생:
              1. 당일 거래량이 직전 20일 평균 거래량 대비 **250%~300% 이상** 폭증
              2. 전일 대비 **갭하락(-1% 이상) 투매가 아닌** 양봉(또는 윗꼬리 도지)
              3. **가격 방어**: 매집봉 발생 이후 현재까지 종가가 해당 매집봉의 저가를 단 한 번도 하회하지 않을 것

            **🏦 Phase 4. 메이저 수급 강도·지속성 검증**
            - **유의미 수급 기준**: 20영업일 합산 순매수 **3억 원↑**(또는 시총 0.1%↑)이며, 쌍끌이는 외인·기관 각 **1억 원↑**(또는 시총 0.03%↑) 충족 시 `💎 쌍끌이`/`🔥 수급 일치` 부여 (소액 양수는 `⚪ 수급 미미`)
            - **최근 5일 이탈 차단**: 20일 누적이 양수여도 최근 5영업일 합산이 순매도 전환 시 `⚠️ 수급 이탈 주의`로 경고 및 최상단 제외
            """)

    with st.container(border=True):
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            mode_choice = st.radio("매집봉 정밀도 설정", [
                "⚡ 유망 후보 포착 모드 (매집봉 1회 이상 - 조기 발굴)",
                "💎 다이아몬드 엄격 모드 (매집봉 2회 이상 - 정석)"
            ], index=0, help="다이아몬드 엄격 모드는 20일 내 매집봉이 2회 이상 발생한 정석 종목만 찾으며, 유망 후보 모드는 이제 막 첫 매집봉이 터진 초기 종목까지 포착합니다.")
            min_accum = 2 if "2회" in mode_choice else 1

        with c_opt2:
            scope_choice = st.selectbox("스캔 대상 범위 설정 (시가총액 순)", [
                "시총 상위 300개 (초고속 스캔, 약 15초)",
                "시총 상위 600개 (권장 스캔, 약 30초)",
                "시총 1,000억 이상 전종목 (~1,300개, 약 1분)"
            ], index=1)
            if "상위 300개" in scope_choice:
                scan_limit = 300
            elif "상위 600개" in scope_choice:
                scan_limit = 600
            else:
                scan_limit = 0

        scan_run_btn = st.button("🚀 세력 매집 스캐너 가동", type="primary", use_container_width=True)

    cache_key = "smart_money_scan_results_v2"
    if scan_run_btn:
        st.session_state.pop(cache_key, None)
        krx_df = _get_krx_data_safe()
        if krx_df.empty:
            st.error("KRX 종목 데이터를 불러올 수 없습니다.")
        elif not pd.to_numeric(krx_df['Marcap'], errors='coerce').gt(0).any():
            st.error('시가총액 자료가 없어 최소 시총 조건을 검증할 수 없습니다. 목록 조회 후 다시 실행해 주세요.')
        else:
            prog_bar = st.progress(0)
            status_txt = st.empty()
            with st.spinner("⏳ 세력 매집 알고리즘 고속 병렬 스캔 중..."):
                res_df = scan_smart_money_stocks(
                    krx_df, 
                    scan_scope=scan_limit, 
                    min_accum_candles=min_accum,
                    progress_bar=prog_bar,
                    status_text=status_txt
                )
            prog_bar.empty()
            status_txt.empty()
            st.session_state[cache_key] = res_df
            st.session_state["smart_money_mode_used"] = mode_choice

    if cache_key in st.session_state:
        df_results = st.session_state[cache_key]
        used_mode = st.session_state.get("smart_money_mode_used", "")
        st.divider()
        scan_summary = df_results.attrs.get('scan_summary', {})
        if scan_summary:
            st.caption(f"스캔 대상 {scan_summary['total']}개 · 조회/분석 성공 {scan_summary['succeeded']}개 · 실패 {scan_summary['failed']}개")
            if scan_summary['failed']:
                st.warning('일부 종목의 조회 또는 분석에 실패했습니다. 실패한 종목은 조건 불일치로 간주하지 않으며 결과에서 제외됩니다.')
                with st.expander('조회/분석 실패 종목 확인'):
                    st.dataframe(pd.DataFrame(scan_summary['errors']), hide_index=True)
        if not df_results.empty:
            smart_count = len(df_results[df_results['has_smart_money']])
            st.success(f"🎉 **총 {len(df_results)}개**의 세력 매집 유력 종목이 포착되었습니다! (이 중 **{smart_count}개** 종목은 외인+기관 메이저 수급까지 일치)")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("총 포착 종목", f"{len(df_results)} 개")
            with m2:
                st.metric("🔥 수급 일치 종목", f"{smart_count} 개")
            with m3:
                avg_vol_g = df_results['vol_growth'].mean()
                st.metric("평균 거래량 수준(60일 대비)", f"{avg_vol_g:.0f}%")
            with m4:
                avg_low_p = df_results['pct_from_low'].mean()
                st.metric("평균 1년 저가대비", f"+{avg_low_p:.1f}%")

            # 테이블 표시용 복사본
            display_df = df_results.copy()
            has_amt_col = 'smart_money_amount_eok' in display_df.columns
            has_recent5_col = 'recent5_amount_eok' in display_df.columns
            rename_map = {
                'badge': '수급 판정',
                'name': '종목명',
                'code': '종목코드',
                'current_price': '현재가',
                'pct_from_low': '1년저가대비',
                'ma_disp': '이평이격',
                'cum_ret': '20일등락률',
                'vol_growth': '거래량비율(60일대비)',
                'accum_dates_str': '매집봉 일자(폭증률)',
                'frgn_sum': '외인순매수(20일)',
                'inst_sum': '기관순매수(20일)',
                'total_smart_money': '합산순매수'
            }
            if has_amt_col:
                rename_map['smart_money_amount_eok'] = '추정순매수금'
            if has_recent5_col:
                rename_map['recent5_amount_eok'] = '최근5일 수급'
            display_df = display_df.rename(columns=rename_map)

            display_df['현재가'] = display_df['현재가'].apply(lambda x: f"{x:,} 원")
            display_df['1년저가대비'] = display_df['1년저가대비'].apply(lambda x: f"+{x:.1f}%")
            display_df['이평이격'] = display_df['이평이격'].apply(lambda x: f"{x:.1f}%")
            display_df['20일등락률'] = display_df['20일등락률'].apply(lambda x: f"{x:+.1f}%")
            display_df['거래량비율(60일대비)'] = display_df['거래량비율(60일대비)'].apply(lambda x: f"{x:.0f}%")
            display_df['외인순매수(20일)'] = display_df['외인순매수(20일)'].apply(lambda x: "미확인" if pd.isna(x) else f"{x:+,.0f} 주")
            display_df['기관순매수(20일)'] = display_df['기관순매수(20일)'].apply(lambda x: "미확인" if pd.isna(x) else f"{x:+,.0f} 주")
            display_df['합산순매수'] = display_df['합산순매수'].apply(lambda x: "미확인" if pd.isna(x) else f"{x:+,.0f} 주")
            if has_amt_col:
                display_df['추정순매수금'] = display_df['추정순매수금'].apply(lambda x: "미확인" if pd.isna(x) else f"{x:+,.1f} 억")
            if has_recent5_col:
                display_df['최근5일 수급'] = display_df['최근5일 수급'].apply(lambda x: "미확인" if pd.isna(x) else f"{x:+,.1f} 억")

            cols_order = [
                '수급 판정', '종목명', '종목코드', '현재가',
                '1년저가대비', '이평이격', '20일등락률', '거래량비율(60일대비)',
                '매집봉 일자(폭증률)', '합산순매수'
            ]
            if has_amt_col:
                cols_order.append('추정순매수금')
            if has_recent5_col:
                cols_order.append('최근5일 수급')
            cols_order.extend(['외인순매수(20일)', '기관순매수(20일)'])

            f_col1, f_col2 = st.columns([0.7, 0.3], vertical_alignment="bottom")
            with f_col1:
                badge_filter = st.selectbox(
                    "수급 등급 필터",
                    ["전체 보기 (기본)", "💎·🔥 메이저 수급 일치만", "⚠️ 수급 이탈 제외"],
                    index=0,
                    key="smart_money_badge_filter"
                )
            if badge_filter == "💎·🔥 메이저 수급 일치만":
                filtered_display_df = display_df[display_df['수급 판정'].astype(str).str.contains('💎|🔥', regex=True)]
            elif badge_filter == "⚠️ 수급 이탈 제외":
                filtered_display_df = display_df[~display_df['수급 판정'].astype(str).str.contains('이탈', regex=False)]
            else:
                filtered_display_df = display_df

            with f_col2:
                st.download_button(
                    "📥 CSV 다운로드",
                    data=filtered_display_df[cols_order].to_csv(index=False).encode('utf-8-sig'),
                    file_name=f"stockmap_smart_money_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    key="btn_dl_smart_csv",
                    use_container_width=True
                )

            if filtered_display_df.empty:
                st.info("선택하신 수급 등급 필터에 해당하는 종목이 없습니다. 필터를 '전체 보기 (기본)'으로 변경해 보세요.")
            else:
                st.dataframe(filtered_display_df[cols_order], use_container_width=True, hide_index=True)
                st.caption("수급 판정 범례: 💎 외인·기관 쌍끌이 | 🔥 메이저 수급 일치 | ⚪ 수급 미미·미확인 | ⚠️ 수급 이탈 주의(최근 5일 순매도)")

            # 포착 종목 즉시 정밀 진단 이동 편의 기능
            with st.container(border=True):
                st.markdown("#### 🔎 포착 종목 6대 지표 & 종합 차트 즉시 열람")
                st.caption("선택한 종목의 정밀 차트와 AI 전략 의견, 백테스트 승률을 바로 조회합니다.")
                c_sel, c_go = st.columns([0.75, 0.25], vertical_alignment="bottom")
                with c_sel:
                    selected_stock = st.selectbox(
                        "종목 선택",
                        options=df_results['code'].tolist(),
                        format_func=lambda c: f"{df_results[df_results['code']==c]['name'].iloc[0]} ({c}) - {df_results[df_results['code']==c]['badge'].iloc[0]}"
                    )
                with c_go:
                    st.button(
                        "📊 해당 종목 분석하기", 
                        key="btn_go_analysis", 
                        on_click=on_go_analysis_click, 
                        args=(selected_stock,), 
                        use_container_width=True
                    )

        else:
            if scan_summary.get('total', 0) and scan_summary.get('succeeded') == 0:
                st.error('모든 종목의 조회/분석에 실패해 스캔 결과를 판단할 수 없습니다. 데이터 연결을 확인한 뒤 다시 시도해 주세요.')
            elif scan_summary and scan_summary['total'] == 0:
                st.warning('시가총액 및 종목 제외 조건을 통과한 스캔 대상이 없습니다.')
            else:
                st.info(f"조회/분석에 성공한 종목 중 선택하신 조건({used_mode})에 일치하는 종목이 없습니다.")

elif app_menu == "🎯 200일선 눌림목 포착":
    st.subheader("🎯 200일선 철벽 방어 우량주 스캐너")
    st.markdown("대형 우량주의 장기 우상향 추세(MA200) 속 200일선 핵심 지지 및 5일선 골든크로스 반등 종목을 찾아냅니다.")
    with st.expander("📖 **[필독] 200일선 눌림목 포착 기준 상세**", expanded=False):
        st.markdown("""
        - **장기 추세**: 200일 이동평균선(MA200)이 10영업일 전 대비 우상향 중이며 현재 종가가 200일선 위에 안착
        - **핵심 지지**: 최근 1~2영업일 저가가 200일선 대비 **-3% ~ +4%** 구간까지 눌려 방어 확인
        - **반등 트리거**: 당일 양봉이면서 5일선 회복/상향 돌파 및 거래량이 직전 20일 평균의 **80% 이상** 유지 (투매 봉 제외)
        """)
    ma200_cache_key = "ma200_scan_results_v1"
    with st.container(border=True):
        c_m200_1, c_m200_2 = st.columns([0.65, 0.35], vertical_alignment="bottom")
        with c_m200_1:
            scan_lim = st.selectbox("스캔 범위 설정 (시총 상위)", [100, 200, 300], index=1)
        with c_m200_2:
            ma200_run_btn = st.button("🚀 스캐너 작동", type="primary", use_container_width=True)
    if ma200_run_btn:
        st.session_state.pop(ma200_cache_key, None)
        st.session_state[ma200_cache_key] = scan_200_pullback(top_n=scan_lim)

    if ma200_cache_key in st.session_state:
        res_df = st.session_state[ma200_cache_key]
        st.divider()
        scan_summary = res_df.attrs.get('scan_summary', {})
        if scan_summary:
            st.caption(f"스캔 대상 {scan_summary['total']}개 · 조회/분석 성공 {scan_summary['succeeded']}개 · 실패 {scan_summary['failed']}개")
            if scan_summary['failed']:
                st.warning('일부 종목 조회에 실패했습니다. 실패한 종목은 결과에서 제외됩니다.')
                with st.expander('조회/분석 실패 종목 확인'):
                    st.dataframe(pd.DataFrame(scan_summary['errors']), hide_index=True)
        if not res_df.empty:
            st.success(f"🎉 {len(res_df)}개의 종목을 포착했습니다.")

            def _safe_pct(val):
                try:
                    return float(str(val).replace('%', '').replace('+', '').strip())
                except Exception:
                    return np.nan

            disp_vals = res_df['200일선 이격도'].apply(_safe_pct) if '200일선 이격도' in res_df.columns else pd.Series(dtype=float)
            chg_vals = res_df['당일 등락률'].apply(_safe_pct) if '당일 등락률' in res_df.columns else pd.Series(dtype=float)
            k200_1, k200_2, k200_3 = st.columns(3)
            k200_1.metric("총 포착 종목", f"{len(res_df)} 개")
            k200_2.metric("평균 200일선 이격도", f"{disp_vals.mean():+.1f}%" if not disp_vals.dropna().empty else "-")
            k200_3.metric("평균 당일 등락률", f"{chg_vals.mean():+.2f}%" if not chg_vals.dropna().empty else "-")

            disp_df = res_df.copy()
            if '현재가' in disp_df.columns:
                disp_df['현재가'] = disp_df['현재가'].apply(lambda x: f"{x:,} 원" if isinstance(x, (int, float)) else str(x))
            if '200일선' in disp_df.columns:
                disp_df['200일선'] = disp_df['200일선'].apply(lambda x: f"{x:,} 원" if isinstance(x, (int, float)) else str(x))

            dl_m1, dl_m2 = st.columns([0.72, 0.28], vertical_alignment="bottom")
            dl_m1.caption("200일선 우상향 지지 후 5일선 반등에 성공한 우량주 목록입니다.")
            dl_m2.download_button(
                "📥 CSV 다운로드",
                data=disp_df.to_csv(index=False).encode('utf-8-sig'),
                file_name=f"stockmap_ma200_pullback_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="btn_dl_ma200_csv",
                use_container_width=True
            )
            st.dataframe(disp_df, use_container_width=True, hide_index=True)

            if '종목코드' in res_df.columns and '종목명' in res_df.columns:
                with st.container(border=True):
                    st.markdown("#### 🔎 포착 종목 정밀 차트 즉시 열람")
                    c_sel2, c_go2 = st.columns([0.75, 0.25], vertical_alignment="bottom")
                    with c_sel2:
                        sel_200 = st.selectbox(
                            "종목 선택",
                            options=res_df['종목코드'].tolist(),
                            format_func=lambda c: f"{res_df[res_df['종목코드']==c]['종목명'].iloc[0]} ({c})",
                            key="sel_ma200_stock"
                        )
                    with c_go2:
                        st.button(
                            "📊 해당 종목 분석하기",
                            key="btn_go_ma200_analysis",
                            on_click=on_go_analysis_click,
                            args=(sel_200,),
                            use_container_width=True
                        )
        else:
            st.warning("조건에 일치하는 종목이 없습니다.")
