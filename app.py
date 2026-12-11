import csv
import gzip
import io
import json
import os
import re
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="AI SEO Audit Studio", page_icon="🔍", layout="wide")

KEY_FILE = ".gemini_api_key"
AUTO_OPTION = "⚡ Auto (Lowest Cost & Available)"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/xml,text/xml,text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

if "retired_models" not in st.session_state:
    st.session_state["retired_models"] = set()


# -----------------------------
# Pydantic Schemas for Gemini
# -----------------------------
class PageAuditResult(BaseModel):
    verdict: str = Field(
        description="One of: Keep & Polish, Major Refresh Needed, Consolidate/Merge, Intent Mismatch, Strong Performer"
    )
    priority: str = Field(description="High, Medium, or Low")
    intent_analysis: str = Field(
        description="Whether the page content matches what searchers actually want."
    )
    why_performing_this_way: str = Field(
        description="Clear explanation grounded in the page content and metrics."
    )
    recommended_titles: List[str] = Field(
        description="3 compelling, SEO-friendly title tag ideas under 60 characters."
    )
    recommended_meta_description: str = Field(
        description="1 high-CTR meta description under 155 characters."
    )
    missing_subtopics_and_h2s: List[str] = Field(
        description="Specific H2 sections, questions, or topics missing from the page."
    )
    action_checklist: List[str] = Field(
        description="Concrete, prioritized edits to improve rankings and engagement."
    )


class ContentOpportunity(BaseModel):
    topic_title: str = Field(description="Suggested article or landing page title.")
    target_keywords: List[str] = Field(description="Cluster of related GSC queries.")
    search_intent: str = Field(
        description="Informational, Commercial, Transactional, or Navigational"
    )
    why_opportunity: str = Field(
        description="Why this is a good gap based on impressions/position."
    )
    suggested_h2_outline: List[str] = Field(description="4-6 H2 headings for the brief.")


class ContentGapReport(BaseModel):
    summary: str = Field(description="High-level summary of the site's biggest content gaps.")
    opportunities: List[ContentOpportunity]


# -----------------------------
# Helper Functions
# -----------------------------
def load_saved_key() -> str:
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return ""
    return ""


def save_key(key: str) -> None:
    with open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(key.strip())


def smart_get(url: str, timeout: int = 15) -> tuple[int, str, bytes, str]:
    """Fetch URL with requests first, then Windows curl.exe fallback if WAF drops connection."""
    last_err = ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            return resp.status_code, resp.url, resp.content, ""
        last_err = f"HTTP {resp.status_code}"
        if resp.status_code not in (403, 406, 429):
            return resp.status_code, resp.url, resp.content, last_err
    except Exception as e:
        last_err = str(e)

    # Fallback: Windows built-in curl.exe (uses Windows Schannel/HTTP2)
    try:
        proc = subprocess.run(
            [
                "curl",
                "-sL",
                "--max-time",
                str(timeout),
                "-A",
                HEADERS["User-Agent"],
                "-H",
                f"Accept: {HEADERS['Accept']}",
                "-H",
                f"Accept-Language: {HEADERS['Accept-Language']}",
                "-w",
                "\n__STATUS__:%{http_code}__URL__:%{url_effective}",
                url,
            ],
            capture_output=True,
            timeout=timeout + 3,
        )
        raw = proc.stdout
        marker = b"\n__STATUS__:"
        idx = raw.rfind(marker)
        if idx != -1:
            body = raw[:idx]
            meta = raw[idx + len(marker) :].decode("utf-8", errors="ignore")
            m = re.match(r"(\d+)__URL__:(.*)", meta.strip())
            if m:
                code = int(m.group(1))
                final_u = m.group(2).strip() or url
                if code == 200 and body:
                    return code, final_u, body, ""
                return code, final_u, body, f"HTTP {code}"
        return 0, url, b"", last_err or "Server closed connection."
    except Exception as e:
        return 0, url, b"", str(e)


def extract_version(model_name: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)", model_name)
    return float(m.group(1)) if m else 0.0


def cost_rank_key(model_name: str):
    nl = model_name.lower()
    is_preview = 1 if any(p in nl for p in ["preview", "exp", "latest", "lite-preview"]) else 0

    if "flash-lite" in nl or "lite" in nl:
        tier = 0
    elif "flash" in nl:
        tier = 1
    elif "pro" in nl:
        tier = 2
    else:
        tier = 3

    version = extract_version(nl)
    return (is_preview, tier, -version, nl)


@st.cache_data(ttl=300)
def get_available_models(api_key: str) -> List[str]:
    fallback = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"]
    if not api_key.strip():
        return fallback
    try:
        client = genai.Client(api_key=api_key.strip())
        found = []
        skip_keywords = [
            "embedding",
            "imagen",
            "image",
            "veo",
            "tts",
            "audio",
            "robotics",
            "computer-use",
            "deep-research",
            "live",
            "thinking",
            "banana",
        ]
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            nl = name.lower()
            if "gemini" not in nl:
                continue
            if any(x in nl for x in skip_keywords):
                continue
            actions = getattr(m, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            found.append(name)
        if not found:
            return fallback
        return sorted(list(dict.fromkeys(found)), key=cost_rank_key)
    except Exception:
        return fallback


def generate_with_smart_fallback(
    api_key: str,
    selected_model: str,
    available_models: List[str],
    prompt: str,
    schema_cls,
    temperature: float = 0.2,
):
    client = genai.Client(api_key=api_key)

    if selected_model == AUTO_OPTION:
        candidates = [
            m for m in available_models if m not in st.session_state["retired_models"]
        ]
        if not candidates:
            candidates = available_models
    else:
        candidates = [selected_model]

    attempts_log = []
    busy_models = []
    last_error = None

    for candidate in candidates:
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=temperature,
                ),
            )
            return schema_cls.model_validate_json(response.text), candidate
        except Exception as e:
            last_error = e
            err_str = str(e)
            if "API_KEY_INVALID" in err_str or "401" in err_str or "403" in err_str:
                raise e
            if "404" in err_str or "NOT_FOUND" in err_str:
                st.session_state["retired_models"].add(candidate)
            elif "503" in err_str or "UNAVAILABLE" in err_str:
                busy_models.append(candidate)
            attempts_log.append(f"{candidate}: {err_str[:120]}")

    if busy_models:
        time.sleep(3)
        for candidate in busy_models[:4]:
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=temperature,
                    ),
                )
                return schema_cls.model_validate_json(response.text), candidate
            except Exception as e:
                last_error = e
                attempts_log.append(f"{candidate} (retry): {str(e)[:120]}")

    if selected_model == AUTO_OPTION and attempts_log:
        raise RuntimeError(
            "Google's servers are currently busy across models. Details:\n- "
            + "\n- ".join(attempts_log[-8:])
        )
    raise last_error


def normalize_path(url_or_path: str) -> str:
    if not isinstance(url_or_path, str):
        return "/"
    val = url_or_path.strip()
    if not val:
        return "/"
    if val.startswith("http://") or val.startswith("https://"):
        parsed = urlparse(val)
        path = parsed.path or "/"
    else:
        path = val.split("?")[0].split("#")[0]
    if not path.startswith("/"):
        path = "/" + path
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return path.lower()


def clean_num(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def find_matching_cols(cols: List[str], keywords: List[str]) -> List[str]:
    matches = []
    for c in cols:
        cl = c.lower()
        if any(k in cl for k in keywords):
            matches.append(c)
    return matches


def parse_gsc_csv(df_raw: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = df_raw.copy()
    cols = list(df.columns)

    if kind == "pages":
        key_candidates = find_matching_cols(cols, ["page", "url", "landing"])
        col_label = "Page"
    else:
        key_candidates = find_matching_cols(cols, ["quer", "keyword"])
        col_label = "Query"

    key_col = key_candidates[0] if key_candidates else cols[0]

    clicks_cols = find_matching_cols(cols, ["click"])
    impr_cols = find_matching_cols(cols, ["impression"])
    ctr_cols = find_matching_cols(cols, ["ctr"])
    pos_cols = find_matching_cols(cols, ["position"])

    out = pd.DataFrame()
    out[col_label] = df[key_col].astype(str).str.strip()

    if clicks_cols:
        out["Clicks"] = clean_num(df[clicks_cols[0]])
        if len(clicks_cols) > 1:
            out["Prev_Clicks"] = clean_num(df[clicks_cols[1]])
            out["Clicks_Change_%"] = out.apply(
                lambda r: (
                    ((r["Clicks"] - r["Prev_Clicks"]) / r["Prev_Clicks"] * 100)
                    if r["Prev_Clicks"] > 0
                    else (100.0 if r["Clicks"] > 0 else 0.0)
                ),
                axis=1,
            ).round(1)
    else:
        out["Clicks"] = 0.0

    out["Impressions"] = clean_num(df[impr_cols[0]]) if impr_cols else 0.0
    out["CTR_%"] = clean_num(df[ctr_cols[0]]).round(2) if ctr_cols else 0.0
    out["Avg_Position"] = clean_num(df[pos_cols[0]]).round(1) if pos_cols else 0.0

    if kind == "pages":
        out["Path"] = out["Page"].apply(normalize_path)
    return out


def load_gsc_upload(uploaded_file) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    pages_df, queries_df = None, None
    name = uploaded_file.name.lower()

    if name.endswith(".zip"):
        with zipfile.ZipFile(uploaded_file) as z:
            for member in z.namelist():
                ml = member.lower()
                if ml.endswith(".csv"):
                    with z.open(member) as f:
                        df = pd.read_csv(f)
                        if "page" in ml:
                            pages_df = parse_gsc_csv(df, "pages")
                        elif "quer" in ml:
                            queries_df = parse_gsc_csv(df, "queries")
    elif name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        first_col = str(df.columns[0]).lower()
        if "quer" in first_col or "quer" in name:
            queries_df = parse_gsc_csv(df, "queries")
        else:
            pages_df = parse_gsc_csv(df, "pages")

    return pages_df, queries_df


def load_ga4_csv(uploaded_file) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    raw_bytes = uploaded_file.read()
    text = raw_bytes.decode("utf-8", errors="replace")

    blocks = []
    current_block = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if current_block:
                blocks.append(current_block)
                current_block = []
        else:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)

    best_df = None
    found_title_only = False

    for block in blocks:
        if len(block) < 2:
            continue
        try:
            rows = list(csv.reader(block))
            header = [h.strip() for h in rows[0]]
            header_lower = [h.lower() for h in header]

            has_page_path = any(
                any(k in h for k in ["page path", "landing page", "page location"])
                for h in header_lower
            )
            if not has_page_path:
                if any("page title" in h for h in header_lower):
                    found_title_only = True
                continue

            data_rows = [r for r in rows[1:] if len(r) == len(header)]
            if data_rows:
                best_df = pd.DataFrame(data_rows, columns=header)
                break
        except Exception:
            continue

    if best_df is None:
        if found_title_only:
            return None, (
                "Your GA4 CSV uses **Page Title** instead of **Page URL/Path**. "
                "In GA4 (*Reports -> Engagement -> Pages and screens*), click the small dropdown above the first column, "
                "switch it to **Page path and screen class**, then export CSV again."
            )
        return None, (
            "Could not find a Page URL table in this GA4 CSV (it looks like you uploaded **Reports snapshot**). "
            "In GA4, go to **Reports -> Engagement -> Pages and screens**, switch the first column to **Page path and screen class**, "
            "then click **Share -> Download File -> Download CSV**."
        )

    cols = list(best_df.columns)
    path_cols = find_matching_cols(cols, ["page path", "landing page", "page location"])
    path_col = path_cols[0]

    views_cols = find_matching_cols(cols, ["views", "sessions"])
    users_cols = find_matching_cols(cols, ["active users", "total users", "users"])
    eng_cols = find_matching_cols(cols, ["engagement rate"])
    conv_cols = find_matching_cols(cols, ["key events", "conversions"])

    out = pd.DataFrame()
    out["GA4_Page"] = best_df[path_col].astype(str).str.strip()
    out = out[~out["GA4_Page"].str.lower().isin(["", "nan", "grand total", "totals", "(not set)"])].copy()
    out["Path"] = out["GA4_Page"].apply(normalize_path)

    out["GA4_Views_or_Sessions"] = clean_num(best_df.loc[out.index, views_cols[0]]) if views_cols else 0.0
    out["GA4_Users"] = clean_num(best_df.loc[out.index, users_cols[0]]) if users_cols else 0.0

    if eng_cols:
        eng = clean_num(best_df.loc[out.index, eng_cols[0]])
        if len(eng) > 0 and eng.max() <= 1.0:
            eng = eng * 100.0
        out["Engagement_Rate_%"] = eng.round(1)

    if conv_cols:
        out["Key_Events"] = clean_num(best_df.loc[out.index, conv_cols[0]])

    out = out.groupby("Path", as_index=False).first()
    return out, None


def classify_page(row: pd.Series) -> str:
    pos = row.get("Avg_Position", 0)
    clicks = row.get("Clicks", 0)
    impr = row.get("Impressions", 0)
    ctr = row.get("CTR_%", 0)
    change = row.get("Clicks_Change_%", None)
    eng = row.get("Engagement_Rate_%", None)

    if change is not None and pd.notna(change) and change <= -20 and impr >= 100:
        return "⚠️ Content Decay (-20%+)"
    if 3.5 <= pos <= 15 and impr >= 200:
        return "🎯 Quick Win (Pos 4-15)"
    if 0 < pos <= 10 and impr >= 200 and ctr < 2.0:
        return "📉 Low CTR (Title Needs Work)"
    if clicks >= 50 and eng is not None and pd.notna(eng) and 0 < eng < 40:
        return "🚪 High Traffic / Low Engagement"
    if 0 < pos <= 5 and clicks >= 30:
        return "🌟 Overperformer"
    if pos > 15 and impr >= 100:
        return "🔍 Needs Depth / Authority"
    return "Standard"


def crawl_page(url: str) -> dict:
    status, final_url, content, err = smart_get(url, timeout=12)
    if status == 0 or not content:
        return {"url": url, "status_code": status, "error": err or "Empty response"}

    try:
        html = content.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")

        title = soup.title.get_text(strip=True) if soup.title else ""
        meta_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        meta_desc = meta_tag.get("content", "").strip() if meta_tag else ""

        canonical_tag = soup.find("link", attrs={"rel": re.compile("canonical", re.I)})
        canonical = canonical_tag.get("href", "").strip() if canonical_tag else ""

        h1s = [h.get_text(" ", strip=True) for h in soup.find_all("h1")]
        h2s = [h.get_text(" ", strip=True) for h in soup.find_all("h2")]
        h3s = [h.get_text(" ", strip=True) for h in soup.find_all("h3")]

        schema_count = len(soup.find_all("script", attrs={"type": "application/ld+json"}))

        domain = urlparse(final_url).netloc
        internal_links, external_links = 0, 0
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("#") or href.startswith("mailto:") or href.startswith("tel:"):
                continue
            if href.startswith("/") or domain in href:
                internal_links += 1
            elif href.startswith("http"):
                external_links += 1

        body_soup = BeautifulSoup(html, "html.parser")
        for tag in body_soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
            tag.decompose()
        main_text = body_soup.get_text(separator="\n", strip=True)
        lines = [ln.strip() for ln in main_text.splitlines() if ln.strip()]
        clean_text = "\n".join(lines)
        word_count = len(clean_text.split())

        return {
            "url": url,
            "final_url": final_url,
            "status_code": status,
            "title": title,
            "title_length": len(title),
            "meta_description": meta_desc,
            "meta_length": len(meta_desc),
            "canonical": canonical,
            "h1_count": len(h1s),
            "h1_text": " | ".join(h1s[:3]),
            "h2s": h2s[:25],
            "h3s": h3s[:25],
            "word_count": word_count,
            "internal_links": internal_links,
            "external_links": external_links,
            "schema_count": schema_count,
            "clean_text": clean_text[:15000],
            "error": None,
        }
    except Exception as e:
        return {"url": url, "status_code": status, "error": str(e)}


def parse_xml_locs(xml_text: str) -> tuple[bool, List[str]]:
    is_index = bool(re.search(r"<sitemapindex\b", xml_text, re.I)) or bool(
        re.search(r"<sitemap\b", xml_text, re.I)
    )
    locs = re.findall(
        r"<loc>\s*(?:<!\[CDATA\[)?\s*(https?://[^<\s\]]+)\s*(?:\]\]>)?\s*</loc>",
        xml_text,
        flags=re.I | re.S,
    )
    cleaned = [u.strip() for u in locs if u.strip().startswith("http")]
    return is_index, list(dict.fromkeys(cleaned))


def fetch_sitemap_urls(sitemap_url: str, max_urls: int = 350) -> tuple[List[str], Optional[str]]:
    urls = []
    visited = set()
    first_error = None

    def _parse(url: str):
        nonlocal first_error
        if url in visited or len(urls) >= max_urls:
            return
        visited.add(url)
        status, final_url, content, err = smart_get(url, timeout=15)
        if status != 200 or not content:
            # Retry once without trailing slash if it ended with .xml/
            if url.endswith(".xml/"):
                alt_url = url[:-1]
                status, final_url, content, err = smart_get(alt_url, timeout=15)
            if status != 200 or not content:
                if first_error is None:
                    first_error = err or f"HTTP {status} for {url}"
                return

        if url.lower().endswith(".gz") or content[:2] == b"\x1f\x8b":
            try:
                content = gzip.decompress(content)
            except Exception:
                pass
        xml_text = content.decode("utf-8", errors="replace")

        is_index, locs = parse_xml_locs(xml_text)
        if not locs:
            if first_error is None:
                snippet = re.sub(r"\s+", " ", xml_text[:180]).strip()
                first_error = f"No <loc> URLs found at {url}. Server returned: {snippet}"
            return

        if is_index:
            for child_url in locs:
                if len(urls) >= max_urls:
                    break
                _parse(child_url)
        else:
            for page_url in locs:
                urls.append(page_url)
                if len(urls) >= max_urls:
                    break

    _parse(sitemap_url.strip())
    deduped = list(dict.fromkeys(urls))[:max_urls]
    return deduped, (None if deduped else first_error)


def run_crawl_batch(urls: List[str]):
    st.info(f"Crawling {len(urls)} URLs...")
    progress = st.progress(0)
    results = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(crawl_page, u): u for u in urls}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            issues = []
            if r.get("status_code", 0) != 200:
                issues.append(f"HTTP {r.get('status_code')}")
            if r.get("title_length", 0) == 0:
                issues.append("Missing Title")
            elif r.get("title_length", 0) > 65:
                issues.append("Title Too Long")
            if r.get("meta_length", 0) == 0:
                issues.append("Missing Meta Desc")
            if r.get("h1_count", 0) == 0:
                issues.append("Missing H1")
            elif r.get("h1_count", 0) > 1:
                issues.append("Multiple H1s")
            if r.get("word_count", 0) < 300:
                issues.append("Thin Content (<300 words)")
            if r.get("schema_count", 0) == 0:
                issues.append("No Schema")

            results.append(
                {
                    "URL": r.get("url"),
                    "Status": r.get("status_code"),
                    "Word_Count": r.get("word_count", 0),
                    "Title_Chars": r.get("title_length", 0),
                    "Meta_Chars": r.get("meta_length", 0),
                    "H1_Count": r.get("h1_count", 0),
                    "Internal_Links": r.get("internal_links", 0),
                    "Schema_Blocks": r.get("schema_count", 0),
                    "Issues_Found": ", ".join(issues) if issues else "Clean",
                    "Title": r.get("title", ""),
                }
            )
            progress.progress(i / len(urls))

    crawl_df = pd.DataFrame(results)
    st.success("Crawl Complete!")
    st.dataframe(crawl_df, use_container_width=True, height=450)
    st.download_button(
        "⬇️ Download Technical Crawl Report (CSV)",
        data=crawl_df.to_csv(index=False).encode("utf-8"),
        file_name="technical_seo_crawl.csv",
        mime="text/csv",
    )


def run_gemini_page_audit(
    api_key: str,
    selected_model: str,
    available_models: List[str],
    page_info: dict,
    metrics_info: dict,
) -> tuple[PageAuditResult, str]:
    prompt = f"""
You are a senior Technical & Content SEO Strategist.
Audit this webpage using ONLY the real metrics and extracted page content below. Do not invent traffic numbers.

=== REAL SEO METRICS (GSC + GA4) ===
{json.dumps(metrics_info)}

=== TECHNICAL SNAPSHOT ===
URL: {page_info.get('url')}
HTTP Status: {page_info.get('status_code')}
Current Title ({page_info.get('title_length')} chars): {page_info.get('title')}
Meta Description ({page_info.get('meta_length')} chars): {page_info.get('meta_description')}
H1s ({page_info.get('h1_count')}): {page_info.get('h1_text')}
H2 Outline: {page_info.get('h2s')}
Word Count: {page_info.get('word_count')}
Internal Links: {page_info.get('internal_links')}
Schema Blocks: {page_info.get('schema_count')}

=== PAGE BODY TEXT (TRUNCATED IF LONG) ===
{page_info.get('clean_text')}

Provide specific, practical recommendations tailored to this page's metrics and content.
"""
    return generate_with_smart_fallback(
        api_key, selected_model, available_models, prompt, PageAuditResult, temperature=0.2
    )


def run_gemini_gap_analysis(
    api_key: str,
    selected_model: str,
    available_models: List[str],
    queries_df: pd.DataFrame,
    existing_pages: List[str],
) -> tuple[ContentGapReport, str]:
    compact_queries = (
        queries_df[["Query", "Clicks", "Impressions", "CTR_%", "Avg_Position"]]
        .head(80)
        .to_csv(index=False)
    )
    compact_paths = "\n".join([normalize_path(p) for p in existing_pages[:250]])

    prompt = f"""
You are an SEO Content Strategist.
Analyze these Google Search Console opportunity queries (where the site gets impressions but doesn't rank in the top 3 or has low CTR) alongside the list of existing URL paths on the site.

=== EXISTING SITE PATHS ===
{compact_paths}

=== OPPORTUNITY QUERIES (CSV) ===
{compact_queries}

Group related queries into 5 to 10 high-value content opportunities (either brand new articles/landing pages to create, or major missing topic clusters).
Ground every recommendation strictly in the provided queries and existing paths.
"""
    return generate_with_smart_fallback(
        api_key, selected_model, available_models, prompt, ContentGapReport, temperature=0.3
    )


# -----------------------------
# Sidebar: Settings & Data Upload
# -----------------------------
st.title("🔍 AI SEO Audit Studio")
st.caption("Local Windows App • Powered by Gemini + Search Console & GA4 Exports")

with st.sidebar:
    st.header("1. Gemini AI Setup")
    saved_key = load_saved_key()
    api_key = st.text_input(
        "Gemini API Key",
        value=saved_key,
        type="password",
        help="Paste your key from Google AI Studio.",
    )
    if st.button("💾 Save Key on This PC"):
        if api_key.strip():
            save_key(api_key)
            st.success("Saved locally!")
        else:
            st.warning("Paste a key first.")

    available_models = get_available_models(api_key)
    model_options = [AUTO_OPTION] + available_models
    model_name = st.selectbox(
        "Gemini Model",
        options=model_options,
        index=0,
        help="Auto picks the lowest-cost stable model first and automatically switches if busy.",
    )

    st.divider()
    st.header("2. Upload Your Data")
    gsc_files = st.file_uploader(
        "Google Search Console (.zip or .csv)",
        type=["zip", "csv"],
        accept_multiple_files=True,
        help="In GSC: Performance -> Export -> Download CSV (you can upload the .zip directly!).",
    )
    ga4_file = st.file_uploader(
        "Google Analytics 4 (.csv)",
        type=["csv"],
        help="In GA4: Reports -> Engagement -> Pages and screens -> Share/Export -> Download CSV.",
    )
    base_domain = st.text_input(
        "Your Website Base URL",
        placeholder="https://www.yoursite.com",
        help="Used if your GSC/GA4 file only has paths like /blog/post.",
    )

# Process uploaded files
pages_df = None
queries_df = None
ga4_df = None
ga4_warning = None

if gsc_files:
    for gf in gsc_files:
        p_df, q_df = load_gsc_upload(gf)
        if p_df is not None:
            pages_df = p_df
        if q_df is not None:
            queries_df = q_df

if ga4_file is not None:
    ga4_df, ga4_warning = load_ga4_csv(ga4_file)

if ga4_warning:
    st.warning(f"**GA4 File Note:** {ga4_warning}")

merged_df = None
if pages_df is not None:
    merged_df = pages_df.copy()
    if ga4_df is not None:
        merged_df = pd.merge(merged_df, ga4_df, on="Path", how="left")
    merged_df["Category"] = merged_df.apply(classify_page, axis=1)
elif ga4_df is not None:
    merged_df = ga4_df.copy()
    merged_df["Category"] = "GA4 Only (Upload GSC for Rankings)"

# -----------------------------
# Main Tabs
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 1. Content Performance",
        "🧠 2. Deep AI Page Audit",
        "💡 3. Content Gaps & Opportunities",
        "🕷️ 4. Full Site Tech Crawl",
    ]
)

# TAB 1: Performance & Over/Underperforming
with tab1:
    st.subheader("Overperforming & Underperforming Content")
    if merged_df is None:
        st.info(
            "👈 Upload your **Google Search Console (.zip or Pages.csv)** and/or **GA4 CSV** in the left sidebar to see your content performance."
        )
        with st.expander("How to export from GSC & GA4 in 30 seconds"):
            st.markdown(
                """
                **Google Search Console:**
                1. Open Search Console -> **Search results**.
                2. Set Date to **Last 3 months** (tip: click **Compare** -> *Compare last 3 months to previous period* to unlock **Content Decay** detection!).
                3. Click **Export** (top right) -> **Download CSV**. Upload the `.zip` file straight here.

                **Google Analytics 4:**
                1. Open GA4 -> **Reports -> Engagement -> Pages and screens**.
                2. Make sure the first column dropdown is set to **Page path and screen class**.
                3. Change rows per page at the bottom to **250** (or 500) so all pages export!
                4. Click **Share this report** (top right) -> **Download File -> Download CSV**.
                """
            )
    else:
        col1, col2, c3, c4 = st.columns(4)
        col1.metric("Total URLs Loaded", len(merged_df))
        if "Clicks" in merged_df:
            col2.metric("Total GSC Clicks", f"{int(merged_df['Clicks'].sum()):,}")
        if "Impressions" in merged_df:
            c3.metric("Total Impressions", f"{int(merged_df['Impressions'].sum()):,}")
        quick_wins_count = (merged_df["Category"] == "🎯 Quick Win (Pos 4-15)").sum()
        c4.metric("Quick Win Pages", int(quick_wins_count))

        categories = ["All"] + sorted(merged_df["Category"].unique().tolist())
        selected_cat = st.selectbox("Filter by Audit Category", categories)
        view_df = (
            merged_df
            if selected_cat == "All"
            else merged_df[merged_df["Category"] == selected_cat]
        )

        st.dataframe(view_df, use_container_width=True, height=450)
        st.download_button(
            "⬇️ Download Categorized Content Audit (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="seo_content_audit.csv",
            mime="text/csv",
        )

# TAB 2: Single-Page Deep AI Audit
with tab2:
    st.subheader("Single-Page Technical & AI Content Audit")
    target_url = ""
    selected_metrics = {}

    if merged_df is not None and "Page" in merged_df.columns:
        url_options = merged_df["Page"].tolist()
        chosen = st.selectbox("Pick a page from your Search Console data:", url_options)
        row_match = merged_df[merged_df["Page"] == chosen].iloc[0].to_dict()
        selected_metrics = {k: (None if pd.isna(v) else v) for k, v in row_match.items()}

        if chosen.startswith("http"):
            target_url = chosen
        elif base_domain.strip():
            target_url = base_domain.strip().rstrip("/") + normalize_path(chosen)

    custom_url = st.text_input(
        "Or enter any full URL to audit:",
        value=target_url,
        placeholder="https://www.yoursite.com/your-page",
    )

    if st.button("🚀 Run Deep AI & Technical Audit", type="primary"):
        if not api_key.strip():
            st.error("Please enter your Gemini API Key in the left sidebar first.")
        elif not custom_url.strip().startswith("http"):
            st.error("Please enter a valid full URL starting with http:// or https://")
        else:
            with st.spinner("Reading webpage and running Gemini SEO analysis..."):
                page_info = crawl_page(custom_url.strip())
                if page_info.get("error"):
                    st.error(f"Could not read webpage: {page_info['error']}")
                else:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("HTTP Status", page_info["status_code"])
                    c2.metric("Word Count", page_info["word_count"])
                    c3.metric("Title Length", f"{page_info['title_length']} chars")
                    c4.metric("Internal Links", page_info["internal_links"])

                    with st.expander("Technical Snapshot"):
                        st.write("**Current Title:**", page_info["title"] or "*(Missing!)*")
                        st.write(
                            "**Meta Description:**",
                            page_info["meta_description"] or "*(Missing!)*",
                        )
                        st.write("**H1s:**", page_info["h1_text"] or "*(Missing!)*")
                        st.write("**Canonical:**", page_info["canonical"] or "*(None)*")
                        st.write("**Schema Blocks:**", page_info["schema_count"])

                    try:
                        audit, used_model = run_gemini_page_audit(
                            api_key.strip(), model_name, available_models, page_info, selected_metrics
                        )
                        st.caption(f"⚡ Completed using `{used_model}`")
                        st.success(f"**Verdict:** {audit.verdict}  |  **Priority:** {audit.priority}")
                        st.markdown(f"### Why It's Performing This Way\n{audit.why_performing_this_way}")
                        st.markdown(f"### Search Intent Alignment\n{audit.intent_analysis}")

                        st.markdown("### Improved Title Tag Ideas (for higher CTR)")
                        for t in audit.recommended_titles:
                            st.markdown(f"- `{t}` *({len(t)} chars)*")

                        st.markdown(
                            f"### Recommended Meta Description\n> {audit.recommended_meta_description}"
                        )

                        st.markdown("### Missing Subtopics & H2s to Add")
                        for h in audit.missing_subtopics_and_h2s:
                            st.markdown(f"- {h}")

                        st.markdown("### Action Checklist")
                        for step in audit.action_checklist:
                            st.markdown(f"- [ ] {step}")
                    except Exception as e:
                        st.error(f"Gemini API Error: {e}")

# TAB 3: Content Gaps & Opportunities
with tab3:
    st.subheader("Content Gaps & Keyword Opportunities")
    if queries_df is None:
        st.info(
            "👈 Upload your Google Search Console export (the `.zip` file or `Queries.csv`) in the sidebar to discover keyword gaps."
        )
    else:
        st.write(f"Loaded **{len(queries_df):,}** search queries from Google Search Console.")

        col_a, col_b = st.columns(2)
        min_impr = col_a.number_input("Minimum Impressions", min_value=10, value=100, step=50)
        min_pos = col_b.number_input("Minimum Avg Position (e.g., > 8)", min_value=1.0, value=8.0, step=1.0)

        opp_df = queries_df[
            (queries_df["Impressions"] >= min_impr) & (queries_df["Avg_Position"] >= min_pos)
        ].sort_values(by="Impressions", ascending=False)

        st.write(f"Found **{len(opp_df)}** opportunity queries matching your filters:")
        st.dataframe(opp_df.head(200), use_container_width=True, height=300)

        if st.button("✨ Cluster & Find Content Gaps with Gemini", type="primary"):
            if not api_key.strip():
                st.error("Please enter your Gemini API Key in the left sidebar first.")
            elif opp_df.empty:
                st.warning("No queries match those filters—try lowering Minimum Impressions or Position.")
            else:
                existing = (
                    merged_df["Page"].tolist()
                    if merged_df is not None and "Page" in merged_df.columns
                    else []
                )
                with st.spinner("Analyzing search demand and clustering content gaps..."):
                    try:
                        report, used_model = run_gemini_gap_analysis(
                            api_key.strip(), model_name, available_models, opp_df, existing
                        )
                        st.caption(f"⚡ Completed using `{used_model}`")
                        st.markdown(f"### Strategic Summary\n{report.summary}")
                        for idx, opp in enumerate(report.opportunities, 1):
                            with st.expander(
                                f"{idx}. {opp.topic_title} ({opp.search_intent})", expanded=True
                            ):
                                st.write("**Target Keywords:**", ", ".join(opp.target_keywords))
                                st.write("**Why This Is an Opportunity:**", opp.why_opportunity)
                                st.write("**Suggested H2 Outline:**")
                                for h2 in opp.suggested_h2_outline:
                                    st.markdown(f"- {h2}")
                    except Exception as e:
                        st.error(f"Gemini API Error: {e}")

# TAB 4: Bulk Site Tech Crawl
with tab4:
    st.subheader("Full Site Technical SEO Crawler (Up to 350 Pages)")
    sitemap_input = st.text_input(
        "Enter your XML Sitemap URL:",
        placeholder="https://www.yoursite.com/sitemap.xml",
    )
    max_crawl = st.slider("Max pages to crawl", min_value=20, max_value=350, value=300, step=10)

    col_crawl1, col_crawl2 = st.columns(2)
    start_sitemap_crawl = col_crawl1.button("🕷️ Crawl From Sitemap", type="primary")
    start_gsc_crawl = col_crawl2.button("📄 Or Crawl Uploaded Search Console Pages")

    with st.expander("Or Upload a Saved Sitemap `.xml` File"):
        xml_upload = st.file_uploader("Upload sitemap.xml saved from your browser", type=["xml"])
        if xml_upload and st.button("🕷️ Crawl Uploaded XML File"):
            xml_str = xml_upload.read().decode("utf-8", errors="replace")
            _, xml_urls = parse_xml_locs(xml_str)
            if not xml_urls:
                st.error("No URLs found inside that XML file.")
            else:
                run_crawl_batch(xml_urls[:max_crawl])

    if start_sitemap_crawl:
        if not sitemap_input.strip().startswith("http"):
            st.error("Please enter a valid sitemap URL starting with https:// or http://")
        else:
            with st.spinner("Reading sitemap..."):
                urls, err = fetch_sitemap_urls(sitemap_input.strip(), max_urls=max_crawl)
            if not urls:
                st.error(
                    f"Could not extract URLs from sitemap. {err or 'Check the URL (some sites use /sitemap_index.xml).'}"
                )
            else:
                run_crawl_batch(urls)

    if start_gsc_crawl:
        if merged_df is None or "Page" not in merged_df.columns:
            st.warning("Upload your Search Console `.zip` or `Pages.csv` in the left sidebar first.")
        else:
            gsc_urls = []
            for p in merged_df["Page"].tolist():
                if str(p).startswith("http"):
                    gsc_urls.append(str(p))
                elif base_domain.strip():
                    gsc_urls.append(base_domain.strip().rstrip("/") + normalize_path(str(p)))
            gsc_urls = list(dict.fromkeys(gsc_urls))[:max_crawl]
            if not gsc_urls:
                st.warning("Enter your Website Base URL in the left sidebar so full URLs can be built.")
            else:
                run_crawl_batch(gsc_urls)