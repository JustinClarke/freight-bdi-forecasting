# Databricks notebook source
# ==============================================================================
# FREIGHT MARKET INTELLIGENCE & NLP PIPELINE FOR DATABRICKS
# ==============================================================================
# RECOMMENDED: Put these two lines in Cell 1 of your Databricks Notebook:
#   %pip install feedparser beautifulsoup4 requests textblob lxml
#   dbutils.library.restartPython()
# ==============================================================================

import sys
import subprocess

# Fallback auto-installer if you pasted the entire script into a single cell
required_packages = ["feedparser", "beautifulsoup4", "requests", "textblob", "lxml"]
for pkg in required_packages:
    try:
        __import__(pkg if pkg != "beautifulsoup4" else "bs4")
    except ImportError:
        print(f"Installing missing Databricks library: {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import re
import time
import hashlib
import urllib.parse
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

import requests
import feedparser
import pandas as pd
from bs4 import BeautifulSoup
from textblob import TextBlob

# PySpark imports (Pre-installed in Databricks Runtime)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, FloatType, TimestampType

# Initialize Spark Session
spark = SparkSession.builder.appName("FreightMarketIntelligence").getOrCreate()

# ==============================================================================
# CONFIGURATION & TAXONOMIES (Aligned with Project PDF)
# ==============================================================================

# Databricks Catalog/Schema/Table names
CATALOG_NAME = "bits"          
SCHEMA_NAME = "fmit"
RAW_TABLE_NAME = f"{CATALOG_NAME}.{SCHEMA_NAME}.raw_freight_news"
ENRICHED_TABLE_NAME = f"{CATALOG_NAME}.{SCHEMA_NAME}.enriched_freight_news"

# Historical Backfill Configuration (FY2021-22 through FY2025-26)
# Standard Fiscal Year: April 1, 2021 to March 31, 2026
HISTORICAL_START_DATE = "2021-04-01"
HISTORICAL_END_DATE = "2026-03-31"
WINDOW_DAYS = 90  # Slice into quarterly windows to bypass Google RSS ~100-item feed cap

# 1. Search Queries covering the 6 Driver Groups from Section 4 of the PDF
SEARCH_QUERIES = [
    # Energy
    '"bunker fuel" OR "marine fuel" OR "VLSFO" shipping',
    '"crude oil" OR "LNG" freight tanker rates',
    # Routes and Security
    '"Red Sea" OR "Suez Canal" OR "Panama Canal" shipping disruption',
    # Ports and Weather
    'port congestion OR dockworker strike shipping',
    # Trade and Cargo
    '"iron ore" OR "grain" OR "coal" dry bulk shipping',
    # Fleet and Regulation
    '"blank sailings" OR "IMO emissions" OR "vessel capacity" shipping',
    # Freight Indices & Vessel Sizes
    '"Baltic Dry Index" OR "BDI" OR "Capesize" OR "Panamax" OR "Supramax" OR "Handysize"'
]

# 2. Six Potential Freight Drivers Taxonomy (Section 4 of PDF)
DRIVER_TAXONOMY = {
    "Energy & Fuel": [
        "bunker", "vlsfo", "hsfo", "mgo", "marine fuel", "fuel oil", 
        "crude oil", "brent", "wti", "lng", "lpg", "opec", "refinery"
    ],
    "Routes & Security": [
        "red sea", "suez", "panama canal", "hormuz", "malacca", "black sea",
        "houthi", "piracy", "sanctions", "war risk", "rerouting", "cape of good hope"
    ],
    "Ports & Weather": [
        "congestion", "port strike", "walkout", "berth", "anchorage", "delay",
        "typhoon", "hurricane", "storm", "drought", "low water", "el nino"
    ],
    "Trade & Cargo": [
        "tariff", "import", "export", "iron ore", "coal", "grain", "soybean",
        "bauxite", "fertilizer", "steel", "demand", "supply chain"
    ],
    "Fleet & Regulation": [
        "capacity", "blank sailing", "newbuild", "scrapping", "demolition",
        "emissions", "imo", "ets", "cii", "eexi", "decarbonization", "orderbook"
    ],
    "Freight Indices & Rates": [
        "bdi", "baltic dry", "bcti", "bdti", "freight rate", "spot rate",
        "time charter", "tce", "vlcc", "suezmax", "aframax", "container rate"
    ]
}

# 3. Vessel Size Segregation Taxonomy
VESSEL_TAXONOMY = {
    "Capesize": ["capesize", "cape", "vlbc", "valemax", "newcastlemax"],
    "Panamax": ["panamax", "kamsarmax", "post-panamax", "neopanamax"],
    "Supramax/Ultramax": ["supramax", "ultramax", "handymax"],
    "Handysize": ["handysize", "handy"],
    "Tanker (VLCC/Suezmax/Aframax)": ["vlcc", "ulcc", "suezmax", "aframax", "mr tanker", "lr1", "lr2", "product tanker"],
    "Container / LNG": ["container", "teu", "feeder", "lng carrier", "lpg carrier"]
}

# 4. Additional Segregation Factors (Commodities & Maritime Regions)
COMMODITY_TAXONOMY = {
    "Iron Ore & Steel": ["iron ore", "steel", "coking coal", "metallurgical"],
    "Thermal Coal": ["thermal coal", "steam coal"],
    "Grains & Agri": ["grain", "wheat", "corn", "soybean", "sugar", "fertilizer"],
    "Crude & Refined Products": ["crude", "diesel", "gasoline", "naphtha", "jet fuel", "bunker"],
    "Gas (LNG/LPG)": ["lng", "lpg", "liquefied natural gas"]
}

REGION_TAXONOMY = {
    "Asia-Pacific": ["china", "australia", "singapore", "japan", "south korea", "india", "pacific"],
    "Middle East & Red Sea": ["red sea", "middle east", "arabian gulf", "persian gulf", "saudi", "uae", "yemen"],
    "Europe & Mediterranean": ["europe", "rotterdam", "antwerp", "mediterranean", "black sea", "uk"],
    "Americas": ["us gulf", "brazil", "panama", "canada", "argentina", "atlantic"]
}

# Request headers to mimic standard browser respectfully
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


# ==============================================================================
# PART 1: DATA COLLECTION, EXTRACTION & DATABRICKS DELTA STORAGE
# ==============================================================================

def generate_date_windows(start_str: str, end_str: str, step_days: int = 90) -> List[Tuple[str, str]]:
    """
    Splits a multi-year date range into smaller chunks (e.g., 90-day quarters)
    so Google News RSS returns historical articles across the entire FY2021-26 period.
    """
    start_dt = datetime.strptime(start_str, "%Y-%m-%d")
    end_dt = datetime.strptime(end_str, "%Y-%m-%d")
    windows = []
    
    curr = start_dt
    while curr < end_dt:
        nxt = min(curr + timedelta(days=step_days), end_dt)
        windows.append((curr.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        curr = nxt + timedelta(days=1)
        
    return windows


def assign_fiscal_year(dt: datetime) -> str:
    """Assigns standard April–March Fiscal Year label (e.g., FY2021-22)."""
    if pd.isna(dt):
        return "Unknown"
    if dt.month >= 4:
        return f"FY{dt.year}-{str(dt.year + 1)[-2:]}"
    else:
        return f"FY{dt.year - 1}-{str(dt.year)[-2:]}"


def generate_article_id(url: str, title: str) -> str:
    """Creates a deterministic SHA-256 hash for deduplication."""
    raw_key = f"{url.strip().lower()}|{title.strip().lower()}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def extract_full_article_text(url: str, timeout: int = 8) -> tuple[str, str]:
    """
    Attempts to fetch the publisher page and extract clean paragraph text.
    Respects access controls; marks paywalled/blocked pages transparently.
    """
    try:
        # Resolve Google News redirect URL to actual publisher URL
        response = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        final_url = response.url
        
        if response.status_code != 200:
            return "", f"HTTP_{response.status_code}"

        soup = BeautifulSoup(response.content, "lxml")

        # Remove unwanted script, style, and navigation tags
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()

        # Extract meaningful paragraphs
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        # Filter out short UI snippets (e.g., cookie notices, menu items)
        valid_paragraphs = [p for p in paragraphs if len(p.split()) > 8]
        
        full_text = " ".join(valid_paragraphs)
        # Clean excessive whitespace
        full_text = re.sub(r"\s+", " ", full_text).strip()

        if len(full_text) < 150:
            return full_text, "PARTIAL_OR_PAYWALLED"
        
        return full_text[:15000], "FULL_TEXT_EXTRACTED"  # Cap at 15k chars for table hygiene

    except requests.exceptions.Timeout:
        return "", "TIMEOUT"
    except Exception as e:
        return "", f"ERROR_{type(e).__name__}"


def scrape_historical_freight_news(
    queries: List[str],
    start_date: str = HISTORICAL_START_DATE,
    end_date: str = HISTORICAL_END_DATE,
    max_per_window: int = 15,
    fetch_full_text: bool = True
) -> pd.DataFrame:
    """
    One-time historical backfill scraper across FY2021-26 using quarterly date windows.
    Saves incrementally to Delta after each query group for fault tolerance.
    """
    date_windows = generate_date_windows(start_date, end_date, step_days=WINDOW_DAYS)
    seen_ids = set()
    all_collected = []

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting FY2021-26 Historical Backfill...")
    print(f" -> Date Range: {start_date} to {end_date} ({len(date_windows)} quarterly windows per query)")

    for q_idx, base_query in enumerate(queries, 1):
        query_batch = []
        print(f"\n[Query {q_idx}/{len(queries)}] Topic: {base_query}")

        for win_start, win_end in date_windows:
            # Append Google News date operators to target specific historical windows
            dated_query = f"{base_query} after:{win_start} before:{win_end}"
            encoded_query = urllib.parse.quote(dated_query)
            rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"

            feed = feedparser.parse(rss_url)
            entries = feed.entries[:max_per_window]

            for entry in entries:
                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                published = entry.get("published", "")
                source_name = entry.source.title if hasattr(entry, "source") else "Unknown"

                raw_summary = entry.get("summary", "")
                clean_summary = BeautifulSoup(raw_summary, "html.parser").get_text(" ", strip=True)

                article_id = generate_article_id(link, title)
                if article_id in seen_ids:
                    continue
                seen_ids.add(article_id)

                try:
                    pub_dt = pd.to_datetime(published).tz_localize(None)
                except Exception:
                    pub_dt = datetime.strptime(win_start, "%Y-%m-%d")

                if fetch_full_text:
                    article_text, scrape_status = extract_full_article_text(link)
                    time.sleep(0.35)  # Polite rate limit
                else:
                    article_text, scrape_status = "", "RSS_METADATA_ONLY"

                query_batch.append({
                    "article_id": article_id,
                    "published_date": pub_dt,
                    "fiscal_year": assign_fiscal_year(pub_dt),
                    "scraped_timestamp": datetime.utcnow(),
                    "source": source_name,
                    "search_query": base_query,
                    "title": title,
                    "summary": clean_summary,
                    "article_text": article_text,
                    "url": link,
                    "scrape_status": scrape_status
                })

        print(f" -> Collected {len(query_batch)} unique articles for Query {q_idx}.")
        all_collected.extend(query_batch)

        # Checkpoint save to Delta after every query group so progress is never lost
        if query_batch:
            batch_df = pd.DataFrame(query_batch)
            save_to_delta_table(batch_df, RAW_TABLE_NAME, overwrite_mode=(q_idx == 1))

    final_df = pd.DataFrame(all_collected)
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Historical Backfill Complete! Total unique articles: {len(final_df)}")
    return final_df


def save_to_delta_table(
    df_pandas: pd.DataFrame,
    table_name: str,
    merge_key: str = "article_id",
    overwrite_mode: bool = False
):
    """
    Saves or merges a Pandas DataFrame systematically into a Databricks Delta Table.
    Supports overwrite_mode=True for clean one-time historical initialization.
    """
    if df_pandas.empty:
        print("No data to save.")
        return

    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA_NAME}")
    spark_df = spark.createDataFrame(df_pandas)

    if overwrite_mode or not spark.catalog.tableExists(table_name):
        (spark_df.write
         .format("delta")
         .mode("overwrite")
         .option("overwriteSchema", "true")
         .saveAsTable(table_name))
        print(f" -> Wrote {spark_df.count()} rows to {table_name} (overwrite={overwrite_mode}).")
    else:
        spark_df.createOrReplaceTempView("staging_news")
        merge_sql = f"""
            MERGE INTO {table_name} AS target
            USING staging_news AS source
            ON target.{merge_key} = source.{merge_key}
            WHEN MATCHED THEN UPDATE SET *
            WHEN NOT MATCHED THEN INSERT *
        """
        spark.sql(merge_sql)
        print(f" -> Merged {spark_df.count()} rows into {table_name}.")


# ==============================================================================
# PART 2: NLP CLASSIFICATION, SEGREGATION & SENTIMENT ANALYSIS
# ==============================================================================

def match_taxonomy_labels(text: str, taxonomy: Dict[str, List[str]], default_label: str = "General / Unspecified") -> str:
    """
    Matches normalized text against a dictionary of domain keywords using word boundaries.
    Returns a comma-separated string of matched categories.
    """
    if not text:
        return default_label
    
    text_lower = text.lower()
    matched_categories = []

    for category, keywords in taxonomy.items():
        for kw in keywords:
            # Regex word boundary ensures 'cape' doesn't match 'escape'
            pattern = r"\b" + re.escape(kw.lower()) + r"\b"
            if re.search(pattern, text_lower):
                matched_categories.append(category)
                break  # Move to next category once matched

    return ", ".join(matched_categories) if matched_categories else default_label


def analyze_freight_sentiment(text: str) -> tuple[float, str, str]:
    """
    Performs sentiment analysis on combined title + article text.
    Returns:
      1. Polarity Score (-1.0 to +1.0)
      2. General Sentiment Label (Positive, Negative, Neutral)
      3. Freight Market Implication (Rate Bullish / Supply Tightening vs Rate Bearish / Softening)
    """
    if not text or len(text.strip()) < 10:
        return 0.0, "Neutral", "Neutral / Unclear"

    # Combine TextBlob polarity with domain-specific freight cues
    blob = TextBlob(text)
    polarity = round(float(blob.sentiment.polarity), 4)

    # Standard Sentiment Classification
    if polarity > 0.08:
        sentiment_label = "Positive"
    elif polarity < -0.08:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    # Domain-Specific Freight Rate Implication
    # Note: In shipping, "bad" news (port congestion, canal closure, high demand) 
    # often tightens vessel supply and pushes freight rates UP (Bullish for shipowners).
    text_lower = text.lower()
    bullish_rate_cues = ["surge", "soar", "congestion", "disruption", "shortage", "reroute", "tight supply", "rally", "spike"]
    bearish_rate_cues = ["slump", "plunge", "oversupply", "weak demand", "drop", "decline", "soften", "idle"]

    bull_hits = sum(1 for w in bullish_rate_cues if w in text_lower)
    bear_hits = sum(1 for w in bearish_rate_cues if w in text_lower)

    if bull_hits > bear_hits:
        market_impact = "Bullish Rates / Supply Tightening"
    elif bear_hits > bull_hits:
        market_impact = "Bearish Rates / Demand Softening"
    else:
        market_impact = "Neutral / Mixed"

    return polarity, sentiment_label, market_impact


def run_nlp_enrichment_pipeline(raw_table: str, enriched_table: str):
    """
    Reads the raw Delta table, applies NLP filtering, segregates by:
      - 6 Potential Freight Drivers (from PDF)
      - Vessel Sizes (Capesize, Panamax, Supramax, Handysize, Tankers, etc.)
      - Commodities & Regions
      - Sentiment & Freight Market Impact
    Writes the final analytical dataset to the enriched Delta table.
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Reading raw news from {raw_table}...")
    raw_df = spark.table(raw_table).toPandas()

    if raw_df.empty:
        print("Raw table is empty. Run Part 1 scraping first.")
        return

    enriched_rows = []

    for _, row in raw_df.iterrows():
        # Combine title, summary, and full text (if available) for rich NLP context
        full_content = f"{row['title']}. {row['summary']}. {row['article_text']}".strip()

        # 1. Domain Relevance Verification (Ensure article is strictly freight/fuel related)
        driver_labels = match_taxonomy_labels(full_content, DRIVER_TAXONOMY, default_label="Other")
        is_relevant = driver_labels != "Other"

        if not is_relevant:
            continue  # Filter out non-domain noise

        # 2. Vessel Size Segregation
        vessel_sizes = match_taxonomy_labels(full_content, VESSEL_TAXONOMY, default_label="All / Unspecified")

        # 3. Additional Segregation Factors (Commodity & Region)
        commodities = match_taxonomy_labels(full_content, COMMODITY_TAXONOMY, default_label="General Cargo / Unspecified")
        regions = match_taxonomy_labels(full_content, REGION_TAXONOMY, default_label="Global / Unspecified")

        # 4. Sentiment & Freight Market Impact Analysis
        polarity_score, sentiment_label, market_impact = analyze_freight_sentiment(full_content)

        # Build enriched record
        enriched_record = row.to_dict()
        enriched_record.update({
            "freight_drivers": driver_labels,
            "vessel_size_segment": vessel_sizes,
            "commodity_segment": commodities,
            "region_segment": regions,
            "sentiment_score": polarity_score,
            "sentiment_label": sentiment_label,
            "freight_rate_implication": market_impact,
            "nlp_processed_at": datetime.utcnow()
        })
        enriched_rows.append(enriched_record)

    enriched_df = pd.DataFrame(enriched_rows)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] NLP Processing complete. {len(enriched_df)} relevant articles enriched.")

    # Overwrite enriched table cleanly for the one-time historical dataset
    save_to_delta_table(enriched_df, enriched_table, merge_key="article_id", overwrite_mode=True)


# ==============================================================================
# MAIN EXECUTION WORKFLOW (ONE-TIME FY2021-26 HISTORICAL RUN)
# ==============================================================================

if __name__ == "__main__":
    # --- STEP 1: One-Time Historical Scrape (FY2021-22 to FY2025-26) ---
    # Tip: max_per_window=15 across 20 quarters & 7 queries yields ~1,500–2,000 unique articles.
    # Set fetch_full_text=False if you want a fast ~1-minute RSS-only backfill first,
    # or keep fetch_full_text=True (~10-15 mins) for full body text extraction.
    raw_news_df = scrape_historical_freight_news(
        queries=SEARCH_QUERIES,
        start_date=HISTORICAL_START_DATE,
        end_date=HISTORICAL_END_DATE,
        max_per_window=15,
        fetch_full_text=True
    )

    # --- STEP 2: Run NLP Segregation (Drivers, Vessel Sizes, Sentiment) ---
    run_nlp_enrichment_pipeline(RAW_TABLE_NAME, ENRICHED_TABLE_NAME)

    # --- STEP 3: Analytical Breakdown by Fiscal Year & Vessel Size ---
    print("\n--- ARTICLE COUNT BY FISCAL YEAR (FY2021-26) ---")
    fy_summary = spark.sql(f"""
        SELECT 
            fiscal_year,
            COUNT(*) AS article_count,
            ROUND(AVG(sentiment_score), 3) AS avg_sentiment
        FROM {ENRICHED_TABLE_NAME}
        GROUP BY fiscal_year
        ORDER BY fiscal_year ASC
    """)
    fy_summary.show()

    print("\n--- SAMPLE ENRICHED HISTORICAL RECORDS ---")
    summary_view = spark.sql(f"""
        SELECT 
            fiscal_year,
            published_date,
            source,
            title,
            freight_drivers,
            vessel_size_segment,
            sentiment_label,
            freight_rate_implication
        FROM {ENRICHED_TABLE_NAME}
        ORDER BY published_date ASC
        LIMIT 15
    """)
    
    # Use display(summary_view) if running interactively inside a Databricks Notebook
    summary_view.show(truncate=40)