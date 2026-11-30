"""
News Fetcher Module - Fetches news and sentiment from free Indian financial sources.
"""

import feedparser
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sqlite3
import logging
import re
from bs4 import BeautifulSoup

# Optional: Transformers for FinBERT
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    torch = None

logger = logging.getLogger(__name__)


class NewsArticle:
    """Container for news article data."""
    def __init__(self, title: str, summary: str, link: str, published: datetime, source: str):
        self.title = title
        self.summary = summary
        self.link = link
        self.published = published
        self.source = source


class NewsFetcher:
    """
    Fetch news from free Indian financial sources and analyze sentiment.
    """

    def __init__(self, config: dict):
        self.config = config
        self.news_config = config.get('news', {})
        self.cache_dir = Path("data/cache/news")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize FinBERT
        self.sentiment_model = None
        self.tokenizer = None
        if self.news_config.get('sentiment_model') == 'finbert' and True:  # TRANSFORMERS_AVAILABLE
            self._init_finbert()

        # Initialize session for HTTP requests
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'en-US,en;q=0.9',
        })

        # Initialize SQLite cache
        self._init_cache_db()

        # RSS feed URLs
        self.rss_feeds = {
            'moneycontrol_market': 'https://www.moneycontrol.com/rss/marketnews.xml',
            'moneycontrol_stocks': 'https://www.moneycontrol.com/rss/stockmarketnews.xml',
            'etmarkets': 'https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms',
            'etmarkets_news': 'https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms',
            'business_standard': 'https://www.business-standard.com/rss/markets-106.rss',
            'livemint': 'https://www.livemint.com/rss/markets',
            'nse_announcements': 'https://www.nseindia.com/api/corporate-announcements',
            'google_news_market': 'https://news.google.com/rss/search?q=NSE+stock+market&hl=en-IN&gl=IN&ceid=IN:en',
            'google_news_stocks': 'https://news.google.com/rss/search?q=Indian+stocks+NSE+BSE&hl=en-IN&gl=IN&ceid=IN:en',
            'google_news_earnings': 'https://news.google.com/rss/search?q=earnings+results+India+NSE&hl=en-IN&gl=IN&ceid=IN:en',
        }

        # Source credibility weights
        self.source_weights = {
            'moneycontrol_market': 1.0,
            'moneycontrol_stocks': 1.0,
            'etmarkets': 1.0,
            'etmarkets_news': 0.9,
            'business_standard': 0.9,
            'livemint': 0.9,
            'nse_announcements': 1.2,  # Official announcements - highest weight
            'google_news_market': 0.7,
            'google_news_stocks': 0.7,
            'google_news_earnings': 0.8,
        }

    def _init_finbert(self):
        """Initialize FinBERT model for financial sentiment analysis."""
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Transformers not available, skipping FinBERT")
            return

        try:
            model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.sentiment_model.eval()
            logger.info("FinBERT loaded successfully")
        except Exception as e:
            logger.warning(f"FinBERT load failed: {e}")
            self.sentiment_model = None

    def _init_cache_db(self):
        """Initialize SQLite cache for news."""
        db_path = self.cache_dir / "news_cache.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS news_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT,
                    title TEXT,
                    summary TEXT,
                    link TEXT UNIQUE,
                    published TIMESTAMP,
                    symbols TEXT,
                    sentiment_score REAL,
                    sentiment_label TEXT,
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_published ON news_cache(published)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_symbols ON news_cache(symbols)")

    def _get_cache_db(self):
        return self.cache_dir / "news_cache.db"

    def fetch_rss(self, feed_url: str, source_name: str) -> List[Dict]:
        """Parse RSS feed."""
        try:
            feed = feedparser.parse(feed_url)
            entries = []
            for entry in feed.entries:
                entries.append({
                    'source': source_name,
                    'title': entry.get('title', ''),
                    'summary': entry.get('summary', entry.get('description', '')),
                    'link': entry.get('link', ''),
                    'published': entry.get('published', entry.get('updated', '')),
                })
            return entries
        except Exception as e:
            logger.warning(f"RSS fetch failed for {source_name}: {e}")
            return []

    def fetch_nse_announcements(self) -> List[Dict]:
        """Fetch NSE corporate announcements from official API."""
        try:
            url = 'https://www.nseindia.com/api/corporate-announcements'
            params = {'index': 'equities', 'from_date': (datetime.now() - timedelta(days=7)).strftime('%d-%m-%Y'),
                      'to_date': datetime.now().strftime('%d-%m-%Y')}
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Accept': 'application/json',
                'Referer': 'https://www.nseindia.com/',
            }
            # First get cookies
            self.session.get('https://www.nseindia.com', headers=headers, timeout=10)
            response = self.session.get(url, params=params, headers=headers, timeout=15)
            if response.status_code == 200:
                data = response.json()
                return self._parse_nse_announcements(data)
        except Exception as e:
            logger.warning(f"NSE announcements fetch failed: {e}")
        return []

    def _parse_nse_announcements(self, data: Dict) -> List[Dict]:
        """Parse NSE corporate announcements JSON."""
        entries = []
        if 'data' in data:
            for item in data['data']:
                entries.append({
                    'source': 'nse_announcements',
                    'title': item.get('subject', ''),
                    'summary': item.get('desc', item.get('description', '')),
                    'link': f"https://www.nseindia.com{item.get('attachment', '')}",
                    'published': item.get('sm_date', item.get('date', '')),
                    'symbol': item.get('symbol', ''),
                    'announcement_type': item.get('ann_type', ''),
                })
        return entries

    def fetch_all_sources(self) -> List[Dict]:
        """Fetch from all configured RSS sources including NSE announcements."""
        all_entries = []
        for source, url in self.rss_feeds.items():
            if source == 'nse_announcements':
                entries = self.fetch_nse_announcements()
            else:
                entries = self.fetch_rss(url, source)
            all_entries.extend(entries)
            logger.info(f"Fetched {len(entries)} entries from {source}")
        return all_entries

    def extract_symbols(self, text: str, known_symbols: List[str]) -> List[str]:
        """Extract stock symbols from text."""
        found = []
        text_upper = text.upper()
        for symbol in known_symbols:
            pattern = r'\b' + re.escape(symbol) + r'\b'
            if re.search(pattern, text_upper):
                found.append(symbol)
        return found

    def analyze_sentiment(self, texts: List[str]) -> List[Dict]:
        """
        Analyze sentiment using FinBERT.

        Returns:
            List of dicts with 'score' (-1 to 1) and 'label' ('positive', 'negative', 'neutral')
        """
        if not self.sentiment_model or not texts:
            return [{'score': 0.0, 'label': 'neutral'} for _ in texts]

        results = []
        batch_size = 8

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            try:
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )
                with torch.no_grad():
                    outputs = self.sentiment_model(**inputs)
                    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

                # FinBERT labels: 0=positive, 1=negative, 2=neutral
                for prob in probs:
                    pos, neg, neu = prob[0].item(), prob[1].item(), prob[2].item()
                    if pos > neg and pos > neu:
                        label = 'positive'
                        score = pos
                    elif neg > pos and neg > neu:
                        label = 'negative'
                        score = -neg
                    else:
                        label = 'neutral'
                        score = 0.0
                    results.append({'score': score, 'label': label})

            except Exception as e:
                logger.warning(f"Sentiment analysis failed: {e}")
                results.extend([{'score': 0.0, 'label': 'neutral'}] * len(batch))

        return results

    def get_cached_news(self, hours: int = 4) -> pd.DataFrame:
        """Get cached news within time window."""
        db_path = self.cache_dir / "news_cache.db"
        if not db_path.exists():
            return pd.DataFrame()

        cutoff = datetime.now() - timedelta(hours=hours)
        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql(
                "SELECT * FROM news_cache WHERE published > ? ORDER BY published DESC",
                conn,
                params=[cutoff.isoformat()]
            )
        return df

    def cache_news(self, entries: List[Dict]):
        """Cache news entries to SQLite."""
        db_path = self.cache_dir / "news_cache.db"
        with sqlite3.connect(db_path) as conn:
            for entry in entries:
                try:
                    conn.execute("""
                        INSERT OR IGNORE INTO news_cache
                        (source, title, summary, link, published, symbols, sentiment_score, sentiment_label)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        entry.get('source'),
                        entry.get('title'),
                        entry.get('summary'),
                        entry.get('link'),
                        entry.get('published'),
                        ','.join(entry.get('symbols', [])),
                        entry.get('sentiment_score'),
                        entry.get('sentiment_label')
                    ))
                except Exception as e:
                    logger.warning(f"Cache insert failed: {e}")

    def fetch_and_process(self, known_symbols: List[str] = None) -> pd.DataFrame:
        """
        Main method: fetch, analyze, cache, return DataFrame.
        """
        if known_symbols is None:
            known_symbols = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC",
                            "SBIN", "BHARTIARTL", "BAJFINANCE", "LT", "ASIANPAINT", "MARUTI", "SUNPHARMA",
                            "TITAN", "AXISBANK", "KOTAKBANK", "M&M", "ULTRACEMCO", "BAJAJFINSV"]

        # Check cache first
        cached = self.get_cached_news(hours=self.news_config.get('cache_hours', 4))
        if not cached.empty:
            logger.info(f"Returning {len(cached)} cached news entries")
            return cached

        # Fetch fresh
        logger.info("Fetching fresh news...")
        raw_entries = self.fetch_all_sources()

        if not raw_entries:
            return pd.DataFrame()

        # Process entries
        processed = []
        texts = []
        for entry in raw_entries:
            full_text = f"{entry['title']}. {entry['summary']}"
            texts.append(full_text)
            entry['full_text'] = full_text

        # Analyze sentiment
        sentiments = self.analyze_sentiment(texts)

        # Process each entry
        for entry, sent in zip(raw_entries, sentiments):
            symbols = self.extract_symbols(entry['full_text'], known_symbols) if known_symbols else []
            entry['symbols'] = symbols
            entry['sentiment_score'] = sent['score']
            entry['sentiment_label'] = sent['label']
            processed.append(entry)

        # Cache
        self.cache_news(processed)

        return pd.DataFrame(processed)

    def get_symbol_sentiment(self, symbol: str, hours: int = 24) -> Dict:
        """Get aggregated sentiment for a specific symbol with source credibility weighting."""
        df = self.get_cached_news(hours=hours)
        if df.empty:
            return {'score': 0.0, 'label': 'neutral', 'count': 0, 'weighted_score': 0.0}

        # Filter for symbol
        sym_news = df[df['symbols'].str.contains(symbol, na=False)]
        if sym_news.empty:
            return {'score': 0.0, 'label': 'neutral', 'count': 0, 'weighted_score': 0.0}

        # Apply source credibility weighting
        weighted_scores = []
        for _, row in sym_news.iterrows():
            weight = self.source_weights.get(row['source'], 1.0)
            weighted_scores.append(row['sentiment_score'] * weight)

        total_weight = sum(self.source_weights.get(row['source'], 1.0) for _, row in sym_news.iterrows())
        weighted_avg = sum(weighted_scores) / total_weight if total_weight > 0 else 0.0

        # Also compute simple average for reference
        avg_score = sym_news['sentiment_score'].mean()

        if weighted_avg > 0.1:
            label = 'positive'
        elif weighted_avg < -0.1:
            label = 'negative'
        else:
            label = 'neutral'

        return {
            'score': float(avg_score),
            'weighted_score': float(weighted_avg),
            'label': label,
            'count': len(sym_news),
            'positive': len(sym_news[sym_news['sentiment_label'] == 'positive']),
            'negative': len(sym_news[sym_news['sentiment_label'] == 'negative']),
            'neutral': len(sym_news[sym_news['sentiment_label'] == 'neutral']),
            'source_breakdown': sym_news['source'].value_counts().to_dict()
        }

    def get_news_impact_score(self, symbol: str, hours: int = 24) -> float:
        """
        Get news impact score for scoring integration.
        Returns value between -0.5 and +0.5 for scoring factor.
        """
        sentiment = self.get_symbol_sentiment(symbol, hours)
        weighted = sentiment.get('weighted_score', 0.0)

        # Scale to -0.5 to +0.5 range for scoring factor
        # Also consider news volume (more news = higher confidence)
        count = sentiment.get('count', 0)
        volume_factor = min(count / 10.0, 1.0)  # Cap at 10 articles

        impact = weighted * volume_factor * 0.5  # Max impact ±0.5
        return max(-0.5, min(0.5, impact))

    def get_sector_sentiment(self, sector: str, hours: int = 24) -> Dict:
        """Get sentiment for sector (placeholder - would need sector mapping)."""
        return {'score': 0.0, 'label': 'neutral', 'count': 0}

    def get_sector_sentiment(self, sector: str, hours: int = 24) -> Dict:
        """Get sentiment for sector (placeholder - would need sector mapping)."""
        return {'score': 0.0, 'label': 'neutral', 'count': 0}

    def is_high_uncertainty(self, symbol: str, date: datetime = None) -> bool:
        """Check if high uncertainty period for symbol (earnings, major news)."""
        if date is None:
            date = datetime.now()

        # Check earnings calendar (placeholder)
        # Check major negative news
        sentiment = self.get_symbol_sentiment(symbol, hours=48)
        threshold = self.news_config.get('avoid_threshold', -0.5)

        return sentiment['score'] < threshold

    def get_earnings_calendar(self, symbols: List[str], days_ahead: int = 30) -> Dict:
        """Get upcoming earnings dates (placeholder - would integrate with NSE/calendar API)."""
        return {}


def create_news_fetcher(config: dict) -> NewsFetcher:
    return NewsFetcher(config)


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    fetcher = create_news_fetcher(config)

    # Test fetch
    news_df = fetcher.fetch_and_process(['RELIANCE', 'TCS', 'HDFCBANK'])
    print(f"Fetched {len(news_df)} news entries")

    if not news_df.empty:
        print(news_df[['source', 'title', 'symbols', 'sentiment_label', 'sentiment_score']].head(10))

    # Test symbol sentiment
    sent = fetcher.get_symbol_sentiment('RELIANCE')
    print(f"\nRELIANCE sentiment: {sent}")