"""
Indian Fundamental Analyst - XBRL/Financial Data Parser
Fetches and analyzes Indian company financials for quality scoring
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sqlite3
import logging
import re
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class FundamentalAnalyst:
    """
    Analyzes Indian company fundamentals from multiple sources:
    - Screener.in (unofficial API)
    - NSE/BSE financial data
    - MCA XBRL filings (when available)
    - Calculates quality scores: Piotroski F-Score, Beneish M-Score
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.fund_config = self.config.get('fundamental', {})
        self.cache_dir = Path("data/cache/fundamental")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_days = self.fund_config.get('cache_days', 7)
        self._init_db()

        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        })

    def _init_db(self):
        """Initialize SQLite cache database."""
        db_path = self.cache_dir / "fundamental_cache.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS financials (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    period TEXT NOT NULL,
                    period_type TEXT NOT NULL,  -- 'quarterly' or 'annual'
                    revenue REAL,
                    net_profit REAL,
                    eps REAL,
                    roe REAL,
                    roce REAL,
                    debt_to_equity REAL,
                    interest_coverage REAL,
                    promoter_holding REAL,
                    fii_holding REAL,
                    dii_holding REAL,
                    book_value REAL,
                    dividend_yield REAL,
                    pe_ratio REAL,
                    pb_ratio REAL,
                    current_ratio REAL,
                    quick_ratio REAL,
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, period, period_type)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS quality_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    piotroski_score INTEGER,
                    beneish_score REAL,
                    quality_score REAL,  -- 0-100 composite
                    flags TEXT,  -- JSON array of warning flags
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_financials_symbol ON financials(symbol)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_quality_symbol ON quality_scores(symbol)")
            conn.commit()

    def _get_cache_db(self) -> Path:
        return self.cache_dir / "fundamental_cache.db"

    def _is_cache_fresh(self, symbol: str, max_age_days: int = None) -> bool:
        """Check if cached quality score is fresh."""
        max_age = max_age_days or self.ttl_days
        db_path = self._get_cache_db()
        if not db_path.exists():
            return False
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT fetched_at FROM quality_scores WHERE symbol = ?",
                (symbol,)
            ).fetchone()
            if not row or not row[0]:
                return False
            last_fetch = datetime.fromisoformat(row[0])
            return datetime.now() - last_fetch < timedelta(days=max_age)

    def fetch_screener_data(self, symbol: str) -> Dict:
        """
        Fetch financial data from Screener.in (unofficial).
        Returns dict with key financial metrics.
        """
        # Check cache first
        if self._is_cache_fresh(symbol):
            with sqlite3.connect(self._get_cache_db()) as conn:
                row = conn.execute(
                    "SELECT * FROM quality_scores WHERE symbol = ?",
                    (symbol,)
                ).fetchone()
                if row:
                    return {
                        'piotroski_score': row[1],
                        'beneish_score': row[2],
                        'quality_score': row[3],
                        'flags': row[4],
                    }

        try:
            # Try Screener.in
            url = f"https://www.screener.in/company/{symbol}/consolidated/"
            response = self.session.get(url, timeout=15)
            if response.status_code == 200:
                return self._parse_screener(response.text, symbol)
        except Exception as e:
            logger.warning(f"Screener fetch failed for {symbol}: {e}")

        # Fallback: try NSE API
        try:
            return self._fetch_nse_financials(symbol)
        except Exception as e:
            logger.warning(f"NSE financials failed for {symbol}: {e}")

        return {}

    def _parse_screener(self, html: str, symbol: str) -> Dict:
        """Parse Screener.in HTML for financial data."""
        soup = BeautifulSoup(html, 'html.parser')

        # Extract key ratios from the ratio section
        ratios = {}
        ratio_section = soup.find('section', {'id': 'ratios'})
        if ratio_section:
            for row in ratio_section.find_all('tr'):
                cells = row.find_all('td')
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True)
                    value = cells[1].get_text(strip=True)
                    ratios[key] = value

        # Extract financial tables
        financials = {}
        for section_id in ['profit-loss', 'balance-sheet', 'cash-flow']:
            section = soup.find('section', {'id': section_id})
            if section:
                financials[section_id] = self._parse_financial_table(section)

        # Calculate quality scores
        piotroski = self._calculate_piotroski(financials, ratios)
        beneish = self._calculate_beneish(financials, ratios)
        quality = self._calculate_quality_score(piotroski, beneish, ratios)

        result = {
            'symbol': symbol,
            'ratios': ratios,
            'financials': financials,
            'piotroski_score': piotroski,
            'beneish_score': beneish,
            'quality_score': quality,
            'flags': self._generate_flags(piotroski, beneish, ratios),
        }

        # Cache
        self._cache_quality(symbol, result)
        self._cache_financials(symbol, financials, ratios)

        return result

    def _parse_financial_table(self, section) -> List[Dict]:
        """Parse financial statement table."""
        rows = []
        table = section.find('table')
        if not table:
            return rows

        headers = []
        for th in table.find_all('th'):
            headers.append(th.get_text(strip=True))

        for tr in table.find_all('tr'):
            cells = tr.find_all(['td', 'th'])
            if len(cells) >= 2:
                row_data = {}
                for i, cell in enumerate(cells):
                    if i < len(headers):
                        row_data[headers[i]] = cell.get_text(strip=True)
                rows.append(row_data)

        return rows

    def _calculate_piotroski(self, financials: Dict, ratios: Dict) -> int:
        """
        Calculate Piotroski F-Score (0-9).
        9 criteria: profitability (4), leverage/liquidity (3), operating efficiency (2).
        """
        score = 0

        try:
            # 1. Positive ROA (Net Income / Total Assets)
            roa = self._safe_float(ratios.get('ROA %', ratios.get('Return on Assets', 0)))
            if roa > 0:
                score += 1

            # 2. Positive Operating Cash Flow
            ocf = self._safe_float(ratios.get('Operating Cash Flow', 0))
            if ocf > 0:
                score += 1

            # 3. ROA improving (current > prior year)
            # Would need historical data - simplified
            score += 1  # Placeholder

            # 4. Quality of Earnings (OCF > Net Income)
            net_income = self._safe_float(ratios.get('Net Profit', 0))
            if ocf > net_income:
                score += 1

            # 5. Decreasing Leverage (Debt/Equity down)
            de_current = self._safe_float(ratios.get('Debt to Equity', 0))
            if de_current < 1:
                score += 1

            # 6. Improving Liquidity (Current Ratio up)
            cr = self._safe_float(ratios.get('Current Ratio', 0))
            if cr > 1.5:
                score += 1

            # 7. No dilution (shares not increased significantly)
            # Simplified check
            score += 1

            # 8. Improving Gross Margin
            gm = self._safe_float(ratios.get('Gross Profit Margin %', 0))
            if gm > 20:
                score += 1

            # 9. Improving Asset Turnover
            at = self._safe_float(ratios.get('Asset Turnover', 0))
            if at > 0.5:
                score += 1

        except Exception as e:
            logger.warning(f"Piotroski calculation error: {e}")

        return min(score, 9)

    def _calculate_beneish(self, financials: Dict, ratios: Dict) -> float:
        """
        Calculate Beneish M-Score for earnings manipulation detection.
        M-Score > -2.22 suggests manipulation risk.
        """
        try:
            # Simplified M-Score using available ratios
            # DSRI = Days Sales Receivable Index
            # GMI = Gross Margin Index
            # AQI = Asset Quality Index
            # SGI = Sales Growth Index
            # DEPI = Depreciation Index
            # SGAI = Sales General & Admin Index
            # LVGI = Leverage Index
            # TATA = Total Accruals to Total Assets

            # Simplified heuristic using available data
            m_score = -2.5  # Default safe score

            # Check for red flags
            receivables_growth = self._safe_float(ratios.get('Receivables Growth %', 0))
            sales_growth = self._safe_float(ratios.get('Sales Growth %', 0))
            if receivables_growth > sales_growth * 1.5:
                m_score += 0.5  # DSRI flag

            gm_change = self._safe_float(ratios.get('Gross Margin Change %', 0))
            if gm_change < -5:
                m_score += 0.5  # GMI flag

            de = self._safe_float(ratios.get('Debt to Equity', 0))
            if de > 2:
                m_score += 0.5  # LVGI flag

            return m_score

        except Exception as e:
            logger.warning(f"Beneish calculation error: {e}")
            return -2.5

    def _calculate_quality_score(self, piotroski: int, beneish: float, ratios: Dict) -> float:
        """Calculate composite quality score (0-100)."""
        score = 0

        # Piotroski component (0-9) -> 0-40 points
        score += (piotroski / 9) * 40

        # Beneish component (-3 to -2) -> 0-30 points (lower is better)
        if beneish < -2.22:
            score += 30
        elif beneish < -1.78:
            score += 20
        elif beneish < -1.0:
            score += 10

        # Financial health ratios -> 0-30 points
        roe = self._safe_float(ratios.get('ROE %', 0))
        roce = self._safe_float(ratios.get('ROCE %', 0))
        de = self._safe_float(ratios.get('Debt to Equity', 0))
        cr = self._safe_float(ratios.get('Current Ratio', 0))
        ic = self._safe_float(ratios.get('Interest Coverage', 0))

        if roe > 15:
            score += 10
        elif roe > 10:
            score += 5

        if roce > 15:
            score += 10
        elif roce > 10:
            score += 5

        if de < 0.5:
            score += 5
        elif de < 1:
            score += 3

        if cr > 1.5:
            score += 5
        elif cr > 1:
            score += 3

        if ic > 5:
            score += 5
        elif ic > 3:
            score += 3

        return min(score, 100)

    def _generate_flags(self, piotroski: int, beneish: float, ratios: Dict) -> List[str]:
        """Generate warning flags."""
        flags = []

        if piotroski <= 3:
            flags.append("LOW_PIOTROSKI")

        if beneish > -2.22:
            flags.append("BENEISH_MANIPULATION_RISK")

        de = self._safe_float(ratios.get('Debt to Equity', 0))
        if de > 2:
            flags.append("HIGH_LEVERAGE")

        cr = self._safe_float(ratios.get('Current Ratio', 0))
        if cr < 1:
            flags.append("LIQUIDITY_RISK")

        ic = self._safe_float(ratios.get('Interest Coverage', 0))
        if ic < 2:
            flags.append("INTEREST_COVERAGE_RISK")

        promoter_pledge = self._safe_float(ratios.get('Promoter Pledge %', 0))
        if promoter_pledge > 20:
            flags.append("HIGH_PROMOTER_PLEDGE")

        return flags

    def _safe_float(self, value) -> float:
        """Safely convert to float."""
        try:
            if isinstance(value, str):
                # Remove % and commas
                value = value.replace('%', '').replace(',', '').replace(' ', '')
            return float(value)
        except (ValueError, TypeError):
            return 0.0

    def _fetch_nse_financials(self, symbol: str) -> Dict:
        """Fetch financials from NSE API (placeholder)."""
        # Would implement NSE API integration
        return {}

    def _cache_quality(self, symbol: str, result: Dict):
        """Cache quality scores."""
        db_path = self._get_cache_db()
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO quality_scores
                (symbol, piotroski_score, beneish_score, quality_score, flags)
                VALUES (?, ?, ?, ?, ?)
            """, (
                symbol,
                result.get('piotroski_score', 0),
                result.get('beneish_score', 0),
                result.get('quality_score', 0),
                str(result.get('flags', []))
            ))
            conn.commit()

    def _cache_financials(self, symbol: str, financials: Dict, ratios: Dict):
        """Cache financial data."""
        # Implementation for caching detailed financials
        pass

    def get_quality_score(self, symbol: str) -> Dict:
        """Get quality score for a symbol (cached or fresh)."""
        data = self.fetch_screener_data(symbol)
        if not data:
            return {
                'quality_score': 50,
                'piotroski_score': 5,
                'beneish_score': -2.5,
                'flags': ['DATA_UNAVAILABLE'],
                'details': {}
            }
        return data


def create_fundamental_analyst(config: Dict = None) -> FundamentalAnalyst:
    """Factory function."""
    return FundamentalAnalyst(config)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    analyst = create_fundamental_analyst()

    # Test with RELIANCE
    print("Fetching fundamental data for RELIANCE...")
    result = analyst.get_quality_score('RELIANCE')

    print(f"\nQuality Score: {result.get('quality_score', 0):.1f}/100")
    print(f"Piotroski F-Score: {result.get('piotroski_score', 0)}/9")
    print(f"Beneish M-Score: {result.get('beneish_score', 0):.2f}")
    print(f"Flags: {result.get('flags', [])}")

    if 'ratios' in result:
        print("\nKey Ratios:")
        key_ratios = ['ROE %', 'ROCE %', 'Debt to Equity', 'Current Ratio', 'Interest Coverage', 'Sales Growth %']
        for r in key_ratios:
            if r in result['ratios']:
                print(f"  {r}: {result['ratios'][r]}")