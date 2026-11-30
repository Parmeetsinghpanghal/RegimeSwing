"""
Smart Money Concepts (SMC) Indicators
Detects Break of Structure (BoS), Order Blocks (OB), Fair Value Gaps (FVG), Liquidity Sweeps
Pure pandas implementation - no external dependencies
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Literal
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SMCType(Enum):
    BOS_BULLISH = "bos_bullish"
    BOS_BEARISH = "bos_bearish"
    OB_BULLISH = "ob_bullish"
    OB_BEARISH = "ob_bearish"
    FVG_BULLISH = "fvg_bullish"
    FVG_BEARISH = "fvg_bearish"
    LIQUIDITY_SWEEP_HIGH = "liquidity_sweep_high"
    LIQUIDITY_SWEEP_LOW = "liquidity_sweep_low"


class TrendDirection(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass
class SMCLevel:
    """Smart Money Concept level"""
    type: SMCType
    price_high: float
    price_low: float
    timestamp: pd.Timestamp
    strength: float  # 0-1
    index: int
    metadata: Dict = None

    @property
    def mid_price(self) -> float:
        return (self.price_high + self.price_low) / 2

    @property
    def size(self) -> float:
        return abs(self.price_high - self.price_low)

    def to_dict(self) -> Dict:
        return {
            'type': self.type.value,
            'price_high': self.price_high,
            'price_low': self.price_low,
            'mid_price': self.mid_price,
            'timestamp': self.timestamp.isoformat() if isinstance(self.timestamp, pd.Timestamp) else str(self.timestamp),
            'strength': self.strength,
            'index': self.index,
            'metadata': self.metadata or {}
        }


def get_swing_points(df: pd.DataFrame, left_bars: int = 5, right_bars: int = 5) -> Tuple[List[int], List[int]]:
    """
    Find swing high and low indices using fractal method.

    Args:
        df: DataFrame with OHLCV data
        left_bars: Bars to left for confirmation
        right_bars: Bars to right for confirmation

    Returns:
        (swing_high_indices, swing_low_indices)
    """
    highs = df['High'].values
    lows = df['Low'].values
    n = len(df)

    swing_highs = []
    swing_lows = []

    for i in range(left_bars, n - right_bars):
        # Swing high: higher than left_bars on left AND right_bars on right
        is_swing_high = True
        for j in range(1, left_bars + 1):
            if highs[i - j] >= highs[i]:
                is_swing_high = False
                break
        if is_swing_high:
            for j in range(1, right_bars + 1):
                if highs[i + j] > highs[i]:
                    is_swing_high = False
                    break
        if is_swing_high:
            swing_highs.append(i)

        # Swing low: lower than left_bars on left AND right_bars on right
        is_swing_low = True
        for j in range(1, left_bars + 1):
            if lows[i - j] <= lows[i]:
                is_swing_low = False
                break
        if is_swing_low:
            for j in range(1, right_bars + 1):
                if lows[i + j] < lows[i]:
                    is_swing_low = False
                    break
        if is_swing_low:
            swing_lows.append(i)

    return swing_highs, swing_lows


def detect_bos(df: pd.DataFrame, swing_lookback: int = 5) -> List[SMCLevel]:
    """
    Detect Break of Structure (BoS).

    Bullish BoS: Price breaks above recent swing high, confirming uptrend continuation
    Bearish BoS: Price breaks below recent swing low, confirming downtrend continuation
    """
    bos_levels = []
    swing_highs, swing_lows = get_swing_points(df, swing_lookback, swing_lookback)

    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return bos_levels

    highs = df['High'].values
    lows = df['Low'].values
    closes = df['Close'].values
    timestamps = df.index

    # Track trend structure
    # Bullish: Higher highs and higher lows
    # Bearish: Lower highs and lower lows

    for i in range(1, len(swing_highs)):
        prev_high_idx = swing_highs[i-1]
        curr_high_idx = swing_highs[i]

        # Bullish BoS: Current swing high > Previous swing high AND price closes above it
        if highs[curr_high_idx] > highs[prev_high_idx]:
            # Check if price actually broke and closed above
            for j in range(prev_high_idx + 1, min(curr_high_idx + 10, len(df))):
                if closes[j] > highs[prev_high_idx]:
                    strength = min((closes[j] - highs[prev_high_idx]) / highs[prev_high_idx] * 100, 1.0)
                    bos_levels.append(SMCLevel(
                        type=SMCType.BOS_BULLISH,
                        price_high=highs[prev_high_idx] * 1.002,
                        price_low=highs[prev_high_idx] * 0.998,
                        timestamp=timestamps[j],
                        strength=max(0.6, min(strength, 0.95)),
                        index=j,
                        metadata={
                            'broken_level': highs[prev_high_idx],
                            'break_price': closes[j],
                            'swing_high_idx': prev_high_idx
                        }
                    ))
                    break

    for i in range(1, len(swing_lows)):
        prev_low_idx = swing_lows[i-1]
        curr_low_idx = swing_lows[i]

        # Bearish BoS: Current swing low < Previous swing low AND price closes below it
        if lows[curr_low_idx] < lows[prev_low_idx]:
            for j in range(prev_low_idx + 1, min(curr_low_idx + 10, len(df))):
                if closes[j] < lows[prev_low_idx]:
                    strength = min((lows[prev_low_idx] - closes[j]) / lows[prev_low_idx] * 100, 1.0)
                    bos_levels.append(SMCLevel(
                        type=SMCType.BOS_BEARISH,
                        price_high=lows[prev_low_idx] * 1.002,
                        price_low=lows[prev_low_idx] * 0.998,
                        timestamp=timestamps[j],
                        strength=max(0.6, min(strength, 0.95)),
                        index=j,
                        metadata={
                            'broken_level': lows[prev_low_idx],
                            'break_price': closes[j],
                            'swing_low_idx': prev_low_idx
                        }
                    ))
                    break

    return bos_levels


def detect_order_blocks(df: pd.DataFrame, swing_lookback: int = 5, min_body_pct: float = 0.3) -> List[SMCLevel]:
    """
    Detect Order Blocks (OB).

    Bullish OB: Last down-candle before an up-move that breaks structure
    Bearish OB: Last up-candle before a down-move that breaks structure

    OB is the candle that initiates the move - institutional entry point
    """
    ob_levels = []
    swing_highs, swing_lows = get_swing_points(df, swing_lookback, swing_lookback)

    if len(swing_highs) < 1 or len(swing_lows) < 1:
        return ob_levels

    opens = df['Open'].values
    highs = df['High'].values
    lows = df['Low'].values
    closes = df['Close'].values
    timestamps = df.index

    # Bullish Order Blocks: Look before swing lows (start of up-move)
    for low_idx in swing_lows:
        # Look back for the last bearish candle with strong body before the up-move
        search_start = max(0, low_idx - 10)
        for i in range(low_idx - 1, search_start - 1, -1):
            body = abs(closes[i] - opens[i])
            total_range = highs[i] - lows[i]
            body_pct = body / total_range if total_range > 0 else 0

            # Must be bearish candle with decent body
            if closes[i] < opens[i] and body_pct >= min_body_pct:
                # This is a bullish OB - last sell candle before buyers stepped in
                ob_levels.append(SMCLevel(
                    type=SMCType.OB_BULLISH,
                    price_high=opens[i],
                    price_low=closes[i],
                    timestamp=timestamps[i],
                    strength=min(0.5 + body_pct * 0.5, 0.9),
                    index=i,
                    metadata={
                        'candle_index': i,
                        'swing_low_idx': low_idx,
                        'body_pct': body_pct,
                        'ob_high': max(opens[i], closes[i]),
                        'ob_low': min(opens[i], closes[i])
                    }
                ))
                break

    # Bearish Order Blocks: Look before swing highs (start of down-move)
    for high_idx in swing_highs:
        search_start = max(0, high_idx - 10)
        for i in range(high_idx - 1, search_start - 1, -1):
            body = abs(closes[i] - opens[i])
            total_range = highs[i] - lows[i]
            body_pct = body / total_range if total_range > 0 else 0

            # Must be bullish candle with decent body
            if closes[i] > opens[i] and body_pct >= min_body_pct:
                ob_levels.append(SMCLevel(
                    type=SMCType.OB_BEARISH,
                    price_high=closes[i],
                    price_low=opens[i],
                    timestamp=timestamps[i],
                    strength=min(0.5 + body_pct * 0.5, 0.9),
                    index=i,
                    metadata={
                        'candle_index': i,
                        'swing_high_idx': high_idx,
                        'body_pct': body_pct,
                        'ob_high': max(opens[i], closes[i]),
                        'ob_low': min(opens[i], closes[i])
                    }
                ))
                break

    return ob_levels


def detect_fvg(df: pd.DataFrame, min_gap_pct: float = 0.001) -> List[SMCLevel]:
    """
    Detect Fair Value Gaps (FVG) - 3 candle pattern.

    Bullish FVG: Candle 1 high < Candle 3 low (gap between 1 and 3)
    Bearish FVG: Candle 1 low > Candle 3 high (gap between 1 and 3)

    FVG represents imbalance - price tends to return to fill the gap
    """
    fvg_levels = []

    if len(df) < 3:
        return fvg_levels

    opens = df['Open'].values
    highs = df['High'].values
    lows = df['Low'].values
    closes = df['Close'].values
    timestamps = df.index

    for i in range(2, len(df)):
        c1_high, c1_low = highs[i-2], lows[i-2]
        c2_high, c2_low = highs[i-1], lows[i-1]
        c3_high, c3_low = highs[i], lows[i]

        # Bullish FVG: Gap between candle 1 high and candle 3 low
        # Candle 2 is the impulse candle
        if c1_high < c3_low:
            gap_size = c3_low - c1_high
            gap_pct = gap_size / c1_high

            if gap_pct >= min_gap_pct:
                # Check candle 2 is bullish (impulse up)
                if closes[i-1] > opens[i-1]:
                    strength = min(0.5 + gap_pct * 100, 0.95)
                    fvg_levels.append(SMCLevel(
                        type=SMCType.FVG_BULLISH,
                        price_high=c3_low,
                        price_low=c1_high,
                        timestamp=timestamps[i],
                        strength=strength,
                        index=i,
                        metadata={
                            'candle1_idx': i-2,
                            'candle2_idx': i-1,
                            'candle3_idx': i,
                            'gap_size': gap_size,
                            'gap_pct': gap_pct
                        }
                    ))

        # Bearish FVG: Gap between candle 1 low and candle 3 high
        if c1_low > c3_high:
            gap_size = c1_low - c3_high
            gap_pct = gap_size / c1_low

            if gap_pct >= min_gap_pct:
                # Check candle 2 is bearish (impulse down)
                if closes[i-1] < opens[i-1]:
                    strength = min(0.5 + gap_pct * 100, 0.95)
                    fvg_levels.append(SMCLevel(
                        type=SMCType.FVG_BEARISH,
                        price_high=c1_low,
                        price_low=c3_high,
                        timestamp=timestamps[i],
                        strength=strength,
                        index=i,
                        metadata={
                            'candle1_idx': i-2,
                            'candle2_idx': i-1,
                            'candle3_idx': i,
                            'gap_size': gap_size,
                            'gap_pct': gap_pct
                        }
                    ))

    return fvg_levels


def detect_liquidity_sweeps(df: pd.DataFrame, equal_threshold_pct: float = 0.002,
                            lookback: int = 20) -> List[SMCLevel]:
    """
    Detect Liquidity Sweeps - price sweeps equal highs/lows then reverses.

    High sweep: Wick touches equal high level, then candle closes back below
    Low sweep: Wick touches equal low level, then candle closes back above

    Indicates stop hunt before reversal
    """
    sweep_levels = []

    if len(df) < lookback + 5:
        return sweep_levels

    highs = df['High'].values
    lows = df['Low'].values
    closes = df['Close'].values
    opens = df['Open'].values
    timestamps = df.index

    # Find equal highs (resistance levels tested multiple times)
    for i in range(lookback, len(df) - 2):
        current_high = highs[i]

        # Count how many times this level was tested in lookback period
        tests = 0
        for j in range(i - lookback, i):
            if abs(highs[j] - current_high) / current_high <= equal_threshold_pct:
                tests += 1

        # If level tested 2+ times, it's a liquidity level
        if tests >= 2:
            # Check next 2-3 candles for sweep
            for k in range(i + 1, min(i + 4, len(df))):
                # High sweep: wick goes above, closes below
                if highs[k] > current_high * (1 + equal_threshold_pct) and closes[k] < current_high:
                    sweep_pct = (highs[k] - current_high) / current_high
                    sweep_levels.append(SMCLevel(
                        type=SMCType.LIQUIDITY_SWEEP_HIGH,
                        price_high=highs[k],
                        price_low=current_high,
                        timestamp=timestamps[k],
                        strength=min(0.6 + sweep_pct * 50, 0.9),
                        index=k,
                        metadata={
                            'liquidity_level': current_high,
                            'sweep_high': highs[k],
                            'tests_before': tests,
                            'sweep_candle': k
                        }
                    ))
                    break

    # Find equal lows (support levels tested multiple times)
    for i in range(lookback, len(df) - 2):
        current_low = lows[i]

        tests = 0
        for j in range(i - lookback, i):
            if abs(lows[j] - current_low) / current_low <= equal_threshold_pct:
                tests += 1

        if tests >= 2:
            for k in range(i + 1, min(i + 4, len(df))):
                # Low sweep: wick goes below, closes above
                if lows[k] < current_low * (1 - equal_threshold_pct) and closes[k] > current_low:
                    sweep_pct = (current_low - lows[k]) / current_low
                    sweep_levels.append(SMCLevel(
                        type=SMCType.LIQUIDITY_SWEEP_LOW,
                        price_high=current_low,
                        price_low=lows[k],
                        timestamp=timestamps[k],
                        strength=min(0.6 + sweep_pct * 50, 0.9),
                        index=k,
                        metadata={
                            'liquidity_level': current_low,
                            'sweep_low': lows[k],
                            'tests_before': tests,
                            'sweep_candle': k
                        }
                    ))
                    break

    return sweep_levels


def detect_all_smc(df: pd.DataFrame, config: Dict = None) -> Dict[str, List[SMCLevel]]:
    """
    Detect all SMC patterns for a symbol.

    Args:
        df: DataFrame with OHLCV data
        config: Optional configuration dict

    Returns:
        Dict with keys: 'bos', 'order_blocks', 'fvg', 'liquidity_sweeps'
    """
    if config is None:
        config = {}

    swing_lookback = config.get('swing_lookback', 5)
    min_fvg_size = config.get('min_fvg_size', 0.001)
    equal_threshold = config.get('equal_threshold_pct', 0.002)
    liquidity_lookback = config.get('liquidity_lookback', 20)

    return {
        'bos': detect_bos(df, swing_lookback),
        'order_blocks': detect_order_blocks(df, swing_lookback),
        'fvg': detect_fvg(df, min_fvg_size),
        'liquidity_sweeps': detect_liquidity_sweeps(df, equal_threshold, liquidity_lookback)
    }


def add_smc_to_dataframe(df: pd.DataFrame, config: Dict = None) -> pd.DataFrame:
    """
    Add SMC columns to MultiIndex DataFrame.
    Adds columns for each SMC type with level info.
    """
    if not isinstance(df.index, pd.MultiIndex):
        df = df.copy()
        df['Symbol'] = 'UNKNOWN'
        df = df.set_index('Symbol', append=True).reorder_levels(['Symbol', df.index.names[0]])
        df.sort_index(inplace=True)

    symbols = df.index.get_level_values('Symbol').unique()
    results = []

    for symbol in symbols:
        sym_df = df.xs(symbol, level='Symbol').copy()
        smc_data = detect_all_smc(sym_df, config)

        # Add columns for nearest SMC levels
        n = len(sym_df)
        for smc_type in ['bos', 'order_blocks', 'fvg', 'liquidity_sweeps']:
            levels = smc_data[smc_type]

            # For each bar, find nearest level of this type
            nearest_high = [np.nan] * n
            nearest_low = [np.nan] * n
            nearest_strength = [0.0] * n
            nearest_dist_pct = [np.nan] * n

            for i in range(n):
                current_price = sym_df['Close'].iloc[i]
                relevant_levels = [l for l in levels if l.index <= i]

                if relevant_levels:
                    # Get most recent strong level
                    best = max(relevant_levels, key=lambda x: x.strength)
                    nearest_high[i] = best.price_high
                    nearest_low[i] = best.price_low
                    nearest_strength[i] = best.strength
                    nearest_dist_pct[i] = (best.mid_price - current_price) / current_price * 100

            sym_df[f'SMC_{smc_type.upper()}_High'] = nearest_high
            sym_df[f'SMC_{smc_type.upper()}_Low'] = nearest_low
            sym_df[f'SMC_{smc_type.upper()}_Strength'] = nearest_strength
            sym_df[f'SMC_{smc_type.upper()}_Dist_Pct'] = nearest_dist_pct

        # Add count columns
        for smc_type in ['bos', 'order_blocks', 'fvg', 'liquidity_sweeps']:
            count_at_bar = [0] * n
            for level in smc_data[smc_type]:
                if level.index < n:
                    count_at_bar[level.index] += 1
            sym_df[f'SMC_{smc_type.upper()}_Count'] = count_at_bar

        sym_df['Symbol'] = symbol
        results.append(sym_df)

    if results:
        combined = pd.concat(results)
        combined.set_index('Symbol', append=True, inplace=True)
        combined = combined.reorder_levels(['Symbol', combined.index.names[0]])
        combined.sort_index(inplace=True)
        return combined
    return df


def get_smc_confluence(df: pd.DataFrame, price: float, tolerance_pct: float = 0.005) -> Dict:
    """
    Check SMC confluence at a specific price level.

    Returns dict with confluence info for entry/exit decisions.
    """
    if isinstance(df.index, pd.MultiIndex):
        # Assume single symbol or get first
        symbols = df.index.get_level_values('Symbol').unique()
        if len(symbols) > 0:
            df = df.xs(symbols[0], level='Symbol')

    smc_data = detect_all_smc(df)
    price_low = price * (1 - tolerance_pct)
    price_high = price * (1 + tolerance_pct)

    confluence = {
        'price': price,
        'bos_confluence': False,
        'ob_confluence': False,
        'fvg_confluence': False,
        'sweep_confluence': False,
        'total_score': 0.0,
        'levels': []
    }

    # Check BoS
    for level in smc_data['bos']:
        if level.price_low <= price_high and level.price_high >= price_low:
            confluence['bos_confluence'] = True
            confluence['total_score'] += level.strength * 0.3
            confluence['levels'].append(f"BoS: {level.type.value} @ {level.mid_price:.2f} (str: {level.strength:.2f})")

    # Check Order Blocks
    for level in smc_data['order_blocks']:
        if level.price_low <= price_high and level.price_high >= price_low:
            confluence['ob_confluence'] = True
            confluence['total_score'] += level.strength * 0.3
            confluence['levels'].append(f"OB: {level.type.value} @ {level.mid_price:.2f} (str: {level.strength:.2f})")

    # Check FVG
    for level in smc_data['fvg']:
        if level.price_low <= price_high and level.price_high >= price_low:
            confluence['fvg_confluence'] = True
            confluence['total_score'] += level.strength * 0.2
            confluence['levels'].append(f"FVG: {level.type.value} @ {level.mid_price:.2f} (str: {level.strength:.2f})")

    # Check Liquidity Sweeps
    for level in smc_data['liquidity_sweeps']:
        if level.price_low <= price_high and level.price_high >= price_low:
            confluence['sweep_confluence'] = True
            confluence['total_score'] += level.strength * 0.2
            confluence['levels'].append(f"Sweep: {level.type.value} @ {level.mid_price:.2f} (str: {level.strength:.2f})")

    confluence['total_score'] = min(confluence['total_score'], 1.0)
    return confluence


if __name__ == "__main__":
    import yfinance as yf
    import logging

    logging.basicConfig(level=logging.INFO)

    # Test with RELIANCE
    df = yf.download("RELIANCE.NS", period="6mo", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.capitalize() for c in df.columns]

    print("Testing SMC detection...")

    # Detect all
    smc_data = detect_all_smc(df)

    for key, levels in smc_data.items():
        print(f"\n{key.upper()}: {len(levels)} levels")
        for level in levels[-5:]:  # Show last 5
            print(f"  {level.type.value} @ {level.mid_price:.2f} | Str: {level.strength:.2f} | Idx: {level.index}")

    # Test confluence
    current_price = df['Close'].iloc[-1]
    confluence = get_smc_confluence(df, current_price)
    print(f"\nConfluence at {current_price:.2f}:")
    print(f"  Score: {confluence['total_score']:.2f}")
    print(f"  BoS: {confluence['bos_confluence']}, OB: {confluence['ob_confluence']}, "
          f"FVG: {confluence['fvg_confluence']}, Sweep: {confluence['sweep_confluence']}")
    for l in confluence['levels']:
        print(f"  - {l}")

    # Test adding to dataframe
    df_smc = add_smc_to_dataframe(df, {
        'swing_lookback': 5,
        'min_fvg_size': 0.001,
        'equal_threshold_pct': 0.002,
        'liquidity_lookback': 20
    })

    smc_cols = [c for c in df_smc.columns if c.startswith('SMC_')]
    print(f"\nAdded SMC columns: {len(smc_cols)}")
    print(df_smc[smc_cols].tail())