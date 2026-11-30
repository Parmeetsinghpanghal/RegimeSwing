import sys
sys.path.insert(0, '.')

# Test all imports
try:
    from data.fetcher import create_fetcher
    print('✓ data.fetcher')
except Exception as e:
    print(f'✗ data.fetcher: {e}')

try:
    from data.institutional import create_institutional_tracker
    print('✓ data.institutional')
except Exception as e:
    print(f'✗ data.institutional: {e}')

try:
    from data.fundamental_analyst import create_fundamental_analyst
    print('✓ data.fundamental_analyst')
except Exception as e:
    print(f'✗ data.fundamental_analyst: {e}')

try:
    from data.news_fetcher import create_news_fetcher
    print('✓ data.news_fetcher')
except Exception as e:
    print(f'✗ data.news_fetcher: {e}')

try:
    from indicators.technical import add_all_indicators
    print('✓ indicators.technical')
except Exception as e:
    print(f'✗ indicators.technical: {e}')

try:
    from indicators.regime import RegimeDetector
    print('✓ indicators.regime')
except Exception as e:
    print(f'✗ indicators.regime: {e}')

try:
    from indicators.smc import detect_all_smc, get_smc_confluence
    print('✓ indicators.smc')
except Exception as e:
    print(f'✗ indicators.smc: {e}')

try:
    from strategies.scoring import create_scorer
    print('✓ strategies.scoring')
except Exception as e:
    print(f'✗ strategies.scoring: {e}')

try:
    from strategies.swing import run_all_strategies
    print('✓ strategies.swing')
except Exception as e:
    print(f'✗ strategies.swing: {e}')

try:
    from papertrade.engine import PaperTradingEngine
    print('✓ papertrade.engine')
except Exception as e:
    print(f'✗ papertrade.engine: {e}')

try:
    from dashboard.app import main
    print('✓ dashboard.app')
except Exception as e:
    print(f'✗ dashboard.app: {e}')

print('\nDone!')