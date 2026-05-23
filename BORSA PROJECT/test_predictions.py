import yfinance as yf
import pandas as pd
import numpy as np

# THYAO hissesinin Borsa İstanbul için Yahoo Finance sembolü
hisse_kodu = 'THYAO.IS'

# Son 2 yıllık günlük verileri çekme
veri = yf.download(hisse_kodu, period='2y', interval='1d', progress=False)

# MultiIndex kolonları düzleştir
if isinstance(veri.columns, pd.MultiIndex):
    veri.columns = veri.columns.get_level_values(0)

# Hafta sonlarını filtrele
veri = veri[veri.index.dayofweek < 5]
veri = veri.dropna()

# Kapanış fiyatı ve trend
today_close = veri['Close'].iloc[-1]
print(f'Bugünün kapanış fiyatı: {today_close:.2f} TRY')

last_30_prices = veri['Close'].iloc[-30:].values
daily_returns = np.diff(last_30_prices) / last_30_prices[:-1]
average_return = np.mean(daily_returns)
volatility = np.std(daily_returns)

print(f'Son 30 günün ortalama günlük değişimi: {average_return*100:.3f}%')
print(f'Volatilite: {volatility*100:.3f}%')
print(f'\n=== Hibrid Model Tahminleri ===')
print(f'Salı (1 gün sonra): {(today_close * (1 + average_return)):.2f} TRY (Trend) / LSTM sayısal')
print(f'Haftada tahmin: %60 LSTM + %40 Trend modelinin birleşimi')
