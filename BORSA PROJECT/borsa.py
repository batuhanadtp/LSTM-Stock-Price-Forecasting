import sys
import os
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.regularizers import l2
from datetime import datetime, timedelta
import argparse
import warnings
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description='BIST30 forecasting model')
parser.add_argument('--no-show', action='store_true', help='Do not display matplotlib figures')
parser.add_argument('--symbol', default='THYAO.IS', help='Yahoo Finance symbol for BIST30 stock')
parser.add_argument('--ui', action='store_true', help='Launch the GUI stock selector')
args = parser.parse_args()

if getattr(args, 'ui', False) or len(sys.argv) == 1:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, script_dir)
    try:
        from borsa_ui import BorsaUI
        app = BorsaUI()
        app.mainloop()
    except Exception as exc:
        print(f"Failed to launch GUI: {exc}")
    sys.exit(0)

# ============= TEKNİK İNDİKATÖR FONKSİYONLARI =============
def calculate_ema(data, period):
    """Exponential Moving Average (EMA) hesapla"""
    return data.ewm(span=period, adjust=False).mean()

def calculate_kama(data, period=10, fast_period=2, slow_period=30):
    """Kaufman's Adaptive Moving Average (KAMA) hesapla"""
    change = np.abs(data.diff(period))
    volatility = data.diff().abs().rolling(window=period).sum()
    
    er = change / volatility  # Efficiency Ratio
    er = er.fillna(0)
    
    fastest = 2.0 / (fast_period + 1)
    slowest = 2.0 / (slow_period + 1)
    
    sc = (er * (fastest - slowest) + slowest) ** 2  # Smoothing Constant
    
    kama_values = np.zeros(len(data))
    kama_values[0] = data.iloc[0]
    
    for i in range(1, len(data)):
        kama_values[i] = kama_values[i-1] + sc.iloc[i] * (data.iloc[i] - kama_values[i-1])
    
    return pd.Series(kama_values, index=data.index)

def calculate_supertrend(high, low, close, period=10, multiplier=3.0):
    """SuperTrend göstergesi hesapla"""
    # yfinance bazen tek sembolde bile 2D kolon yapisi dondurebilir.
    if isinstance(high, pd.DataFrame):
        high = high.iloc[:, 0]
    if isinstance(low, pd.DataFrame):
        low = low.iloc[:, 0]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    high = pd.to_numeric(high, errors='coerce')
    low = pd.to_numeric(low, errors='coerce')
    close = pd.to_numeric(close, errors='coerce')

    hl_avg = (high + low) / 2
    basic_ub = hl_avg + multiplier * (high - low).rolling(window=period).std()
    basic_lb = hl_avg - multiplier * (high - low).rolling(window=period).std()
    
    # NaN değerleri doldir
    basic_ub = basic_ub.bfill()
    basic_lb = basic_lb.bfill()
    
    final_ub = basic_ub.copy()
    final_lb = basic_lb.copy()
    
    for i in range(1, len(close)):
        if basic_ub.iloc[i] >= final_ub.iloc[i-1] or close.iloc[i-1] < final_ub.iloc[i-1]:
            final_ub.iloc[i] = basic_ub.iloc[i]
        
        if basic_lb.iloc[i] <= final_lb.iloc[i-1] or close.iloc[i-1] > final_lb.iloc[i-1]:
            final_lb.iloc[i] = basic_lb.iloc[i]
    
    supertrend = pd.Series(index=close.index, dtype=float)
    for i in range(len(close)):
        if close.iloc[i] <= final_ub.iloc[i]:
            supertrend.iloc[i] = final_ub.iloc[i]
        else:
            supertrend.iloc[i] = final_lb.iloc[i]
    
    return supertrend

def calculate_macd(data, fast=12, slow=26, signal=9):
    """MACD (Moving Average Convergence Divergence) hesapla"""
    ema_fast = data.ewm(span=fast, adjust=False).mean()
    ema_slow = data.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_stochastic(high, low, close, k_period=14, d_period=3):
    """Stochastic Oscillator hesapla"""
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    k_percent = 100 * (close - lowest_low) / (highest_high - lowest_low)
    d_percent = k_percent.rolling(window=d_period).mean()
    return k_percent, d_percent

def calculate_atr(high, low, close, period=14):
    """Average True Range (ATR) hesapla"""
    tr1 = high - low
    tr2 = np.abs(high - close.shift())
    tr3 = np.abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def calculate_obv(close, volume):
    """On Balance Volume (OBV) hesapla"""
    obv = np.zeros(len(close))
    obv[0] = volume.iloc[0] if volume.iloc[0] > 0 else 0
    
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            obv[i] = obv[i-1] + volume.iloc[i]
        elif close.iloc[i] < close.iloc[i-1]:
            obv[i] = obv[i-1] - volume.iloc[i]
        else:
            obv[i] = obv[i-1]
    
    return pd.Series(obv, index=close.index)

def calculate_adx(high, low, close, period=14):
    """Average Directional Index (ADX) hesapla"""
    plus_dm = high.diff()
    minus_dm = -low.diff()
    
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0
    
    tr1 = high - low
    tr2 = np.abs(high - close.shift())
    tr3 = np.abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    atr = tr.rolling(window=period).mean()
    
    plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
    
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()
    
    return adx, plus_di, minus_di

def round_to_market_tick(price):
    """Fiyatı BIST benzeri geçerli fiyat adımına yuvarla."""
    if price < 20:
        tick = 0.01
    elif price < 50:
        tick = 0.05
    elif price < 100:
        tick = 0.10
    else:
        tick = 0.25

    return round(round(price / tick) * tick, 2)

# Seçilen BIST30 hissesinin Yahoo Finance sembolü
hisse_kodu = args.symbol
print(f"Seçilen hisse: {hisse_kodu}")

# Son 5 yıllık günlük verileri (Açılış, Kapanış, Hacim vb.) çekme
print("Veriler indiriliyor...")
veri = yf.download(hisse_kodu, period="5y", interval="1d", progress=False)

# Tek sembolde gelen MultiIndex kolonları duzlestir
if isinstance(veri.columns, pd.MultiIndex):
    veri.columns = veri.columns.get_level_values(0)

# Hafta sonlarını (Cumartesi=5, Pazar=6) filtrele
veri = veri[veri.index.dayofweek < 5]  # Sadece Pazartesi-Cuma
# Eksik (NaN) verileri veri setinden tamamen çıkar
veri = veri.dropna()

print(f"Toplam işlem günü: {len(veri)}")
print(f"\nİlk 5 gün:")
print(veri.head())

# ============= TEKNİK İNDİKATÖRLER EKLEME =============
print("\nTeknk göstergeler hesaplanıyor...")
veri['EMA_12'] = calculate_ema(veri['Close'], 12)
veri['EMA_20'] = calculate_ema(veri['Close'], 20)
veri['EMA_26'] = calculate_ema(veri['Close'], 26)
veri['EMA_50'] = calculate_ema(veri['Close'], 50)
veri['EMA_100'] = calculate_ema(veri['Close'], 100)
veri['EMA_200'] = calculate_ema(veri['Close'], 200)
veri['KAMA'] = calculate_kama(veri['Close'], period=10)
veri['SuperTrend'] = calculate_supertrend(veri['High'], veri['Low'], veri['Close'])

# MACD
macd_line, macd_signal, macd_hist = calculate_macd(veri['Close'])
veri['MACD'] = macd_line
veri['MACD_Signal'] = macd_signal
veri['MACD_Hist'] = macd_hist

# Stochastic Oscillator
stoch_k, stoch_d = calculate_stochastic(veri['High'], veri['Low'], veri['Close'])
veri['Stochastic_K'] = stoch_k
veri['Stochastic_D'] = stoch_d

# ATR (Average True Range)
veri['ATR'] = calculate_atr(veri['High'], veri['Low'], veri['Close'])

# OBV (On Balance Volume)
veri['OBV'] = calculate_obv(veri['Close'], veri['Volume'])

# ADX (Average Directional Index)
adx, plus_di, minus_di = calculate_adx(veri['High'], veri['Low'], veri['Close'])
veri['ADX'] = adx
veri['Plus_DI'] = plus_di
veri['Minus_DI'] = minus_di

# Volatilite ve momentum
veri['Volatility'] = veri['Close'].pct_change().rolling(window=10).std()
veri['Momentum'] = veri['Close'].diff(10)

# RSI (Relative Strength Index) hesapla
def calculate_rsi(data, period=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

veri['RSI'] = calculate_rsi(veri['Close'], period=14)

# Bollinger Bands
veri['BB_Middle'] = veri['Close'].rolling(window=20).mean()
veri['BB_Std'] = veri['Close'].rolling(window=20).std()
veri['BB_Upper'] = veri['BB_Middle'] + (veri['BB_Std'] * 2)
veri['BB_Lower'] = veri['BB_Middle'] - (veri['BB_Std'] * 2)

# Göstergeleri normalize etmek için eksik değerleri doldir
veri = veri.bfill()
veri = veri.dropna()

print(f"Göstergeler eklendikten sonra toplam gün: {len(veri)}")

# ============= VERİ HAZIRLAMASI =============
# Kullanılacak özellikler (Geliştirilmiş Feature Selection)
features = ['Close', 'EMA_50', 'RSI', 'MACD', 'Stochastic_K', 'ATR', 'ADX', 'OBV']
# OBV hacim bilgisi taşıdığı için normalize etmek özel dikkat gerekir
data = veri[features].copy()

# OBV'yi ayrı normalize et (hacim çok büyük olabilir)
obv_values = data['OBV'].values.reshape(-1, 1)
obv_scaler = MinMaxScaler(feature_range=(0, 1))
obv_normalized = obv_scaler.fit_transform(obv_values).flatten()

data_temp = data.drop('OBV', axis=1).values.copy()

# Diğer özellikleri ayrı normalize et
scalers = {}
data_normalized = np.zeros((len(data), len(features)-1), dtype=float)

for i, feature in enumerate([f for f in features if f != 'OBV']):
    scaler_temp = MinMaxScaler(feature_range=(0, 1))
    data_normalized[:, i] = scaler_temp.fit_transform(data_temp[:, i].reshape(-1, 1)).flatten()
    scalers[feature] = scaler_temp

# OBV'yi sonuna ekle
data_normalized = np.column_stack([data_normalized, obv_normalized])
scalers['OBV'] = obv_scaler

# Close price scaler'ını kaydet (inverse transform için)
close_scaler = scalers['Close']

# Eğitim seti: %80, Test seti: %20
train_size = int(len(data_normalized) * 0.8)
train_data = data_normalized[:train_size]
test_data = data_normalized[train_size:]

# Sekanslar oluştur (30 günlük geçmiş verisine bakarak sonraki günü tahmin)
def create_sequences(data, seq_length=30):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])  # Tüm özelikleri içerir
        y.append(data[i+seq_length][0])  # Kapanış fiyatı (0. özellik)
    return np.array(X), np.array(y)

seq_length = 30
X_train, y_train = create_sequences(train_data, seq_length)
X_test, y_test = create_sequences(test_data, seq_length)

print(f"\nEğitim seti şekli: {X_train.shape}")
print(f"Test seti şekli: {X_test.shape}")
print(f"Kullanılan özellikler: {features}")
print(f"Feature sayısı: {len(features)}")

# ============= LSTM MODELİ OLUŞTURMA (İYİLEŞTİRİLMİŞ) =============
print("\nLSTM modeli oluşturuluyor (Enhanced - Regularization ile)...")
num_features = len(features)

model = Sequential([
    LSTM(64, activation='relu', return_sequences=True, input_shape=(seq_length, num_features),
         kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.25),
    
    LSTM(48, activation='relu', return_sequences=True, kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.25),
    
    LSTM(32, activation='relu', return_sequences=False, kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.25),
    
    Dense(24, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.15),
    
    Dense(12, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.15),
    
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Callbacks
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=8,
    min_lr=1e-6
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

# Model eğitme
print("Model eğitiliyor...")
history = model.fit(
    X_train, y_train, 
    epochs=150, 
    batch_size=16, 
    validation_split=0.15, 
    verbose=1,
    callbacks=[reduce_lr, early_stop]
)

# ============= MODELİ DEĞERLENDİRME =============
print("\nModel değerlendiriliyor...")
y_pred_train = model.predict(X_train, verbose=0)
y_pred_test = model.predict(X_test, verbose=0)

# Normalizasyon tersine çevrildi (sadece Close fiyatı için)
# Tahmin edilen değerler sadece kapanış fiyatı olduğu için, scaler'ı uyarlıyoruz
y_train_real = close_scaler.inverse_transform(y_train.reshape(-1, 1))
y_pred_train_real = close_scaler.inverse_transform(y_pred_train)
y_test_real = close_scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_test_real = close_scaler.inverse_transform(y_pred_test)

# Hata metrikleri
train_rmse = np.sqrt(mean_squared_error(y_train_real, y_pred_train_real))
test_rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_test_real))
test_mae = mean_absolute_error(y_test_real, y_pred_test_real)

print(f"Eğitim RMSE: {train_rmse:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")
print(f"Test MAE: {test_mae:.2f}")
print(f"\nModel Başarısı: {((1 - (test_rmse / y_test_real.mean())) * 100):.2f}%")

# ============= GELECEK TAHMİNLERİ (GELİŞTİRİLMİŞ) =============
print("\nGelecek 30 işlem günü tahmin ediliyor (Enhanced Hibrid Model)...")

# İstatistiksel parametreler
last_30_prices = veri['Close'].iloc[-30:].values
last_100_prices = veri['Close'].iloc[-100:].values
last_250_prices = veri['Close'].iloc[-250:].values  # 1 yıl

daily_returns = np.diff(last_30_prices) / last_30_prices[:-1]
average_return = np.mean(daily_returns)
volatility = np.std(daily_returns)

# Orta vadeli trend (50 gün)
mid_term_prices = veri['Close'].iloc[-50:].values
mid_term_return = (mid_term_prices[-1] - mid_term_prices[0]) / mid_term_prices[0]
mid_term_trend = mid_term_return / 50  # Günlük trend

# Uzun vadeli ortalama (mean reversion için)
long_term_mean = np.mean(last_100_prices)
long_term_std = np.std(last_100_prices)
long_term_mean_250 = np.mean(last_250_prices)

# RSI ve Stochastic mevcut durumu
last_rsi = veri['RSI'].iloc[-1]
last_stoch_k = veri['Stochastic_K'].iloc[-1]
last_adx = veri['ADX'].iloc[-1]

print(f"Son 30 günün ortalama günlük değişimi: {average_return*100:.3f}%")
print(f"Volatilite: {volatility*100:.3f}%")
print(f"50 günlük trend: {mid_term_trend*100:.3f}%/gün")
print(f"Son RSI: {last_rsi:.2f}")
print(f"Son Stochastic K: {last_stoch_k:.2f}")
print(f"Son ADX: {last_adx:.2f}")

# Son 30 günü kullanarak başla
last_data = data_normalized[-seq_length:].copy()
future_predictions = []
future_dates = []
future_lower_bounds = []
future_upper_bounds = []

current_date = veri.index[-1]
current_close = veri['Close'].iloc[-1]

for i in range(30):
    # Sonraki işlem gününü bul (hafta sonlarını atla)
    current_date += timedelta(days=1)
    while current_date.dayofweek >= 5:  # Hafta sonunu atla
        current_date += timedelta(days=1)
    
    # LSTM tahmin
    input_seq = last_data.reshape(1, seq_length, num_features)
    lstm_pred_normalized = model.predict(input_seq, verbose=0)[0][0]
    lstm_pred_real = close_scaler.inverse_transform([[lstm_pred_normalized]])[0][0]
    
    # 1) LSTM tahmin (daha düşük ağırlık - overfitting'i azalt)
    lstm_weight = 0.35
    
    # 2) Trend tahmini - orta vadeli trend kullan
    trend_pred = current_close * (1 + mid_term_trend * 0.5)
    trend_weight = 0.25
    
    # 3) Mean Reversion (uzun vadeli ortalamaya çekilme)
    distance_from_mean = current_close - long_term_mean
    reversion_strength = 0.1  # Daha uygun reversion
    mean_reversion = current_close - (distance_from_mean * reversion_strength)
    mean_reversion_weight = 0.25
    
    # 4) Hacim trendi (OBV) - hacim artıyorsa yukarı bias
    obv_trend = 1.0
    if i < len(veri) - 10:
        obv_recent = veri['OBV'].iloc[-10:].values
        if obv_recent[-1] > np.mean(obv_recent):
            obv_trend = 1.01  # Hafif yukarı bias
        elif obv_recent[-1] < np.mean(obv_recent) * 0.9:
            obv_trend = 0.99  # Hafif aşağı bias
    obv_weight = 0.15
    obv_pred = current_close * obv_trend
    
    # Ensemble: Tüm tahminleri birleştir
    next_pred_real = (lstm_pred_real * lstm_weight + 
                     trend_pred * trend_weight + 
                     mean_reversion * mean_reversion_weight + 
                     obv_pred * obv_weight)
    
    # Bollinger Bands ile sınırlandır (2.5 standart sapma)
    bb_upper = long_term_mean + (long_term_std * 2.5)
    bb_lower = long_term_mean - (long_term_std * 2.5)
    
    # Günlük volatiliteye göre sınırlandır (%2.0 max - daha gerçekçi)
    max_daily_change = current_close * 0.020
    price_lower = current_close - max_daily_change
    price_upper = current_close + max_daily_change
    
    # ATR kullanan dinamik sınır
    last_atr = veri['ATR'].iloc[-1]
    atr_lower = current_close - last_atr
    atr_upper = current_close + last_atr
    
    # Tüm sınırları birleştir (en konservatif sınırları kullan)
    effective_lower = max(bb_lower, price_lower, atr_lower)
    effective_upper = min(bb_upper, price_upper, atr_upper)
    
    next_pred_real = np.clip(next_pred_real, effective_lower, effective_upper)
    next_pred_real = round_to_market_tick(next_pred_real)
    effective_lower = round_to_market_tick(effective_lower)
    effective_upper = round_to_market_tick(effective_upper)
    
    future_predictions.append(next_pred_real)
    future_lower_bounds.append(effective_lower)
    future_upper_bounds.append(effective_upper)
    future_dates.append(current_date)
    current_close = next_pred_real
    
    # Sekansı güncelle - tüm features'ı normalize et
    new_row = np.zeros((1, num_features))
    new_row[0, 0] = close_scaler.transform([[next_pred_real]])[0][0]  # Close
    new_row[0, 1] = scalers['EMA_50'].transform([[long_term_mean]])[0][0]  # EMA_50
    new_row[0, 2] = scalers['RSI'].transform([[50]])[0][0]  # RSI ~50 (neutral)
    new_row[0, 3] = scalers['MACD'].transform([[0]])[0][0]  # MACD ~0
    new_row[0, 4] = scalers['Stochastic_K'].transform([[50]])[0][0]  # Stoch ~50
    new_row[0, 5] = scalers['ATR'].transform([[last_atr]])[0][0]  # ATR
    new_row[0, 6] = scalers['ADX'].transform([[30]])[0][0]  # ADX ~30 (neutral)
    new_row[0, 7] = obv_normalized[-1]  # OBV (son değer)
    
    last_data = np.vstack([last_data[1:], new_row])

# ============= SONUÇLARİ GÖRSELLEŞTİRME =============
print("\nGörselleştirme yapılıyor...")

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# Grafik 1: Eğitim ve Test Verileri
train_idx = veri.index[seq_length:seq_length + len(y_pred_train_real)]
test_idx = veri.index[train_size + seq_length:train_size + seq_length + len(y_pred_test_real)]

ax1.plot(veri.index, veri['Close'].values, label='Gerçek Fiyat', color='blue', linewidth=2, alpha=0.7)
ax1.plot(train_idx, y_pred_train_real.flatten(), label='Eğitim Tahmini', color='green', alpha=0.7)
ax1.plot(test_idx, y_pred_test_real.flatten(), label='Test Tahmini', color='red', alpha=0.7)
ax1.set_title(f'{hisse_kodu} - Gerçek vs Tahmin Fiyatları', fontsize=14, fontweight='bold')
ax1.set_xlabel('Tarih')
ax1.set_ylabel('Fiyat (TRY)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Grafik 2: Gelecek Tahminleri (Güven Aralığı ile)
recent_dates = veri.index[-30:]
recent_prices = veri['Close'].values[-30:]

ax2.plot(recent_dates, recent_prices, label='Son 30 Gün', color='blue', marker='o', linewidth=2)
ax2.plot(future_dates, future_predictions, label='Tahminler', 
         color='red', marker='s', linewidth=2, linestyle='-')
# Güven aralığı (Bollinger Bands)
ax2.fill_between(future_dates, future_lower_bounds, future_upper_bounds, 
                 color='red', alpha=0.2, label='Güven Aralığı')
ax2.set_title(f'{hisse_kodu} - Gelecek 30 İşlem Günü Tahmini (Gerçekçi)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Tarih')
ax2.set_ylabel('Fiyat (TRY)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='x', rotation=45)

# Grafik 3: Teknik Göstergeler (EMA'lar)
recent_100 = veri.iloc[-100:]
ax3.plot(recent_100.index, recent_100['Close'], label='Close', color='black', linewidth=2)
ax3.plot(recent_100.index, recent_100['EMA_20'], label='EMA_20', color='blue', alpha=0.8, linewidth=1.5)
ax3.plot(recent_100.index, recent_100['EMA_50'], label='EMA_50', color='green', alpha=0.8, linewidth=1.5)
ax3.plot(recent_100.index, recent_100['EMA_100'], label='EMA_100', color='orange', alpha=0.8, linewidth=1.5)
ax3.plot(recent_100.index, recent_100['EMA_200'], label='EMA_200', color='red', alpha=0.8, linewidth=1.5)
ax3.set_title('EMA Göstergeleri (Son 100 Gün)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Tarih')
ax3.set_ylabel('Fiyat (TRY)')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.tick_params(axis='x', rotation=45)

# Grafik 4: SuperTrend
ax4.plot(recent_100.index, recent_100['Close'], label='Close', color='black', linewidth=2)
ax4.plot(recent_100.index, recent_100['SuperTrend'], label='SuperTrend', color='red', linewidth=2, alpha=0.7)
ax4.set_title('SuperTrend Göstergesi (Son 100 Gün)', fontsize=14, fontweight='bold')
ax4.set_xlabel('Tarih')
ax4.set_ylabel('Fiyat (TRY)')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.tick_params(axis='x', rotation=45)

plt.tight_layout()

if not getattr(args, 'no_show', False):
    plt.show()


# ============= DETAYLI TAHMINLER =============
print("\n" + "="*60)
print("GELECEK 30 İŞLEM GÜNÜ TAHMİNLERİ (Hafta Sonları Hariç)")
print("="*60)
for date, pred in zip(future_dates, future_predictions):
    day_name = date.strftime("%A")
    day_tr = {"Monday": "Pazartesi", "Tuesday": "Salı", "Wednesday": "Çarşamba", 
              "Thursday": "Perşembe", "Friday": "Cuma"}.get(day_name, day_name)
    print(f"{date.strftime('%Y-%m-%d')} ({day_tr}): {pred:.2f} TRY")
print("="*60)

# ============= ÖĞRENME EĞRİSİ =============
plt.figure(figsize=(12, 5))
plt.plot(history.history['loss'], label='Eğitim Kaybı (Train Loss)', linewidth=2)
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı (Validation Loss)', linewidth=2)
plt.title('Modelin Öğrenme Eğrisi', fontsize=14, fontweight='bold')
plt.xlabel('Epochs (Eğitim Turu)')
plt.ylabel('Hata (Loss)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()


# ============= İNDİKATÖR İSTATİSTİKLERİ =============
print("\n" + "="*60)
print("TEKNİK GOSTERGELERİN İSTATİSTİKLERİ (SON 100 GÜN)")
print("="*60)
recent_100 = veri.iloc[-100:]
print(f"Close: Min={recent_100['Close'].min():.2f}, Max={recent_100['Close'].max():.2f}, Mean={recent_100['Close'].mean():.2f}")
print(f"EMA_20: Min={recent_100['EMA_20'].min():.2f}, Max={recent_100['EMA_20'].max():.2f}, Mean={recent_100['EMA_20'].mean():.2f}")
print(f"EMA_50: Min={recent_100['EMA_50'].min():.2f}, Max={recent_100['EMA_50'].max():.2f}, Mean={recent_100['EMA_50'].mean():.2f}")
print(f"RSI: Min={recent_100['RSI'].min():.2f}, Max={recent_100['RSI'].max():.2f}, Mean={recent_100['RSI'].mean():.2f}")
print(f"Bollinger Bands: Upper={recent_100['BB_Upper'].iloc[-1]:.2f}, Lower={recent_100['BB_Lower'].iloc[-1]:.2f}")
print("="*60)

plt.show()