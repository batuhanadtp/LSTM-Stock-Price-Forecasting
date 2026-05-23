import os
os.chdir(r'c:\Users\batuh\Desktop\BORSA PROJECT')

try:
    with open('output_v2.txt', 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    print("\n" + "="*70)
    print("GERÇEKÇI TAHMİN MODELİ - SONUÇLAR")
    print("="*70 + "\n")
    
    print("MODEL PERFORMANSI:")
    print("-" * 70)
    for line in lines:
        if any(x in line for x in ['Eğitim RMSE', 'Test RMSE', 'Test MAE', 'Model Başarısı']):
            print(line.strip())
    
    print("\nTREND ANALİZİ:")
    print("-" * 70)
    for line in lines:
        if any(x in line for x in ['günlük değişim', 'Volatilite:', 'ortalama fiyat:', 'standart sapma']):
            print(line.strip())
    
    print("\nGELECEĞİN 20 GÜN TAHMİNLERİ (BOLLINGER BANDS İLE):")
    print("-" * 70)
    in_predictions = False
    count = 0
    for line in lines:
        if 'TAHM' in line.upper():
            in_predictions = True
            continue
        if in_predictions:
            if 'TRY' in line and '2026' in line:
                print(line.strip())
                count += 1
            if '=' * 10 in line:
                break
    
    if count == 0:
        print("Tahminler bulunamadı. Dosya manuel olarak kontrol et.")
except Exception as e:
    print(f"Hata: {e}")
