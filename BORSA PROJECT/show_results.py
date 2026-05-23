#!/usr/bin/env python3
# -*- coding: utf-8 -*-

with open('output_v2.txt', 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()

print("\n" + "="*60)
print("MODEL PERFORMANSI")
print("="*60)

for line in lines:
    if 'RMSE' in line or 'MAE' in line or 'Başarısı' in line:
        if any(x in line for x in ['Eğitim', 'Test', 'Model']):
            print(line.strip())
    if 'ortalama günlük' in line or 'Volatilite' in line or 'ortalama fiyat' in line:
        print(line.strip())

print("\n" + "="*60)
print("GELECEĞİN 20 GÜN TAHMİNLERİ")
print("="*60)

for i, line in enumerate(lines):
    if '2026-05' in line or '2026-06' in line:
        if 'TRY' in line:
            print(line.strip())
