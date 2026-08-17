# AI Workplace Safety

Video görüntülerinden yapay zekâ destekli iş güvenliği ihlali tespit sistemi.

## Mevcut özellikler

- Video dosyalarını OpenCV ile okuma
- YOLO11 ile insan tespiti
- Görüntüdeki insanları sayma
- Fareyle yasak bölge seçme
- Yasak bölgeye giren kişileri tespit etme
- İhlal anını fotoğraf olarak kaydetme
- İhlalleri CSV dosyasına kaydetme
- İşlenmiş sonuç videosu oluşturma

## Kullanılan teknolojiler

- Python 3.12
- OpenCV
- Ultralytics YOLO11
- NumPy

## Kurulum

```bash
python -m venv .venv
pip install -r requirements.txt