from pathlib import Path

from ultralytics import YOLO


VIDEO_PATH = Path("videos") / "factory.mp4"

if not VIDEO_PATH.exists():
    print(f"HATA: Video bulunamadı: {VIDEO_PATH}")
    raise SystemExit

print("YOLO modeli yükleniyor...")

# Küçük model: CPU'da daha hızlı çalışır.
# İlk çalıştırmada model dosyası otomatik indirilir.
model = YOLO("yolo11n.pt")

print("İnsan tespiti başlatıldı...")

model.predict(
    source=str(VIDEO_PATH),
    classes=[0],
    conf=0.40,
    show=True,               # İşlenirken videoyu ekranda göster
    save=True,
    project="outputs",
    name="person_detection",
    exist_ok=True,
)

print("İşlem tamamlandı.")
print("Sonuç: outputs/person_detection/factory.avi")
