import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


VIDEO_PATH = Path("videos") / "factory.mp4"
OUTPUT_DIR = Path("outputs")
OUTPUT_VIDEO = OUTPUT_DIR / "people_count.mp4"
OUTPUT_CSV = OUTPUT_DIR / "people_count_log.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():
    print(f"HATA: Video açılamadı: {VIDEO_PATH}")
    raise SystemExit

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
# Yazı boyutlarını video çözünürlüğüne göre ayarla
text_scale = max(width / 960, 1.0)
text_thickness = max(int(2 * text_scale), 2)

video_writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

model = YOLO("yolo11n.pt")

# Açılacak video penceresini oluştur ve boyutunu ayarla
cv2.namedWindow("Insan Analizi", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Insan Analizi", 960, 540)
cv2.moveWindow("Insan Analizi", 100, 50)

frame_number = 0
previous_person_count = None

with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["saniye", "kare", "kisi_sayisi"])

    while True:
        success, frame = video.read()

        if not success:
            break

        frame_number += 1
        current_second = frame_number / fps

        results = model.predict(
            frame,
            classes=[0],
            conf=0.40,
            verbose=False,
        )

        result = results[0]
        person_count = len(result.boxes)

        # YOLO'nun tespit kutularını görüntüye çiz
        annotated_frame = result.plot()

        cv2.putText(
    annotated_frame,
    f"Kisi sayisi: {person_count}",
    (int(30 * text_scale), int(55 * text_scale)),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0 * text_scale,
    (0, 255, 255),
    text_thickness,
)

        cv2.putText(
    annotated_frame,
    f"Zaman: {current_second:.1f} sn",
    (int(30 * text_scale), int(105 * text_scale)),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0 * text_scale,
    (255, 255, 255),
    text_thickness,
)

        # Yalnızca kişi sayısı değiştiğinde kayıt oluştur
        if person_count != previous_person_count:
            writer.writerow([
                f"{current_second:.2f}",
                frame_number,
                person_count,
            ])

            print(
                f"{current_second:.2f}. saniye: "
                f"Kişi sayısı {person_count}"
            )

            previous_person_count = person_count

        video_writer.write(annotated_frame)

        cv2.imshow("Insan Analizi", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video.release()
video_writer.release()
cv2.destroyAllWindows()

print("Analiz tamamlandı.")
print(f"Video: {OUTPUT_VIDEO}")
print(f"Kayıtlar: {OUTPUT_CSV}")