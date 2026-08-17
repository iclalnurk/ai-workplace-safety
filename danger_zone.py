import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


VIDEO_PATH = Path("videos") / "factory.mp4"
OUTPUT_DIR = Path("outputs")
EVENT_DIR = OUTPUT_DIR / "events"
OUTPUT_VIDEO = OUTPUT_DIR / "danger_zone_result.mp4"
OUTPUT_CSV = OUTPUT_DIR / "danger_zone_log.csv"

OUTPUT_DIR.mkdir(exist_ok=True)
EVENT_DIR.mkdir(exist_ok=True)

video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():
    print(f"HATA: Video açılamadı: {VIDEO_PATH}")
    raise SystemExit

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

text_scale = max(width / 960, 1.0)
text_thickness = max(int(2 * text_scale), 2)

video_writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

model = YOLO("yolo11n.pt")

# Yasak bölge: Görüntünün sağ tarafındaki dikdörtgen alan
danger_zone = np.array(
    [
        [int(width * 0.55), int(height * 0.30)],
        [int(width * 0.95), int(height * 0.30)],
        [int(width * 0.95), int(height * 0.95)],
        [int(width * 0.55), int(height * 0.95)],
    ],
    dtype=np.int32,
)

cv2.namedWindow("Tehlikeli Bolge Analizi", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Tehlikeli Bolge Analizi", 960, 540)
cv2.moveWindow("Tehlikeli Bolge Analizi", 100, 50)

frame_number = 0
violation_active = False
event_number = 0

with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["olay_no", "saniye", "kare", "ihlal_sayisi", "gorsel"])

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

        boxes = results[0].boxes
        violation_count = 0

        # Yasak bölgeyi yarı saydam kırmızı göster
        overlay = frame.copy()
        cv2.fillPoly(overlay, [danger_zone], (0, 0, 255))
        frame = cv2.addWeighted(overlay, 0.20, frame, 0.80, 0)

        cv2.polylines(
            frame,
            [danger_zone],
            isClosed=True,
            color=(0, 0, 255),
            thickness=max(int(4 * text_scale), 3),
        )

        cv2.putText(
            frame,
            "YASAK BOLGE",
            (
                int(width * 0.57),
                int(height * 0.36),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0 * text_scale,
            (0, 0, 255),
            text_thickness,
        )

        for box in boxes:
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().tolist(),
            )

            confidence = float(box.conf[0])

            # Kişinin ayak hizasını temsil eden alt orta nokta
            foot_x = int((x1 + x2) / 2)
            foot_y = y2

            is_inside = (
                cv2.pointPolygonTest(
                    danger_zone,
                    (foot_x, foot_y),
                    False,
                )
                >= 0
            )

            if is_inside:
                color = (0, 0, 255)
                label = f"IHLAL %{confidence * 100:.0f}"
                violation_count += 1
            else:
                color = (0, 255, 0)
                label = f"Guvenli %{confidence * 100:.0f}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                max(int(3 * text_scale), 2),
            )

            cv2.circle(
                frame,
                (foot_x, foot_y),
                max(int(6 * text_scale), 4),
                color,
                -1,
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - int(10 * text_scale), 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * text_scale,
                color,
                text_thickness,
            )

        has_violation = violation_count > 0

        # İhlalin başladığı anı bir kez kaydet
        if has_violation and not violation_active:
            event_number += 1

            image_name = (
                f"event_{event_number:03d}_"
                f"{current_second:.2f}s.jpg"
            )
            image_path = EVENT_DIR / image_name

            cv2.imwrite(str(image_path), frame)

            writer.writerow(
                [
                    event_number,
                    f"{current_second:.2f}",
                    frame_number,
                    violation_count,
                    str(image_path),
                ]
            )
            csv_file.flush()

            print(
                f"İHLAL {event_number}: "
                f"{current_second:.2f}. saniye"
            )

        violation_active = has_violation

        status_text = (
            f"IHLAL: {violation_count}"
            if has_violation
            else "DURUM: GUVENLI"
        )

        status_color = (
            (0, 0, 255)
            if has_violation
            else (0, 255, 0)
        )

        cv2.putText(
            frame,
            status_text,
            (int(30 * text_scale), int(60 * text_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1 * text_scale,
            status_color,
            text_thickness,
        )

        video_writer.write(frame)
        cv2.imshow("Tehlikeli Bolge Analizi", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video.release()
video_writer.release()
cv2.destroyAllWindows()

print("Analiz tamamlandı.")
print(f"Video: {OUTPUT_VIDEO}")
print(f"İhlal kayıtları: {OUTPUT_CSV}")
print(f"Olay görüntüleri: {EVENT_DIR}")