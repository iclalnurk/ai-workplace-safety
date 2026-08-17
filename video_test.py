from pathlib import Path

import cv2


VIDEO_PATH = Path("videos") / "factory.mp4"

video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():
    print(f"HATA: Video açılamadı: {VIDEO_PATH}")
    raise SystemExit

fps = video.get(cv2.CAP_PROP_FPS)
frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
duration = frame_count / fps if fps > 0 else 0

print(f"FPS: {fps:.2f}")
print(f"Kare sayısı: {frame_count}")
print(f"Video süresi: {duration:.2f} saniye")
print("Videoyu kapatmak için Q tuşuna bas.")

while True:
    success, frame = video.read()

    if not success:
        print("Video tamamlandı.")
        break

    # Çok büyük videoların ekrana sığması için küçült
    frame = cv2.resize(frame, (960, 540))

    cv2.imshow("Fabrika Videosu", frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()