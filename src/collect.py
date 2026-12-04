"""Capture labeled facial expression samples from a camera.

Usage:
  python src/collect.py --person subject_01 --source 0

Press 1–7 to save the current face crop with its expression label; press q to quit.
Samples are saved under data_collected/<subject>/<expression>/<timestamp>.png.
"""
import argparse
import time
from pathlib import Path

import cv2
import yaml

from detector import FaceDetector
from model import CLASSES
from predict import crop_face

ROOT = Path(__file__).resolve().parent.parent


def save_png(path, img):
    """Ghi ảnh bằng imencode để đường dẫn có chữ có dấu vẫn lưu được trên Windows."""
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def resize_max(frame, max_width):
    """Giới hạn chiều rộng camera theo config, như bước đọc ảnh của app."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))



def main():
    ap = argparse.ArgumentParser(description="Capture labeled facial expression samples from a camera")
    ap.add_argument("--person", required=True, help="subject label used for the output folder")
    ap.add_argument("--source", default=None, help="URL camera hoặc 0; bỏ trống = lấy trong config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    source = args.source or cfg["camera"]["source"]
    source = int(source) if str(source).isdigit() else source

    detector = FaceDetector(cfg["detector"]["kind"], cfg["detector"]["min_confidence"])
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Không mở được camera:", source)
        return

    counts = {c: 0 for c in CLASSES}
    help_text = "  ".join(f"{i + 1}:{c}" for i, c in enumerate(CLASSES))
    print("Bấm 1-7 để lưu ảnh, q để thoát.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Mất kết nối camera.")
            break
        frame = resize_max(frame, cfg["detector"]["max_width"])
        boxes = detector.detect(frame)
        # Chọn hộp mặt lớn nhất; phù hợp khi người thu dữ liệu đứng trước camera.
        box = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None

        view = frame.copy()                       # Khung và chữ chỉ xuất hiện khi xem, không ghi vào crop.
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(view, help_text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(view, "da luu: " + " ".join(f"{counts[c]}" for c in CLASSES), (5, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imshow("Collect", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord("7"):
            if box is None:
                print("Không thấy khuôn mặt, chưa lưu.")
                continue
            label = CLASSES[key - ord("1")]
            folder = ROOT / "data_collected" / args.person / label
            folder.mkdir(parents=True, exist_ok=True)
            save_png(folder / f"{int(time.time() * 1000)}.png", crop_face(frame, box))
            counts[label] += 1
            print(f"Đã lưu {label} (tổng {counts[label]})")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
