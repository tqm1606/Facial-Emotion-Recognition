"""Ứng dụng nhận diện cảm xúc khuôn mặt thời gian thực.

Ví dụ:
  python src/app.py --source http://<ip>:8080/video --model cnn
  python src/app.py --source test.jpg --model transfer
  python src/app.py --source video.mp4 --model cnn
  python src/app.py --model cnn            (lấy camera trong config.yaml)

Phím: 1 = CNN, 2 = MobileNetV2, q = thoát, s = chụp ảnh demo vào outputs/.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from detector import FaceDetector
from model import CLASSES
from predict import EmotionPredictor, FaceSmoother, preprocess_face

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
# Màu khung theo cảm xúc (BGR)
COLORS = {"Angry": (0, 0, 255), "Disgust": (0, 128, 0), "Fear": (180, 0, 180), "Happy": (0, 200, 0),
          "Sad": (255, 100, 0), "Surprise": (0, 200, 255), "Neutral": (200, 200, 200)}


class ModelSwitcher:
    """Nạp model theo yêu cầu và giữ cache để đổi qua lại bằng phím 1/2."""

    def __init__(self, cfg, device, initial):
        self.cfg, self.device, self.active = cfg, device, initial
        self.predictors = {}
        self._get(initial)

    def _get(self, name):
        if name not in self.predictors:
            path = ROOT / self.cfg["models"][name]
            self.predictors[name] = EmotionPredictor(
                name, path, self.device, tta=self.cfg["predict"]["tta"])
        return self.predictors[name]

    @property
    def predictor(self):
        return self._get(self.active)

    @property
    def label(self):
        title = "CNN" if self.active == "cnn" else "MobileNetV2"
        return f"{title} ({Path(self.cfg['models'][self.active]).name})"

    def switch(self, key):
        name = {ord("1"): "cnn", ord("2"): "transfer"}.get(key)
        if name is None or name == self.active:
            return False
        try:
            self._get(name)
        except FileNotFoundError as e:
            print(e)
            return False
        self.active = name
        print("Đã chuyển sang model:", self.label)
        return True


# ------------------------------------------------------------------ đọc camera bằng thread riêng
class CameraStream:
    """Luồng lấy khung hình mới nhất, độc lập với luồng suy luận.

    Khi nguồn RTSP/HTTP mất kết nối, vòng lặp tự thử kết nối lại.
    """

    def __init__(self, source):
        self.source = source
        self.frame, self.frame_id = None, 0
        self.connected = False
        self.running = True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        cap = None
        while self.running:
            if cap is None:
                print("[camera] Đang kết nối tới", self.source, "...")
                cap = cv2.VideoCapture(self.source)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    print("[camera] Không kết nối được, thử lại sau 2 giây. "
                          "Kiểm tra: cùng Wi-Fi, đã bấm Start server, địa chỉ đúng.")
                    cap.release()
                    cap, self.connected = None, False
                    time.sleep(2)
                    continue
                print("[camera] Đã kết nối.")
            ok, frame = cap.read()
            if not ok:
                print("[camera] Mất kết nối camera, đang thử lại...")
                cap.release()
                cap, self.connected = None, False
                time.sleep(1)
                continue
            self.connected = True
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1
        if cap is not None:
            cap.release()

    def read(self):
        with self.lock:
            return (None if self.frame is None else self.frame.copy()), self.frame_id

    def stop(self):
        self.running = False


# ------------------------------------------------------------------ xử lý + vẽ
def resize_max(frame, max_width):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)))


def analyze(frame, detector, predictor, smoother):
    """Phát hiện mặt -> tiền xử lý -> dự đoán -> làm mượt. Trả về list (box, xác suất)."""
    boxes = detector.detect(frame)
    faces = [preprocess_face(frame, b) for b in boxes]
    probs = predictor.predict(faces)
    if smoother is not None:
        probs = smoother.update(boxes, probs)
    return list(zip(boxes, probs))


def draw(frame, results, fps, conf_threshold, model_label):
    for (x, y, w, h), p in results:
        label, conf = CLASSES[int(np.argmax(p))], float(np.max(p))
        color = COLORS[label]
        text = f"{label}{'?' if conf < conf_threshold else ''} {conf:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, max(y - th - 10, 0)), (x + tw + 6, max(y, th + 10)), color, -1)
        cv2.putText(frame, text, (x + 3, max(y - 5, th + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if fps > 0:  # chế độ ảnh tĩnh không có FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Model: {model_label}  [1/2]", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return frame


def show_or_quit(window, frame, show):
    """Hiện khung hình, trả về phím bấm (q = thoát, s = chụp ảnh)."""
    if not show:
        return None
    cv2.imshow(window, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        out = ROOT / "outputs" / f"screenshot_{int(time.time())}.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), frame)
        print("Đã lưu", out)
    return key


# ------------------------------------------------------------------ 3 nguồn đầu vào: ảnh, video, camera
def run_image(args, cfg, detector, models):
    data = np.fromfile(args.source, np.uint8)          # đọc bằng numpy để đường dẫn có dấu vẫn chạy
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        print(f"Không đọc được ảnh: {args.source}")
        return
    frame = resize_max(frame, cfg["detector"]["max_width"] * 2)
    while True:
        results = analyze(frame, detector, models.predictor, smoother=None)
        for box, p in results:
            print(f"[{models.label}] Khuôn mặt {box}: {CLASSES[int(np.argmax(p))]} ({np.max(p):.1%})")
        if not results:
            print("Không phát hiện khuôn mặt nào.")
        out = draw(frame.copy(), results, 0, cfg["predict"]["conf_threshold"], models.label)
        if args.save:
            cv2.imwrite(args.save, out)
            print("Đã lưu kết quả:", args.save)
        if args.no_show:
            break
        cv2.imshow("Emotion", out)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("1"), ord("2")):
            models.switch(key)
        else:
            break


def run_video_file(args, cfg, detector, models):
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Không mở được video: {args.source}")
        return
    smoother = FaceSmoother(cfg["predict"]["smooth_alpha"])
    fps, last = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Hết video.")
            break
        frame = resize_max(frame, cfg["detector"]["max_width"])
        results = analyze(frame, detector, models.predictor, smoother)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
        last = now
        key = show_or_quit("Emotion", draw(frame, results, fps, cfg["predict"]["conf_threshold"], models.label),
                           not args.no_show)
        if key == ord("q"):
            break
        if models.switch(key):
            smoother = FaceSmoother(cfg["predict"]["smooth_alpha"])
    cap.release()


def run_camera(args, cfg, detector, models):
    source = int(args.source) if args.source.isdigit() else args.source  # "0" = webcam laptop
    cam = CameraStream(source)
    smoother = FaceSmoother(cfg["predict"]["smooth_alpha"])
    fps, last, last_id, shown = 0.0, time.time(), -1, None
    print("Đang chạy. Nhấn 1 = CNN, 2 = MobileNetV2, q = thoát, s = chụp ảnh.")
    try:
        while True:
            frame, fid = cam.read()
            if frame is None:  # chưa có khung hình nào
                blank = np.zeros((360, 640, 3), np.uint8)
                cv2.putText(blank, "Waiting for camera...", (150, 190), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (255, 255, 255), 2)
                shown = draw(blank, [], 0, cfg["predict"]["conf_threshold"], models.label)
            elif fid != last_id:  # có khung hình mới -> xử lý
                last_id = fid
                frame = resize_max(frame, cfg["detector"]["max_width"])
                results = analyze(frame, detector, models.predictor, smoother)
                now = time.time()
                inst = 1 / max(now - last, 1e-6)
                fps, last = (0.9 * fps + 0.1 * inst if fps else inst), now
                shown = draw(frame, results, fps, cfg["predict"]["conf_threshold"], models.label)
                if not cam.connected:
                    cv2.putText(shown, "CAMERA DISCONNECTED - reconnecting...", (10, 85),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif not cam.connected and shown is not None:
                shown = shown.copy()
                cv2.putText(shown, "CAMERA DISCONNECTED - reconnecting...", (10, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                time.sleep(0.003)  # chưa có khung mới, nghỉ chút để không chạy rỗng
            key = show_or_quit("Emotion", shown, not args.no_show)
            if key == ord("q"):
                break
            if models.switch(key):
                smoother = FaceSmoother(cfg["predict"]["smooth_alpha"])
                last_id = -1  # xử lý lại khung hiện tại với model vừa chọn
    finally:
        cam.stop()


# ------------------------------------------------------------------ main
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # tránh lỗi Unicode ở terminal Windows không dùng UTF-8
    ap = argparse.ArgumentParser(description="Nhận diện cảm xúc khuôn mặt realtime")
    ap.add_argument("--source", default=None, help="URL camera / ảnh / video / '0' (webcam). Mặc định lấy trong config.yaml")
    ap.add_argument("--model", choices=["cnn", "transfer"], default="cnn", help="cnn = M1, transfer = M2")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--detector", choices=["mediapipe", "haar"], default=None)
    ap.add_argument("--device", default="cpu", help="cpu (mặc định) hoặc cuda nếu máy hỗ trợ")
    ap.add_argument("--save", default=None, help="(chế độ ảnh) lưu ảnh kết quả")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    args.source = args.source or cfg["camera"]["source"]
    kind = args.detector or cfg["detector"]["kind"]

    try:
        models = ModelSwitcher(cfg, args.device, args.model)
    except FileNotFoundError as e:
        print(e)
        return
    detector = FaceDetector(kind, cfg["detector"]["min_confidence"])

    ext = Path(args.source).suffix.lower()
    if ext in IMAGE_EXT and not args.source.startswith(("http", "rtsp")):
        run_image(args, cfg, detector, models)
    elif ext in VIDEO_EXT and not args.source.startswith(("http", "rtsp")):
        run_video_file(args, cfg, detector, models)
    else:
        run_camera(args, cfg, detector, models)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
