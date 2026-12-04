"""Trả về bounding boxes từ MediaPipe; nếu không khả dụng, dùng Haar Cascade."""
import cv2


class FaceDetector:
    def __init__(self, kind="mediapipe", min_confidence=0.6):
        self.kind = kind
        self.min_conf = min_confidence
        if kind == "mediapipe":
            try:
                import mediapipe as mp
                # model_selection=1: chọn biến thể MediaPipe dùng cho khung cảnh xa hơn.
                self.mp_det = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=min_confidence)
            except Exception as e:
                print(f"[detector] Không dùng được MediaPipe ({e}); chuyển sang Haar Cascade.")
                self.kind = "haar"
        if self.kind == "haar":
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(path)

    def detect(self, frame_bgr):
        """Trả về danh sách hộp mặt [(x, y, w, h), ...] theo pixel của frame."""
        h, w = frame_bgr.shape[:2]
        boxes = []
        if self.kind == "mediapipe":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe cần ảnh RGB
            result = self.mp_det.process(rgb)
            for det in result.detections or []:
                b = det.location_data.relative_bounding_box   # BBox theo tỷ lệ khung hình.
                boxes.append((int(b.xmin * w), int(b.ymin * h), int(b.width * w), int(b.height * h)))
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            found = self.haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(60, 60))
            boxes = [tuple(int(v) for v in b) for b in found]
        # cắt hộp cho nằm trong khung hình, bỏ hộp quá nhỏ
        clean = []
        for x, y, bw, bh in boxes:
            x, y = max(x, 0), max(y, 0)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if bw > 20 and bh > 20:
                clean.append((x, y, bw, bh))
        return clean
