"""Dự đoán cảm xúc cho khuôn mặt + làm mượt kết quả theo thời gian."""
from pathlib import Path

import cv2
import numpy as np
import torch

from model import CLASSES, IMG_SIZE, build_model

# Phần biên mở rộng quanh bbox, dùng nhất quán cho app và thu thập ảnh.
FACE_MARGIN = 0.1


def crop_face(frame_bgr, box, margin=FACE_MARGIN):
    """Cắt hình vuông quanh khuôn mặt (ảnh màu, giữ nguyên độ phân giải)."""
    H, W = frame_bgr.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    half = max(w, h) * (1 + margin) / 2          # cắt hình vuông quanh tâm khuôn mặt
    x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x2, y2 = int(min(cx + half, W)), int(min(cy + half, H))
    return frame_bgr[y1:y2, x1:x2]


def to_model_input(face_bgr):
    """Chuyển crop BGR thành ảnh xám uint8 kích thước IMG_SIZE×IMG_SIZE."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    # thu nhỏ thì dùng INTER_AREA, phóng to thì dùng INTER_CUBIC cho ảnh mượt
    interp = cv2.INTER_AREA if min(gray.shape) >= IMG_SIZE else cv2.INTER_CUBIC
    return cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=interp)


def preprocess_face(frame_bgr, box, margin=FACE_MARGIN):
    """Cắt bbox và chuyển thành ảnh xám để dùng cùng mô hình với notebook."""
    return to_model_input(crop_face(frame_bgr, box, margin))


class EmotionPredictor:
    def __init__(self, model_name, weights_path, device="cpu", tta=True):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Chưa có file trọng số: {weights_path}. "
                                    "Hãy chạy notebooks/train.ipynb để huấn luyện trước.")
        self.device, self.tta = device, tta
        self.model = build_model(model_name, pretrained=False).to(device)
        self.model.load_state_dict(torch.load(weights_path, map_location=device))
        self.model.eval()

    @torch.no_grad()
    def predict(self, faces):
        """faces: list ảnh xám (IMG_SIZE x IMG_SIZE, uint8) -> mảng xác suất (số mặt, 7)."""
        if len(faces) == 0:
            return np.zeros((0, len(CLASSES)), dtype=np.float32)
        x = torch.from_numpy(np.stack(faces)).unsqueeze(1).float().div(255).to(self.device)
        prob = torch.softmax(self.model(x), 1)
        if self.tta:  # TTA: trung bình hai phân phối xác suất (ảnh gốc và lật ngang).
            prob = (prob + torch.softmax(self.model(x.flip(3)), 1)) / 2
        return prob.cpu().numpy()

    def predict_one(self, face):
        """Dự đoán cho 1 ảnh khuôn mặt -> (tên cảm xúc, confidence, vector xác suất)."""
        p = self.predict([face])[0]
        return CLASSES[int(p.argmax())], float(p.max()), p


class FaceSmoother:
    """Làm mượt xác suất theo thời gian để nhãn không nhấp nháy giữa các khung hình.

    Mỗi khuôn mặt là một 'track'; khung hình mới ghép với track gần nhất, rồi
    xác suất = alpha * (cũ) + (1 - alpha) * (mới)  (trung bình trượt mũ).
    """

    def __init__(self, alpha=0.6, max_missing=5):
        self.alpha, self.max_missing = alpha, max_missing
        self.tracks = []

    def update(self, boxes, probs):
        for t in self.tracks:
            t["matched"] = False
        out = []
        for (x, y, w, h), p in zip(boxes, probs):
            c = np.array([x + w / 2, y + h / 2])
            best, best_d = None, w * 0.75        # chỉ ghép nếu tâm không dịch quá 0.75 chiều rộng mặt
            for t in self.tracks:
                d = np.linalg.norm(t["c"] - c)
                if not t["matched"] and d < best_d:
                    best, best_d = t, d
            if best is None:
                best = {"c": c, "p": p, "missing": 0}
                self.tracks.append(best)
            else:
                best["p"] = self.alpha * best["p"] + (1 - self.alpha) * p
                best["c"] = c
            best["matched"], best["missing"] = True, 0
            out.append(best["p"])
        for t in self.tracks:
            if not t["matched"]:
                t["missing"] += 1
        self.tracks = [t for t in self.tracks if t["missing"] <= self.max_missing]
        return out
