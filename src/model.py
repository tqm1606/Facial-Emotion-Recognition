"""Kiến trúc đúng với checkpoint hiện có: M1 CNN và M2 MobileNetV2.

Quy ước chung cho cả 2 mô hình:
  - Đầu vào: ảnh xám IMG_SIZE x IMG_SIZE, giá trị trong [0, 1], shape (batch, 1, IMG_SIZE, IMG_SIZE).
  - Việc chuẩn hoá (normalize) nằm BÊN TRONG mô hình, nên lúc huấn luyện và lúc
    chạy realtime chỉ cần đưa ảnh /255 vào là giống hệt nhau.
  - Đầu ra: 7 logit tương ứng CLASSES.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# Nhãn dùng chung cho dữ liệu, checkpoint và giao diện; không đổi thứ tự tùy ý.
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Cả hai mô hình nhận ảnh xám 48×48. Thay IMG_SIZE đòi hỏi kiểm tra
# pipeline dữ liệu và huấn luyện/lưu checkpoint mới. M1 có 4 lần MaxPool2d(2).
IMG_SIZE = 48
assert IMG_SIZE % 16 == 0, "IMG_SIZE phải chia hết cho 16"


# ---------------------------------------------------------------- M1: CNN tự thiết kế
def conv_block(c_in, c_out):
    """Một khối: (Conv - BatchNorm - ReLU) x2 -> MaxPool -> Dropout."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),      # giảm một nửa kích thước ảnh
        nn.Dropout(0.2),      # chống overfit
    )


class EmotionCNN(nn.Module):
    """M1: 4 conv_block (48→24→12→6→3), sau đó Linear(2304,256,7)."""

    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        final_size = IMG_SIZE // 16          # sau 4 lần MaxPool: 48 -> 3, 96 -> 6
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * final_size * final_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = (x - 0.5) / 0.5  # đưa về [-1, 1]
        return self.classifier(self.features(x))


# ---------------------------------------------------------------- M2: Transfer learning
class TransferMobileNet(nn.Module):
    """MobileNetV2 đã học sẵn trên ImageNet, thay lớp phân loại cuối bằng 7 lớp cảm xúc.

    MobileNetV2 cần ảnh 3 kênh màu và chuẩn hoá kiểu ImageNet, nên forward() làm:
      ảnh xám 1 kênh -> lặp thành 3 kênh -> phóng to 112x112 -> chuẩn hoá ImageNet.
    """

    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.mobilenet_v2(weights=weights)
        self.net.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.net.last_channel, num_classes),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=112, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.net(x)


def build_model(name, pretrained=True):
    """Dùng cùng tên khóa với config.yaml: cnn=M1, transfer=M2."""
    if name == "cnn":
        return EmotionCNN(len(CLASSES))
    if name == "transfer":
        return TransferMobileNet(len(CLASSES), pretrained=pretrained)
    raise ValueError(f"Mô hình không hợp lệ: {name} (chọn 'cnn' hoặc 'transfer')")
