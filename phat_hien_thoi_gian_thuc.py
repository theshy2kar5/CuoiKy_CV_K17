import cv2
import numpy as np
import os
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO

# ── CẤU HÌNH ──────────────────────────────────────────────
DUONG_DAN_MO_HINH = "mo_hinh/phan_loai_khau_trang.h5"
THU_MUC_ANH_VI_PHAM = "ket_qua/anh_vi_pham"
FILE_NHAT_KY = "ket_qua/nhat_ky_vi_pham.txt"
KHOANG_CACH_TOI_THIEU = 150

# ── TẠO THƯ MỤC ───────────────────────────────────────────
os.makedirs(THU_MUC_ANH_VI_PHAM, exist_ok=True)

# ── LOAD MODEL ────────────────────────────────────────────
print("⏳ Đang tải mô hình...")
model_mask = load_model(DUONG_DAN_MO_HINH)
model_yolo = YOLO("yolov8n.pt")
print("✅ Tải xong!")

# ── HÀM PHÂN LOẠI KHẨU TRANG ─────────────────────────────
def detect_mask(face):
    try:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)

        mask, no_mask = model_mask.predict(face, verbose=0)[0]

        if mask > no_mask:
            return "Co khau trang", (0, 255, 0), False
        else:
            return "Khong deo khau trang!", (0, 0, 255), True
    except:
        return "Loi", (0, 255, 255), False

# ── TÍNH TÂM ─────────────────────────────────────────────
def get_centers(boxes):
    centers = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        centers.append((int((x1+x2)/2), int((y1+y2)/2)))
    return centers

# ── LƯU ẢNH ──────────────────────────────────────────────
def save_violation(frame, text):
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{time_str}.jpg"
    path = os.path.join(THU_MUC_ANH_VI_PHAM, filename)

    success = cv2.imwrite(path, frame)
    print("📸 Luu:", path, "| Thanh cong:", success)

    with open(FILE_NHAT_KY, "a", encoding="utf-8") as f:
        f.write(f"[{time_str}] {text} | {filename}\n")

# ── CAMERA ───────────────────────────────────────────────
cap = cv2.VideoCapture(0)
print("🎥 Camera dang chay...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Loi camera")
        break

    violation = False
    violation_ids = []

    # ── YOLO DETECT ─────────────────────────────────────
    results = model_yolo(frame, classes=[0], verbose=False)[0]

    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy()
    else:
        boxes = []

    centers = get_centers(boxes)

    print("👤 So nguoi:", len(boxes))

    # ── CHECK KHOANG CACH ───────────────────────────────
    for i in range(len(centers)):
        for j in range(i+1, len(centers)):
            dist = np.linalg.norm(np.array(centers[i]) - np.array(centers[j]))
            if dist < KHOANG_CACH_TOI_THIEU:
                violation = True
                violation_ids += [i, j]
                cv2.line(frame, centers[i], centers[j], (0, 0, 255), 2)

    # ── CHECK KHẨU TRANG ────────────────────────────────
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        label, color, mask_violation = detect_mask(face)

        if mask_violation:
            violation = True

        if idx in violation_ids:
            label += " | Qua gan!"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ── HIỂN THỊ ────────────────────────────────────────
    status = "CO VI PHAM!" if violation else "AN TOAN"
    color = (0, 0, 255) if violation else (0, 255, 0)

    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"So nguoi: {len(boxes)}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 🔥 LƯU NGAY KHI VI PHẠM
    if violation:
        save_violation(frame, "Khau trang / Khoang cach")

    cv2.imshow("AI Giam sat", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
