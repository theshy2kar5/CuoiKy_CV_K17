import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
import numpy as np, os, cv2

# ── Tham số cấu hình ──────────────────────────────────────
KICH_THUOC_ANH = 224
SO_LUONG_BATCH = 32
SO_EPOCH       = 20
TOC_DO_HOC     = 1e-4
DANH_MUC       = ["co_khau_trang", "khong_khau_trang"]

# ── Đường dẫn ─────────────────────────────────────────────
DUONG_DAN_DU_LIEU = "du_lieu"
DUONG_DAN_MO_HINH = "mo_hinh/phan_loai_khau_trang.h5"

# ── Đọc dữ liệu ảnh ───────────────────────────────────────
du_lieu, nhan = [], []
so_loi = 0

for danh_muc in DANH_MUC:
    thu_muc = os.path.join(DUONG_DAN_DU_LIEU, danh_muc)
    danh_sach_anh = os.listdir(thu_muc)

    for ten_anh in danh_sach_anh:
        duong_dan_day_du = os.path.join(thu_muc, ten_anh)

        try:
            with open(duong_dan_day_du, "rb") as f:
                du_lieu_file = np.frombuffer(f.read(), dtype=np.uint8)
            anh = cv2.imdecode(du_lieu_file, cv2.IMREAD_COLOR)

            if anh is None:
                so_loi += 1
                continue

            anh = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
            anh = cv2.resize(anh, (KICH_THUOC_ANH, KICH_THUOC_ANH))
            du_lieu.append(anh)
            nhan.append(danh_muc)

        except Exception:
            so_loi += 1
            continue

    print(f"✅ Đã đọc xong: {danh_muc}")

print(f"📦 Tổng ảnh hợp lệ : {len(du_lieu)}")
print(f"⚠️  Ảnh bị bỏ qua   : {so_loi}")

# ── Chuyển list sang numpy array ──────────────────────────
du_lieu = np.stack(du_lieu, axis=0).astype("float32") / 255.0

# ── Mã hóa nhãn ───────────────────────────────────────────
nhan      = np.array(nhan)
bo_ma_hoa = LabelBinarizer()
nhan      = bo_ma_hoa.fit_transform(nhan)
nhan      = tf.keras.utils.to_categorical(nhan, 2)

# ── Chia tập huấn luyện / kiểm tra ───────────────────────
X_huan_luyen, X_kiem_tra, y_huan_luyen, y_kiem_tra = train_test_split(
    du_lieu, nhan,
    test_size=0.2,
    random_state=42,
    stratify=nhan
)

print(f"🔵 Tập huấn luyện : {len(X_huan_luyen)} ảnh")
print(f"🟢 Tập kiểm tra   : {len(X_kiem_tra)} ảnh")

# ── Xây dựng mô hình Transfer Learning ───────────────────
print("\n⏳ Đang tải MobileNetV2...")
nen_tang = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(KICH_THUOC_ANH, KICH_THUOC_ANH, 3)
)
nen_tang.trainable = False

dau_ra = nen_tang.output
dau_ra = AveragePooling2D(pool_size=(7, 7))(dau_ra)
dau_ra = Flatten()(dau_ra)
dau_ra = Dense(128, activation="relu")(dau_ra)
dau_ra = Dropout(0.5)(dau_ra)
dau_ra = Dense(2, activation="softmax")(dau_ra)

mo_hinh = Model(inputs=nen_tang.input, outputs=dau_ra)

# ── Tăng cường dữ liệu ────────────────────────────────────
tang_cuong = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

# ── Biên dịch và huấn luyện ───────────────────────────────
mo_hinh.compile(
    optimizer=Adam(learning_rate=TOC_DO_HOC),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n🚀 Bắt đầu huấn luyện...\n")
lich_su = mo_hinh.fit(
    tang_cuong.flow(X_huan_luyen, y_huan_luyen, batch_size=SO_LUONG_BATCH),
    validation_data=(X_kiem_tra, y_kiem_tra),
    epochs=SO_EPOCH
)

# ── Lưu mô hình ───────────────────────────────────────────
os.makedirs("mo_hinh", exist_ok=True)
mo_hinh.save(DUONG_DAN_MO_HINH)
print(f"\n✅ Mô hình đã lưu tại: {DUONG_DAN_MO_HINH}")

# ── Vẽ biểu đồ kết quả ───────────────────────────────────
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(lich_su.history["accuracy"],     label="Tap huan luyen")
ax1.plot(lich_su.history["val_accuracy"], label="Tap kiem tra")
ax1.set_title("Do chinh xac theo epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True)

ax2.plot(lich_su.history["loss"],     label="Tap huan luyen")
ax2.plot(lich_su.history["val_loss"], label="Tap kiem tra")
ax2.set_title("Ham mat mat theo epoch")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True)

os.makedirs("ket_qua", exist_ok=True)
plt.tight_layout()
plt.savefig("ket_qua/bieu_do_huan_luyen.png", dpi=150)
plt.show()
print("✅ Đã lưu biểu đồ tại: ket_qua/bieu_do_huan_luyen.png")