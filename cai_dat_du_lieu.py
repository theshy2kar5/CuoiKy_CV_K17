# cai_dat_du_lieu.py
import os, shutil, random

# ── Đổi đường dẫn này cho đúng với máy bạn ───────────────
DUONG_DAN_GIAI_NEN = "dataset"

NGUON_CO     = os.path.join(DUONG_DAN_GIAI_NEN, "with_mask")
NGUON_KHONG  = os.path.join(DUONG_DAN_GIAI_NEN, "without_mask")

DICH_CO      = "du_lieu/co_khau_trang"
DICH_KHONG   = "du_lieu/khong_khau_trang"

SO_ANH_MOI_LOAI = 3000   # lấy 3000 ảnh mỗi lớp

# ── Tạo thư mục đích ──────────────────────────────────────
os.makedirs(DICH_CO,    exist_ok=True)
os.makedirs(DICH_KHONG, exist_ok=True)

def copy_anh(nguon, dich, so_luong):
    """Copy ngẫu nhiên số lượng ảnh từ nguồn sang đích."""
    danh_sach_anh = [
        f for f in os.listdir(nguon)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    so_luong_thuc = min(so_luong, len(danh_sach_anh))
    chon           = random.sample(danh_sach_anh, so_luong_thuc)

    for ten_anh in chon:
        shutil.copy(
            os.path.join(nguon, ten_anh),
            os.path.join(dich,  ten_anh)
        )

    print(f"✅ Đã copy {so_luong_thuc} ảnh  →  {dich}")
    return so_luong_thuc

# ── Thực hiện copy ────────────────────────────────────────
print("\n⏳ Đang sắp xếp dữ liệu...\n")

dem_co    = copy_anh(NGUON_CO,    DICH_CO,    SO_ANH_MOI_LOAI)
dem_khong = copy_anh(NGUON_KHONG, DICH_KHONG, SO_ANH_MOI_LOAI)

# ── Kiểm tra kết quả ──────────────────────────────────────
print(f"""
╔══════════════════════════════════════════╗
║         DỮ LIỆU ĐÃ SẴN SÀNG!           ║
╠══════════════════════════════════════════╣
║  ✅ Co khau trang   : {dem_co:>5} anh      ║
║  ✅ Khong khau trang: {dem_khong:>5} anh      ║
║  📦 Tong cong       : {dem_co+dem_khong:>5} anh      ║
╚══════════════════════════════════════════╝

📂 Cau truc thu muc hien tai:
   phat_hien_khau_trang/
   └── du_lieu/
       ├── co_khau_trang/     ({dem_co} anh)
       └── khong_khau_trang/  ({dem_khong} anh)

▶  Buoc tiep theo:
   python huan_luyen_mo_hinh.py
""")