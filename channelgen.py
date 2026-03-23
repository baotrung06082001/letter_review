import numpy as np


# --- HÀM HỖ TRỢ ---
def dB2li(dBvalue):
    """Chuyển đổi từ dB sang thang tuyến tính"""
    return 10 ** (dBvalue / 10)


def generate_steering_vector(N, angle):
    """
    Sinh vector điều hướng (Steering Vector) chuẩn ULA
    Giả định khoảng cách anten d = lambda/2
    """
    if N == 1:
        return np.array([[1.0]])  # Trả về vô hướng cho thiết bị 1 anten
    n = np.arange(N)
    # Trả về column vector kích thước (N, 1)
    return np.exp(1j * np.pi * n * np.sin(angle)).reshape(N, 1)


def generate_channel(pos_tx, pos_rx, Nt, Nr, alpha, Ricianft_dB, C0_dB=-30):
    """
    Hàm sinh kênh truyền tổng quát tựa tĩnh (Quasi-static block-fading)
    """
    # 1. Tính khoảng cách và góc hình học
    d = np.linalg.norm(pos_rx - pos_tx)
    # Góc tương đối giữa điểm thu và phát (tính bằng radian)
    theta = np.arctan2(pos_rx[1] - pos_tx[1], pos_rx[0] - pos_tx[0])

    # 2. Suy hao đường truyền (Pathloss)
    C0 = dB2li(C0_dB)
    pathloss = C0 * (d ** (-alpha))

    # 3. Steering vectors
    at = generate_steering_vector(Nt, theta)
    ar = generate_steering_vector(Nr, theta)

    # 4. Thành phần truyền thẳng (LoS) và tán xạ (NLoS)
    H_los = ar @ at.conj().T  # Tích ngoài tạo ma trận (Nr, Nt)
    H_nlos = (np.random.randn(Nr, Nt) + 1j * np.random.randn(Nr, Nt)) / np.sqrt(2)

    # 5. Kênh Rician
    K = dB2li(Ricianft_dB)
    H = np.sqrt(pathloss) * (np.sqrt(K / (K + 1)) * H_los + np.sqrt(1 / (K + 1)) * H_nlos)

    # Kỹ thuật ép kiểu kích thước:
    # Bài báo định nghĩa h_k, g_k là các column vectors C^{M x 1} và C^{N x 1}.
    # Nếu bộ thu có 1 anten (Nr=1), kết quả mặc định là (1, Nt). Ta cần chuyển vị (transpose) thành (Nt, 1).
    if Nr == 1:
        return H.T
    return H


# =====================================================================
# THIẾT LẬP THÔNG SỐ THEO TABLE I (IEEE Letters)
# =====================================================================

# 1. Cấu hình hệ thống
M = 4  # Số anten tại BS
N = 12  # Số phần tử tại RIS
K_users = 3  # Số lượng Users

# 2. Tọa độ các nút (đơn vị: mét)
pos_BS = np.array([-3, 0])
pos_RIS = np.array([0, 3])
pos_Eve = np.array([35, -2])

# Vị trí K users: Phân bố đều trên vòng tròn bán kính 3m quanh tọa độ (50, 0)
center_users = np.array([50, 0])
radius_users = 3
angles = np.linspace(0, 2 * np.pi, K_users, endpoint=False)
pos_Users = [center_users + np.array([radius_users * np.cos(a), radius_users * np.sin(a)]) for a in angles]

# 3. Thông số suy hao (Pathloss Exponents)
alpha_BR = 2.2
alpha_Ru = 2.6
alpha_Re = 2.6
alpha_Bu = 3.8
alpha_Be = 3.8

# 4. Rician Factors (dB)
beta_BR = 3
beta_Ru = 3
beta_Re = 3
# "Other links: 0 dB" -> Tác giả mô phỏng có phần truyền thẳng yếu bằng tán xạ
beta_Bu = 0
beta_Be = 0

# =====================================================================
# SINH CÁC MA TRẬN / VECTOR KÊNH TRUYỀN
# =====================================================================
print("ĐANG SINH KÊNH TRUYỀN...\n")

# A. Kênh BS tới RIS (G) - C^{N x M}
G = generate_channel(pos_BS, pos_RIS, Nt=M, Nr=N, alpha=alpha_BR, Ricianft_dB=beta_BR)
print(f"Kích thước kênh G (BS-RIS): {G.shape} | Phải là ({N}, {M})")

# B. Các kênh liên quan tới K Users
h_k_list = []  # List chứa các h_k
g_k_list = []  # List chứa các g_k

for k in range(K_users):
    # Kênh BS tới User k (h_k) - C^{M x 1}
    h_k = generate_channel(pos_BS, pos_Users[k], Nt=M, Nr=1, alpha=alpha_Bu, Ricianft_dB=beta_Bu)
    h_k_list.append(h_k)

    # Kênh RIS tới User k (g_k) - C^{N x 1}
    g_k = generate_channel(pos_RIS, pos_Users[k], Nt=N, Nr=1, alpha=alpha_Ru, Ricianft_dB=beta_Ru)
    g_k_list.append(g_k)

print(f"Kích thước kênh h_k (BS-User): {h_k_list[0].shape} | Phải là ({M}, 1)")
print(f"Kích thước kênh g_k (RIS-User): {g_k_list[0].shape} | Phải là ({N}, 1)")

# C. Các kênh liên quan tới Eavesdropper
# Kênh BS tới Eve (h_e) - C^{M x 1}
h_e = generate_channel(pos_BS, pos_Eve, Nt=M, Nr=1, alpha=alpha_Be, Ricianft_dB=beta_Be)

# Kênh RIS tới Eve (g_e) - C^{N x 1}
g_e = generate_channel(pos_RIS, pos_Eve, Nt=N, Nr=1, alpha=alpha_Re, Ricianft_dB=beta_Re)

print(f"Kích thước kênh h_e (BS-Eve): {h_e.shape} | Phải là ({M}, 1)")
print(f"Kích thước kênh g_e (RIS-Eve): {g_e.shape} | Phải là ({N}, 1)")

# =====================================================================
# SINH STEERING VECTORS CHO MỤC TIÊU RADAR (SENSING TARGETS)
# =====================================================================
# Mục tiêu radar: {-60, -20, 20, 60} độ
target_angles_deg = [-60, -20, 20, 60]
target_angles_rad = np.deg2rad(target_angles_deg)

a_targets_list = []
for theta_l in target_angles_rad:
    a_l = generate_steering_vector(N, theta_l)
    a_targets_list.append(a_l)

print(
    f"Số lượng Target Steering Vectors a(theta_l): {len(a_targets_list)} vectors, kích thước mỗi vector: {a_targets_list[0].shape}")