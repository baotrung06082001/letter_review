



import numpy as np

def BS_transmit_signal(Fk, M, K, ):
    # generate ramdon signal for user k
    s = (np.random.randn(K) + 1j*np.random.randn(K)) / np.sqrt(2)

    x = np.zeros((M, 1), dtype=complex)
    for k in range(K):
        x += f_list[k] * s[k]

    return x, s


def generate_symbol():
    # s_k ~ CN(0,1)
    return (np.random.randn() + 1j*np.random.randn()) / np.sqrt(2)
s = np.array([generate_symbol() for _ in range(K)])
# s.shape = (K,)
# Example: random beamforming (chỉ để test)
f = []
for k in range(K):
    fk = (np.random.randn(M) + 1j*np.random.randn(M)) / np.sqrt(2)
    f.append(fk.reshape(-1, 1))  # shape (M,1)
x = np.zeros((M, 1), dtype=complex)

for k in range(K):
    x += f[k] * s[k]
# Kiểm tra công suất phát
tx_power = np.linalg.norm(x)**2
sum_fk_power = sum(np.linalg.norm(fk)**2 for fk in f)

# The Gaussian signal symbol ~ the s_k~CN(0,1) in the letter (there is no modulation technique used in the letter
s_k = (np.random.randn() + 1j*np.random.randn()) / np.sqrt(2)

# the dual-functional beamforming vector for the user k

# moojt hafm duy nhat

