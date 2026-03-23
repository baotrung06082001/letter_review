import numpy as np

def dB2li(dBvalue):
    return 10 ** (dBvalue / 10)
def gen_user_positions(center, number_of_users):
    angles = np.linspace(0, 2*np.pi, number_of_users, endpoint=False) # tạo các góc cách đều nhau
    user_pos = np.zeros((number_of_users, 2))
    for k in range(number_of_users):
        user_pos[k, 0] = center[0] + 3 * np.cos(angles[k])
        user_pos[k, 1] = center[1] + 3 * np.sin(angles[k])
    return user_pos

################################################################################################## SIMULATION PARAMETERS
K = 3  # number of users
M = 4  # number of BS antennas
L = 4  # number of targets
N = 12  # number of RIS reflection elements
R_th = 2 # secrecy rate threshold


alpha_BR = 2.2  # path loss exponent of BS-RIS propagation path
alpha_Re = alpha_Ru = 2.6  # path loss exponent of RIS-eve, RIS-user propagation path
alpha_Be = alpha_Bu = 3.8  # path loss exponent of BS-eve, BS-user propagation path

beta_Ru = beta_Re = beta_BR = 2    # = dB2li(3)   # Rician factor
beta_Be = beta_Bu = dB2li(0) # = 1
beta_max = 5 # làm tròn tới số thập phân thứ hai
beta_max_squared = dB2li(beta_max)
fc = 5e9
lam = 3e8/fc # wavelength
d = lam/2    # inter-element spacing of RIS
Ptotal = 2.5 # = dB2li(34)/1000  # total power budget is 34 dBm (decibel milliwatt) equals ~2,511.89 mW (~2.5W by divided by 1000)
PARISmax = Ptotal * 0.1
PBSmax = Ptotal - PARISmax


BS_position = [-3, 0]
RIS_position = [0, 3]
eve_position = [35, -2]
users_position = [50, 0]
user_positions = gen_user_positions(users_position, K)

target_AODs = np.array([-60, -20, 20, 60])  # angle of departure to targets
AODs = np.deg2rad(target_AODs)
user_noisevar = eve_noisevar = aris_noisevar = dB2li(-80)  # noise power variance (sigma^2)
epsilon = 1e-3  # stopping threshold
max_iter = 100
log2 = np.log(2)
pi = np.pi

random_bf = (np.random.randn(M, K) + 1j*np.random.randn(M, K)) / np.sqrt(2)
random_bf = random_bf / np.linalg.norm(random_bf, axis=0, keepdims=True)

def printmatrix(M):
    print("Matrix size", M.shape, ":")
    M = np.asarray(M)
    if M.ndim == 1:
        M = M.reshape(-1, 1)

    formatted = []
    for row in M:
        formatted_row = []
        for val in row:
            formatted_row.append(str(val))
        formatted.append(formatted_row)
    col_width = max(len(item) for row in formatted for item in row)
    for row in formatted:
        print("  ".join(item.ljust(col_width) for item in row))
    print()




def steering_vector(N, theta):
    if N == 1:
        return np.array([[1.0 + 0j]])
    n = np.arange(N)
    a = np.exp(1j * pi * n * np.sin(theta)) # assume that 2d=lambda so we just neglect thís term
    return a

a = np.zeros((L, N), dtype = complex)
for l in range(L):
    a[l, :] = steering_vector(N, AODs[l])
# each row of a is steering vector of RIS to direction theta_l

# call aBR the

def channel(Nt, Nr, d, alpha, Ricianft):
    pathloss = d ** (-alpha)

    K = Ricianft

    # LOS component (deterministic)
    H_los = np.ones((Nr, Nt), dtype=complex)

    # NLOS component (Rayleigh)
    H_nlos = (np.random.randn(Nr, Nt) + 1j*np.random.randn(Nr, Nt)) / np.sqrt(2)

    # ===== Rician channel =====
    H = np.sqrt(pathloss) * (
        np.sqrt(K / (K + 1)) * H_los +
        np.sqrt(1 / (K + 1)) * H_nlos
    )

    #scale_factor = 1e3
    #H = scale_factor * H

    return H



def gen_random_beamforming(number_of_antannas, number_of_users):
    W = (np.random.randn(number_of_antannas, number_of_users) + 1j*np.random.randn(number_of_antannas, number_of_users)) / np.sqrt(2)
    for k in range(number_of_users):
        W[:, k] /= np.linalg.norm(W[:, k])
    return W

def gen_sig(number_of_users):
    return (np.random.randn(number_of_users) + 1j * np.random.randn(number_of_users))/ np.sqrt(2)

def get_max_eigvt(matrix):
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues)
    return eigenvectors[:, max_idx].reshape(-1, 1)



def VtoPhi(V):
    eigvals, eigvecs = np.linalg.eigh(V)
    idx = np.argmax(eigvals)
    v = eigvecs[:, idx]
    v = v / v[0]
    phi = v[1:]
    Phi = np.diag(phi)
    return Phi

def fkfromFk(F):
    fk = np.zeros([M, 1])
    w, V = np.linalg.eigh(F)
    idx = np.argsort(-np.real(w))
    w_sorted = w[idx]
    V_sorted = V[:, idx]
    optf = V_sorted[:, 0]
    optfk = optf.reshape(M, 1)
    return optfk

def compute_beam_pattern(Phi, G, f, AODs):
    P_theta = []

    for l, theta in enumerate(AODs):
        # steering vector (N x 1)
        a = np.exp(1j * np.arange(N) * ( np.pi * np.sin(theta)))
        a = a.reshape(-1, 1) / np.sqrt(N)

        power = 0
        for k in range(K):
            val = a.conj().T @ Phi @ G @ f[:, [k]]   # scalar
            power += np.abs(val)**2

        power = power.item()
        P_theta.append(power)

        print(f"Beam pattern gain at theta[{l}]: {power:.6f}")

    return np.array(P_theta)
"""
import numpy as np
import cvxpy as cp
from numpy import linalg as LA
from config import *
from optimize_f import *
from optimize_phi import *




###################################### Channels Generation: kênh ngẫu nhiên nhưng không đổi ở toàn bộ chương trình
# BS to users
h_k = np.zeros((M, K), dtype = complex)
for k in range(K):
    dist_k = LA.norm(np.array(BS_position) - np.array(user_positions[k]))
    h_k[:, k] = channel( M, 1, dist_k, alpha_Bu, beta_Bu, fc)                #channel from BS to user k is h_k[:, k]
#print("h_k:")
#printmatrix(h_k)
# RIS to users
g_k = np.zeros((N, K), dtype = complex)
for k in range(K):
    dist_k = LA.norm(np.array(RIS_position) - np.array(user_positions[k]))
    g_k[:, k] = channel( N, 1, dist_k, alpha_Ru, beta_Ru, fc)                #channel from RIS to user k is g_k[:, k]
#print("g_k:")
#printmatrix(g_k)
# BS to eve
h_e = channel( 1, M, LA.norm(np.array(BS_position) - np.array(eve_position)), alpha_Be, beta_Be, fc)
#print("h_e:")
#printmatrix(h_e)
# RIS to eve
g_e = channel( 1, N, LA.norm(np.array(RIS_position) - np.array(eve_position)), alpha_Re, beta_Re, fc)
#print("g_e:")
#printmatrix(g_e)
# BS to RIS channel
G = channel(M, N, LA.norm(np.array(RIS_position) - np.array(BS_position)), alpha_BR, beta_BR, fc )
#print("G:")
#printmatrix(G)
################################################################################################ PHẦN CHƯƠNG TRÌNH CHÍNH

S = gen_sig(K)
#f = gen_random_beamforming(M, K)
#print("f:")
#printmatrix(f)

# BS transmit signal
x = np.zeros( (M, 1), dtype = complex)

for k in range(K):
    xku = f[:, [k]] * S[k]
    xku = xku.reshape(-1, 1)
    x = x + xku
#print("transmit signal x:")
#printmatrix(x)

# BS transmit power
tx_power = 0
for k in range(K):
    f_k = f[:, [k]]
    tx_power += LA.norm(f_k)**2
#print("Total transmit power: ", tx_power)

###################################################### ARIS MODEL
# phase shift array
theta_n =  2 * np.pi * np.random.rand(N)

# ARIS amplitude scale array
beta_n =  beta_max * np.random.rand(N)

# ARIS reflection matrix
phi = beta_n * np.exp(1j * theta_n)
Phi = np.diag(phi)
#print("Phi:")
#printmatrix(Phi)
# ARIS output power
nonoisePARIS = 0
for k in range(K):
    f_k = f[:, [k]]
    nonoisePARIS += LA.norm(Phi @ G @ f_k)**2

ARISnoise = aris_noisevar * LA.norm(Phi)**2
PARIS = nonoisePARIS + ARISnoise
# ARIS noise vector
#arisnoisevector = np.zeros( (N, 1), dtype = complex)
#print("arisnosie var: " , aris_noisevar)
arisnoisevector = (np.random.randn(12) + 1j*np.random.randn(12)) * (aris_noisevar / np.sqrt(2))
arisnoisevector = arisnoisevector.reshape(12, 1)
#printmatrix(arisnoisevector)




#############################################################   COMMUNICATION MODEL
# tkH Definition: note that each row of tkH matrix is tkH for user k
tkH = np.zeros((K, M), dtype = complex)
for k in range(K):
    tkH[k, :] = np.conjugate(h_k[:, k]).T + np.conjugate(g_k[:, k]).T @ Phi @ G
#print("tkH: ")
#printmatrix(tkH)

# teH Definition:
teH = np.conjugate(h_e).T + np.conjugate(g_e).T @ Phi @ G
#print("teH: ")
#printmatrix(teH)

# The received signal for user k (each row of matrix is received signal for each user)
y_k = np.zeros((K, 1), dtype = complex)
for k in range(K):
    n_k = (np.random.randn(1) + 1j*np.random.randn(1)) * (user_noisevar / np.sqrt(2))
    y_k[k, :] = (tkH[k, :]) @ x + g_k[:, k] @ Phi @ arisnoisevector + n_k
#printmatrix(y_k)
# The received signal for eve
n_e = (np.random.randn(1) + 1j*np.random.randn(1)) * (eve_noisevar / np.sqrt(2))
y_e = teH @ x + np.conjugate(g_e).T @ Phi @ arisnoisevector + n_e
#printmatrix(y_e)

# The achievable spectral efficiency for user k and corresponding eavesdropping spectral efficiency
R_uk = np.zeros((K, 1))
R_ek = np.zeros((K, 1))
for k in range(K):
    numeratoru = np.abs(tkH[k, :] @ f[:, k])**2   # signal power for user k
    numeratore = np.abs(teH @ f[:, k]) ** 2  # signal power for eve
    ttlpw = 0
    for i in range(K):
        ttlpw += np.abs(tkH[k, :] @ f[:, k])**2
    interference = ttlpw - numeratoru
    noiseu = aris_noisevar * LA.norm(np.conjugate(g_k[:, k]).T @ Phi)**2
    noisee = aris_noisevar * LA.norm(np.conjugate(g_e).T @ Phi) ** 2
    R_uk[k, :] = np.log2( 1 + numeratoru/(interference + noiseu + user_noisevar)).real
    R_ek[k, :] = np.log2(1 + numeratore / (interference + noisee + user_noisevar)).real
SR = R_uk - R_ek
#printmatrix(R_uk)
#printmatrix(R_ek)
#printmatrix(SR)
############################################################# RADAR MODEL
#steering vectors, called a is a matrix whose rows are steering vectors for each target
a = np.zeros((L, N), dtype = complex)
for l in range(L):
    theta_l = AODs[l]
    for n in range(N):
        a[l, n] = np.exp(1j * n * (2 * np.pi * d * np.sin(theta_l) / lam))
#printmatrix(a[[0], :])

# beam pattern Gain toward (target of the angle) theta_l, called bpG
bpG = np.zeros((L, 1))
for l in range(L):
    theta_l = AODs[l]
    bpG[l, :] = (np.conjugate(a[l, :]).T @ Phi @ G @ (f @ np.conjugate(f).T) @ np.conjugate(G).T @ np.conjugate(Phi).T @ a[l, :]).real
#printmatrix(bpG)

# ARIS-induced noise power in direction theta_l
xilaris = np.zeros((L, 1), dtype = complex)
for l in range(L):
    theta_l = AODs[l]
    xilaris[l, :] = aris_noisevar * np.conjugate(a[l, :]).T @ Phi @ np.conjugate(Phi).T @ a[l, :]
#printmatrix(xilaris)

###################### OPTIMIZATION FRAMEWORK PROPOSED BY AUTHOR


for t in range(5):
    print("Outer Iteration t = {}".format(t))
    print()
    print("START OPTIMIZING Beamforming vectors given Phi")
    print()
    f = optf(h_k, g_k, h_e, g_e, G, Phi)
    print("OPTIMIZING Beamforming vectors given Phi COMPLETED")
    print()
    print("START OPTIMIZING Phi given Beamforming vectors")
    print()
    phi = optphi(h_k, g_k, h_e, g_e, G, f)
    print()

    # Calculate the Secrecy Rate




    print("------------------------------------------------------------------------")

    print()


"""