import numpy as np
import cvxpy as cp
from numpy import linalg as LA
from config import *
from optimize_f import *
from optimize_phi import *

############## Channels Generation: kênh ngẫu nhiên nhưng không đổi ở toàn bộ chương trình
# BS to users link
h_k = np.zeros((M, K), dtype = complex)
for k in range(K):
    dist_k = LA.norm(np.array(BS_position) - np.array(user_positions[k]))
    h_k[:, k] = channel( M, 1, dist_k, alpha_Bu, beta_Bu)                #channel from BS to user k is h_k[:, k]

# RIS to users link
g_k = np.zeros((N, K), dtype = complex)
for k in range(K):
    dist_k = LA.norm(np.array(RIS_position) - np.array(user_positions[k]))
    g_k[:, k] = channel( N, 1, dist_k, alpha_Ru, beta_Ru)                #channel from RIS to user k is g_k[:, k]

# BS to eve link
h_e = channel( 1, M, LA.norm(np.array(BS_position) - np.array(eve_position)), alpha_Be, beta_Be)

# RIS to eve link
g_e = channel( 1, N, LA.norm(np.array(RIS_position) - np.array(eve_position)), alpha_Re, beta_Re)

# BS to RIS link
G = channel(M, N, LA.norm(np.array(RIS_position) - np.array(BS_position)), alpha_BR, beta_BR)

#print("-------------------------------------------------")
#print("KIỂM TRA CÁC KÊNH CÓ BỊ THAY ĐỔI KHÔNG")
#print("h_k")
#printmatrix(h_k)
#print("h_e")
#printmatrix(h_e)
#print("g_k")
#printmatrix(g_k)
#print("g_e")
#printmatrix(g_e)
#print("G")
#printmatrix(G)

print("-------------------------------------------------")

################### PHẦN CHƯƠNG TRÌNH CHÍNH

S = gen_sig(K)
f = gen_random_beamforming(M, K)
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
#print("Before Optimization, tkH: ")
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
opt_f_list = [None] * max_iter
opt_phi_list = [None] * max_iter


for t in range(25):
    print("OUTER ITERATION t = {}".format(t))
    print()
    print("START OPTIMIZING Beamforming vectors given Phi")
    print()
    f = optf(h_k, g_k, h_e, g_e, G, Phi, t, opt_f_list)
    print("OPTIMIZING Beamforming vectors given Phi COMPLETED")
    #print("AT OUTER ITERATION t={} OPTIMIZED BEAMFORMING VECTOR IS".format(t))
    #printmatrix(f)
    print("--------------------------------------------------------------------")
    opt_f_list[t+1] = f
    print("START OPTIMIZING Phi given Beamforming vectors")
    print()
    Phi = optphi(h_k, g_k, h_e, g_e, G, f, t, opt_phi_list)
    print()
    #print("Phi:")
    #printmatrix(Phi)
    print("--------------------------------------------------------------------")
    opt_phi_list[t+1] = np.diag(Phi)


    # Calculate the Secrecy Rate
    # Update tkH, teH after obtaining optimized Phi
    Secrecy_Rate = []
    teH = h_e.conj().T + g_e.conj().T @ Phi @ G
    print("===========================================================")
    print("After outer iteration t = {}".format(t))
    for k in range(K):
        tkH[k, :] =h_k[:, k].conj().T + g_k[:, k].conj().T @ Phi @ G
        # Use obtained teH and tkH to calculate new Rek and Ruk
        eve_signal = np.abs(teH @ f[:, k]) **2
        Rek = np.log2(1 + eve_signal
                      / ((sum(np.abs(tkH[k, :] @ f[:, j]) ** 2 for j in range(K) if j != k)
                         + aris_noisevar * LA.norm(g_e.conj().T @ Phi) **2 + eve_noisevar ))
                      )
        userk_signal = np.abs(tkH[k, :] @ f[:, k]) **2
        Ruk = np.log2(1 + userk_signal
                      / ((sum(np.abs(tkH[k, :] @ f[:, [j]]) ** 2 for j in range(K) if j != k)
                         + aris_noisevar * LA.norm(g_k[:, k].conj().T @ Phi) **2 + user_noisevar ))
                      )
        Secrecy_Rate.append(Ruk - Rek)

        print("Secrecy Rate of user {}:".format(k))
        print(Secrecy_Rate[k])

    beam_pattern = compute_beam_pattern(Phi, G, f, AODs)



    #












    print("------------------------------------------------------------------------")

    print()

