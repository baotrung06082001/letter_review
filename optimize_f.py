import cvxpy as cp
import numpy as np
from numpy import linalg as LA
from config import *


# Lưu ý: với f là một ma trận thì f[:, 0] cho ra một vector (4,), và f[:, [0]] cho ra ma trận vector cột (4,1)

## Definition of optimizing-f_k-given-Phi function
"""
Hàm tối ưu hóa các vector beamforming với ma trận Phi cho trước:
Hàm này nhận các kênh truyền tới các người dùng và cả kênh truyền tới eve, kênh truyền giữa BS-RIS
loop index của hàm là i.
do ta cần tối ưu hóa K vector beamforming cho K người dùng nên tại mỗi vòng lặp i, cần K vòng lặp con cho K vectors
B1. Tính các ràng buộc: gamma_k, H_k, H_e theo định nghĩa trong letter
B2. Tuyến tính hóa Secrecy rate: tại F^(i) tính R_(sec,k)_hat(F) theo định nghĩa sử dụng First-Taylor Approximation
B3. Tuyến tính hóa lambda_max là eigenvector tương ứng với mu_k
    Tuyến tính hóa được lower bound theo định nghĩa
B4. Giải Convex SDP là bài toán 16 với các ràng buộc có được từ bước 1,2,3
B5. Cập nhật F_k(i+1) = F_k*. Sau đó so sánh với threshold epsilon để xem hội tụ chưa. nếu hội tụ thì stop, ko thì i=i+1
"""

#printmatrix(a[[0], :])


t = 0   # tạm thời fix outer loop index t = 0 tương ứng với vòng lặp đầu tiên, beamforming vector là ngẫu nhiên
def optf(h_k, g_k, h_e, g_e, G, Phi, t, opt_f_list):
    prev_obj = -np.inf
    # Do Phi thay đổi nên tk cũng thay đổi. Do đó tk sẽ được định nghĩa trong đây thay vì bên ngoài main
    # Tuy nhiên trong hàm này thì Phi fixed
    # Belows are fixed terms in one iteration
    tkH = np.zeros((K, M), dtype=complex)
    for k in range(K):
        tkH[k, :] = h_k[:, [k]].conj().T + g_k[:, [k]].conj().T @ Phi @ G

    teH = h_e.conj().T + g_e.conj().T @ Phi @ G

    for i in range(max_iter):
        # Introduce optimization variables
        qf = cp.Variable()
        #OptF = cp.Variable( (M, M), hermitian=True)
        F = [cp.Variable((M, M), hermitian=True) for _ in range(K)]
        #log2 = cp.Parameter()

        constraints = []

        # get f values
        if t == 0 and i == 0:
            f = np.zeros([M, K], dtype=complex)
            for k in range(K):
                f[:, [k]] = h_k[:, [k]] / np.linalg.norm(h_k[:, k])
            opt_f_list[0] = f
        else:
            f = opt_f_list[t]

        print("Before iteration {} starts, Beamforming vectors are:".format(i))
        printmatrix(f)


        #print("f = {}".format(f))  # In ra f để kiểm tra
        Fi = [np.zeros((M, M), dtype=complex )for _ in range(K)]
        for k in range(K):
            f_k = f[:, [k]]
            Fi[k] = f_k @ f_k.conj().T

        gamma_ks = np.zeros(K)
        for k in range(K):
            gamma_ks[k] = 1 / (aris_noisevar * LA.norm(g_k[:, [k]].conj().T @ Phi)**2 + user_noisevar)
        gamma_e = 1 / (aris_noisevar * LA.norm(g_e.conj().T @ Phi) ** 2 + eve_noisevar)

        H_k = [np.zeros((M, M), dtype=complex) for _ in range(K)]
        for k in range(K):
            H_k[k] = gamma_ks[k] * (tkH[[k], :]).conj().T @ (tkH[[k], :])
        H_e = gamma_e * teH.conj().T @ teH

        # constraint 16b
        Rseck_hat = []
        for k in range(K):
            #F0 = Fi[k]

            Ruk_hat = (
                    cp.log(cp.sum([cp.real(cp.trace(H_k[k] @ F[j])) for j in range(K)]) + 1) / log2
                    - cp.log(cp.sum([cp.real(cp.trace(H_k[k] @ Fi[j])) for j in range(K) if j != k]) + 1) / log2
                    - (
                       cp.sum([cp.real(cp.trace(H_k[k] @ (F[j] - Fi[j]))) for j in range(K) if j != k])
                       / (log2 * (cp.sum([cp.real(cp.trace(H_k[k] @ Fi[j])) for j in range(K) if j != k]) + 1))
                    )
            )

            Rek_hat = (
                    cp.log(cp.sum([cp.real(cp.trace(H_e @ Fi[j])) for j in range(K)]) + 1) / log2
                    + (
                       cp.sum([cp.real(cp.trace(H_e @ (F[j] - Fi[j]))) for j in range(K)])
                       / (log2 * (cp.sum([cp.real(cp.trace(H_e @ Fi[j])) for j in range(K)]) + 1))
                    )
                    - cp.log(cp.sum([cp.real(cp.trace(H_e @ F[j])) for j in range(K) if j != k]) + 1) / log2
            )

            Rseck_hat.append(Ruk_hat - Rek_hat)

            constraints.append( Rseck_hat[k] >= R_th )  # constraint 16b

            #print("Ruk_hat:", Ruk_hat.curvature)
            #print("Rek_hat:", Rek_hat.curvature)
            #print("Rseck_hat:", Rseck_hat[k].curvature)
            #print("Ruk_hat - Rek_hat:", (Ruk_hat - Rek_hat).curvature)

        # constraints 16c_10b
        for l in range(L):
            a_thetal = a[[l], :].T
            Q_l = G.conj().T @ Phi.conj().T @ a_thetal @ a_thetal.conj().T @ Phi @ G
            sum_tr_QlFk = sum(cp.real(cp.trace(Q_l @ F[k])) for k in range(K))
            constraints.append(qf <= sum_tr_QlFk)   # constraints 16c_10b

        # constraint 16c_10d
        PBS = sum(cp.real(cp.trace(F[k])) for k in range(K))
        constraints.append(PBS <= PBSmax)  # constraints 16c_10d

        # constraint 16c_10e
        Tf = G.conj().T @ Phi.conj().T @ Phi @ G
        PARISonly = sum(cp.real(cp.trace(Tf @ F[k])) for k in range(K))
        PARIS = PARISonly + ( aris_noisevar * np.linalg.norm(Phi)**2 )
        constraints.append(PARIS <= PARISmax)  # constraints 16c_10e

        # constraint 16c_10f
        for k in range(K):
            constraints.append(F[k] >> 0) # constraint 16c_10f

        # Just add a lower bound
        constraints.append(qf >= 0)


        ## Form the objective function
        # Penalty term for rank-1
        rho = np.ones(K) * 1
        penalty = []
        for k in range(K):
            lam_vals, lam_vecs = np.linalg.eigh(Fi[k])
            mu = get_max_eigvt(Fi[k])
            #penalty_k = rho[k] * ( cp.lambda_max(Fi[k]) + cp.real(cp.trace( mu @ mu.conj().T @ (F[k] - Fi[k])) - cp.trace(F[k])))
            penalty_k = rho[k] * ( cp.lambda_max(Fi[k]) + cp.real(cp.trace( mu @ mu.conj().T @ (F[k] - Fi[k]))) - cp.trace(F[k]))
            penalty.append(penalty_k)
        objective = qf + cp.sum(penalty)
        prob = cp.Problem(cp.Maximize(objective), constraints)

        prob.solve()

        curr_obj = prob.value
        print("Inner iteration i = {}".format(i))
        print("Opt problem status: {}".format(prob.status))
        print("qf Value", qf.value)
        if abs(curr_obj - prev_obj) > epsilon:
            print("Not Converged yet at iteration i = {}".format(i))
        else:
            print("Converged at iteration i = {}".format(i))
            for k in range(K):
                #print("f_{}:".format(k+1))
                f[:, [k]] = fkfromFk(F[k].value)
                #print(f[:, [k]])
            #print("Optimal f:")
            #printmatrix(f)
            break
        prev_obj = curr_obj

        opt_f_list[i] = f

        print()

    return f
