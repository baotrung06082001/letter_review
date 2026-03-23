import cvxpy as cp
import numpy as np
from numpy import linalg as LA
from config import *

"""
Hàm này tối ưu hóa Phi với các vector beamforming cho trước

"""
t=0

def optphi(h_k, g_k, h_e, g_e, G, f, t, opt_phi_list):
    prev_obj = -np.inf
    for j in range(max_iter):
        # Introduce optimization variables
        qv = cp.Variable()
        V = cp.Variable((N+1, N+1), hermitian=True)
        # optimization constraints declaration
        constraints = []

        # get phi value
        if t == 0 and j == 0:
            # phase shift array
            theta_n = 2 * np.pi * np.random.rand(N)
            # ARIS amplitude scale array
            beta_n = beta_max * np.random.rand(N)
            # ARIS reflection matrix
            phi = beta_n * np.exp(1j * theta_n)
            #phi = np.ones(N, dtype=complex)
            opt_phi_list[0] = phi
        else:
            phi = opt_phi_list[t]
        #phi = phi.reshape(-1, 1)

        #print("Before iteration {} starts, diagonal vector phi of ARIS matrix Phi is:".format(j))
        #printmatrix(phi)

        ## definition of variables

        phiH = phi.conj().T
        #print(phiH)
        v = (np.insert(phiH, 0, 1 + 1j * 0 )).conj().T
        v = v.reshape(-1, 1)
        Vj = v @ v.conj().T

        lam_k = 1 / user_noisevar
        lam_e = 1 / eve_noisevar

        # steering vectors, called a is a matrix whose rows are steering vectors for each target
        a = np.zeros((L, N), dtype=complex)
        for l in range(L):
            theta_l = AODs[l]
            for n in range(N):
                a[l, n] = np.exp(1j * n * (2 * np.pi * d * np.sin(theta_l) / lam))
        #printmatrix(a[[0], :])

        ## construct matrices for legitimate users

        Rseck_tilde = []
        for k in range(K):
            #print("k: {}".format(k))
            g = g_k[:, k]
            gH = g.conj().T
            Uk = np.zeros((N+1, N+1)) + 1j * np.zeros((N+1, N+1))
            Uk[1:(N+1), 1:(N+1)] = np.diag(g) @ np.diag(gH)
            Uk = lam_k * aris_noisevar * Uk                          # equation (17)
            #printmatrix(Uk)

            innermatrixSk = np.zeros((N+1, M)) + 1j * np.zeros((N+1, M))
            hk = h_k[:, k]
            innermatrixSk[0, :] = hk.conj().T
            innermatrixSk[1:(N+1), :] = np.diag(gH) @ G
            runsum1 = sum( f[:, [j]] @ f[:, [j]].conj().T for j in range(K))
            Sk = lam_k * innermatrixSk @ runsum1 @ innermatrixSk.conj().T + Uk   # equation (18)

            runsum2 = sum( f[:, [j]] @ f[:, [j]].conj().T for j in range(K)if j != k)
            Duk = lam_k * innermatrixSk @ runsum2 @ innermatrixSk.conj().T + Uk   # equation (19)

            ge = g_e.reshape(N)
            geH = ge.conj().T
            Ue = np.zeros((N+1, N+1)) + 1j * np.zeros((N+1, N+1))
            Ue[1:(N + 1), 1:(N + 1)] = np.diag(ge) @ np.diag(geH)
            Ue = lam_e * aris_noisevar * Ue

            innermatrixSe = np.zeros((N + 1, M)) + 1j * np.zeros((N + 1, M))
            he = h_e
            innermatrixSe[0, :] = he.conj().T
            innermatrixSe[1:(N + 1), :] = np.diag(geH) @ G
            runsum3= sum(f[:, [j]] @ f[:, [j]].conj().T for j in range(K))
            Se = lam_e * innermatrixSe @ runsum3 @ innermatrixSe.conj().T + Ue  # equation (18b)

            runsum4 = sum(f[:, [j]] @ f[:, [j]].conj().T for j in range(K) if j != k)
            Dek = lam_e * innermatrixSe @ runsum4 @ innermatrixSe.conj().T + Ue  # equation (19b)

            Ruk_tilde = (
                cp.log(cp.real(cp.trace(Sk @ V) + 1)) / log2
                - cp.log(cp.real(cp.trace(Duk @ Vj) + 1)) / log2
                - (cp.real(cp.trace(Duk @ (V - Vj))))
                / (log2 * (cp.real(cp.trace(Duk @ Vj) + 1)))
            )

            Rek_tilde = (
                    cp.log(cp.real(cp.trace(Se @ Vj) + 1)) / log2
                    + (cp.real(cp.trace(Se @ (V - Vj))))
                    / (log2 * (cp.real(cp.trace(Se @ Vj) + 1)))
                    - (cp.log(cp.real(cp.trace(Dek @ V) + 1)) / log2)
            )

            Rseck_tilde.append(Ruk_tilde - Rek_tilde)
            constraints.append(Rseck_tilde[k] >= R_th)          # constraint 28b



        ## Definition of other matrices: Wl, El, Gv for appending other constraints
        Gv = np.zeros((N + 1, N + 1)) + 1j * np.zeros((N + 1, N + 1))
        Gv[1:(N + 1), 1:(N + 1)] = sum(np.diag(G @ f[:, [k]]) @ np.diag(f[:, [k]].conj().T @ G.conj().T) for k in
                                        range(K)) + aris_noisevar * np.eye(N)
        # constraint 28d of the output power of the active RIS
        PARIS = cp.real(cp.trace(Gv @ V))
        constraints.append(PARIS <= PARISmax)                  # constraint 23d

        constraints.append(V[0, 0] == 1)                       # constraint 23f

        for n in range(1, N+1):
            constraints.append(cp.real(V[n, n]) <= beta_max_squared)    # constraint 23g

        constraints.append(V >> 0)                             # constraint 23h

        # just add a lower bound
        constraints.append(qv >= 0)

        ## continue defining others
        W = []
        E = []
        for l in range(L):
            theta_l = AODs[l]
            for n in range(N):
                a[l, n] = np.exp(1j * n * (2 * pi * d * np.sin(theta_l) / lam))

            W_l = np.zeros((N+1, N+1)) + 1j * np.zeros((N+1, N+1))
            runsum5 = sum( f[:, [k]] @ f[:, [k]].conj().T for k in range(K))
            W_l[1:(N+1), 1:(N+1)] = np.diag((a[l, :]).conj().T) @ G @ runsum5 @ G.conj().T @ np.diag(a[l, :])
            W.append(W_l)

            E_l = np.zeros((N+1, N+1)) + 1j * np.zeros((N+1, N+1))
            E_l[1:(N+1), 1:(N+1)] = aris_noisevar * np.diag((a[l, :]).conj().T) @ np.diag(a[l, :])
            E.append(E_l)

            # constraint 23b: Beam pattern gain across angle theta_l constraints
            P_at_thetal = cp.real(cp.trace(W[l] @ V))
            constraints.append(qv <= P_at_thetal)

            # constraint 23e: the active RIS-induced noise power in direction theta_l constraints
            XilARIS = cp.real(cp.trace(E[l] @ V))
            constraints.append(XilARIS <= aris_noisevar) # no XilARIS value in letter, so use noise variance instead

        ## Form the objective function
        tau = 1
        lam_vals, lam_vecs = np.linalg.eigh(Vj)
        mu = get_max_eigvt(Vj)
        #objective = qv + tau * ( cp.lambda_max(Vj) + cp.real(cp.trace(mu @ mu.conj().T @ (V - Vj)) - cp.trace(V)))
        objective = qv + tau * ( cp.lambda_max(Vj) + cp.real(cp.trace(mu @ mu.conj().T @ (V - Vj))) - cp.trace(V))
        prob = cp.Problem(cp.Maximize(objective), constraints)
        prob.solve()

        curr_obj = qv.value
        print("Inner iteration j = {}".format(j))
        print("Opt problem status: {}".format(prob.status))
        print("qv Value", prob.value)
        if abs(curr_obj - prev_obj) > epsilon:
            print("Not Converged yet at iteration j = {}".format(j))
        else:
            print("Converged at iteration j = ", j)
            #print("V")
            #printmatrix(V.value)
            #print("Phi:")
            Phi = VtoPhi(V.value)
            #print("Phi:")
            #printmatrix(Phi)
            #print("phi:")
            #print(np.diag(Phi))
            break
        prev_obj = curr_obj
        Phi = VtoPhi(V.value)
        phi_new = np.diag(Phi)
        opt_phi_list[j] = phi_new
        #opt_phi_list[j] = phi.copy()
        print()

    return Phi