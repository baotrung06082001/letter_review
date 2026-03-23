import numpy as np




import cvxpy as cp
import numpy as np


def solve_beamforming_sca(Hk_list, He,
                          R_th,
                          P_max,
                          rho_list,
                          max_iter=20,
                          tol=1e-3,
                          verbose=False):
    """
    Solve the beamforming subproblem using
    SCA + rank-1 penalty (SDR approach)

    Parameters
    ----------
    Hk_list : list of numpy arrays (Nt x Nt)
        User channel covariance matrices H_k
    He : numpy array (Nt x Nt)
        Eavesdropper channel covariance matrix
    R_th : float
        Secrecy rate threshold
    P_max : float
        Max transmit power
    rho_list : list
        Penalty parameters rho_k
    max_iter : int
        Max SCA iterations
    tol : float
        Convergence tolerance
    """

    K = len(Hk_list)
    Nt = Hk_list[0].shape[0]

    # =========================
    # INITIALIZATION
    # =========================
    F_prev = []

    for k in range(K):
        f = (np.random.randn(Nt) + 1j*np.random.randn(Nt)) / np.sqrt(2)
        f = f / np.linalg.norm(f)
        f = np.sqrt(P_max / K) * f
        F_prev.append(np.outer(f, f.conj()))

    # =========================
    # SCA OUTER LOOP
    # =========================
    for it in range(max_iter):

        F_vars = [cp.Variable((Nt, Nt), hermitian=True) for _ in range(K)]

        constraints = []

        # PSD constraints
        for k in range(K):
            constraints.append(F_vars[k] >> 0)

        # Power constraint
        total_power = cp.sum([cp.trace(F_vars[k]) for k in range(K)])
        constraints.append(total_power <= P_max)

        # =========================
        # Secrecy constraints (SCA)
        # =========================
        for k in range(K):

            Hk = Hk_list[k]

            # Previous iteration constants
            Su_prev = sum(np.trace(Hk @ F_prev[j]) for j in range(K))
            Iu_prev = sum(np.trace(Hk @ F_prev[j]) for j in range(K) if j != k)

            Se_prev = sum(np.trace(He @ F_prev[j]) for j in range(K))
            Ie_prev = sum(np.trace(He @ F_prev[j]) for j in range(K) if j != k)

            # Current variables
            Su = cp.sum([cp.trace(Hk @ F_vars[j]) for j in range(K)])
            Iu = cp.sum([cp.trace(Hk @ F_vars[j]) for j in range(K) if j != k])

            Se = cp.sum([cp.trace(He @ F_vars[j]) for j in range(K)])
            Ie = cp.sum([cp.trace(He @ F_vars[j]) for j in range(K) if j != k])

            # Lower bound R_u
            Ru_hat = (
                cp.log(Su + 1)/np.log(2)
                - np.log(Iu_prev + 1)/np.log(2)
                - (Iu - Iu_prev)/((Iu_prev + 1)*np.log(2))
            )

            # Upper bound R_e
            Re_hat = (
                np.log(Se_prev + 1)/np.log(2)
                + (Se - Se_prev)/((Se_prev + 1)*np.log(2))
                - cp.log(Ie + 1)/np.log(2)
            )

            R_sec_hat = Ru_hat - Re_hat

            constraints.append(R_sec_hat >= R_th)

        # =========================
        # Rank-1 penalty (linearized)
        # =========================
        penalty = 0

        for k in range(K):

            Fk_prev = F_prev[k]
            eigvals, eigvecs = np.linalg.eigh(Fk_prev)
            idx = np.argmax(eigvals)

            lambda_prev = eigvals[idx]
            mu = eigvecs[:, idx:idx+1]

            penalty += rho_list[k] * (
                lambda_prev
                + cp.real(cp.trace(mu @ mu.conj().T @ (F_vars[k] - Fk_prev)))
                - cp.trace(F_vars[k])
            )

        objective = cp.Maximize(penalty)

        prob = cp.Problem(objective, constraints)

        prob.solve(solver=cp.SCS, verbose=verbose)

        if prob.status not in ["optimal", "optimal_inaccurate"]:
            print("Problem infeasible or solver failed.")
            break

        F_new = [F_vars[k].value for k in range(K)]

        # =========================
        # Convergence check
        # =========================
        diff = sum(
            np.linalg.norm(F_new[k] - F_prev[k], 'fro')
            for k in range(K)
        )

        if verbose:
            print(f"Iteration {it}, diff = {diff:.4e}")

        if diff < tol:
            if verbose:
                print("Converged.")
            break

        F_prev = F_new

    return F_prev