"""CCRF et CCNF (Baltrusaitis et al. 2014 ; Imbrasaite et al. 2014) en numpy/scipy.

Modèle commun (chaîne de longueur n, voisins i, i+1) :
    Psi = - sum_i sum_k alpha_k (y_i - h_k(x_i))^2  - beta * sum_{(i,i+1)} (y_i - y_{i+1})^2
=> P(y|x) gaussienne de précision 2M, M = (sum_k alpha_k) I + beta * Lap,
   moyenne mu = M^-1 H alpha.
  - CCRF : h_k(x_i) = x_{i,k} (ici les sorties de la SVR, K = 1)
  - CCNF : h_k(x_i) = sigmoid(theta_k . x_i), K1 neurones (couche cachée)
Apprentissage : log-vraisemblance conditionnelle + L2 sur alpha, beta (et theta), L-BFGS-B.
"""
import numpy as np
from scipy.optimize import minimize


def laplacian(n):
    L = np.zeros((n, n))
    for i in range(n - 1):
        L[i, i] += 1; L[i + 1, i + 1] += 1
        L[i, i + 1] -= 1; L[i + 1, i] -= 1
    return L


def chunk_sequences(n_total, seq_len):
    """Découpe [0, n_total) en séquences contiguës de longueur seq_len (la dernière peut être plus courte)."""
    return [np.arange(s, min(s + seq_len, n_total)) for s in range(0, n_total, seq_len)]


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class _ChainGaussianCRF:
    seq_len = 7

    def _nll_core(self, alpha, beta, H, Y, L):
        """H: (S,n,K), Y: (S,n). Renvoie nll, dnll/dalpha, dnll/dbeta, dnll/dH."""
        S, n, K = H.shape
        M = alpha.sum() * np.eye(n) + beta * L
        Minv = np.linalg.inv(M)
        _, logdet = np.linalg.slogdet(M)
        c = H @ alpha                    # (S,n)
        mu = c @ Minv                    # (S,n)
        R = Y - mu
        nll = np.einsum("sn,sn->", R @ M, R) - 0.5 * S * logdet
        g_alpha = -2.0 * np.einsum("snk,sn->k", H, R) + ((Y ** 2).sum() - (mu ** 2).sum() - 0.5 * S * np.trace(Minv))
        g_beta = np.einsum("sn,sn->", Y @ L, Y) - np.einsum("sn,sn->", mu @ L, mu) - 0.5 * S * np.trace(Minv @ L)
        g_H = -2.0 * R[:, :, None] * alpha[None, None, :]
        return nll, g_alpha, g_beta, g_H

    def _predict_from_H(self, H_full):
        """H_full: (N,K) pour une séquence temporelle continue (une session)."""
        out = np.empty(H_full.shape[0])
        for idx in chunk_sequences(len(out), self.seq_len):
            n = len(idx)
            M = self.alpha_.sum() * np.eye(n) + self.beta_ * laplacian(n)
            out[idx] = np.linalg.solve(M, H_full[idx] @ self.alpha_)
        return out

    @staticmethod
    def _stack(blocks, seq_len):
        """blocks : liste de (A, y) contigus (une session chacun) -> séquences pleines de longueur seq_len."""
        As, Ys = [], []
        for A, y in blocks:
            for idx in chunk_sequences(len(y), seq_len):
                if len(idx) == seq_len:
                    As.append(A[idx]); Ys.append(y[idx])
        return np.stack(As), np.stack(Ys)


class CCRF(_ChainGaussianCRF):
    def __init__(self, lam_alpha=1.0, lam_beta=0.1, seq_len=7):
        self.lam_alpha, self.lam_beta, self.seq_len = lam_alpha, lam_beta, seq_len

    def fit(self, blocks):
        """blocks : liste de (F, y) avec F (N,K) = prédictions de base (SVR), une entrée par session."""
        H, Y = self._stack(blocks, self.seq_len)
        K = H.shape[2]
        L = laplacian(self.seq_len)

        def f(p):
            a, b = p[:K], p[K]
            nll, ga, gb, _ = self._nll_core(a, b, H, Y, L)
            nll += self.lam_alpha * (a @ a) + self.lam_beta * b * b
            return nll, np.r_[ga + 2 * self.lam_alpha * a, gb + 2 * self.lam_beta * b]

        p0 = np.r_[np.ones(K), 1.0]
        res = minimize(f, p0, jac=True, method="L-BFGS-B", bounds=[(1e-8, None)] * (K + 1))
        self.alpha_, self.beta_ = res.x[:K], res.x[K]
        return self

    def predict(self, F):
        return self._predict_from_H(np.atleast_2d(F.T).T)


class CCNF(_ChainGaussianCRF):
    def __init__(self, n_neurons=10, lam_alpha=1.0, lam_beta=0.1, lam_theta=1e-2, seq_len=7,
                 max_iter=300, random_state=0):
        self.n_neurons, self.lam_alpha, self.lam_beta = n_neurons, lam_alpha, lam_beta
        self.lam_theta, self.seq_len, self.max_iter, self.random_state = lam_theta, seq_len, max_iter, random_state

    def fit(self, blocks):
        """blocks : liste de (X, y) standardisés, une entrée par session."""
        X, Y = self._stack(blocks, self.seq_len)
        S, n, d = X.shape
        Xb = np.concatenate([X, np.ones((S, n, 1))], axis=2)   # biais
        K = self.n_neurons
        L = laplacian(n)
        rng = np.random.default_rng(self.random_state)
        theta0 = rng.normal(scale=1.0 / np.sqrt(d + 1), size=(K, d + 1))

        def unpack(p):
            return p[:K], p[K], p[K + 1:].reshape(K, d + 1)

        def f(p):
            a, b, th = unpack(p)
            H = _sigmoid(Xb @ th.T)                              # (S,n,K)
            nll, ga, gb, gH = self._nll_core(a, b, H, Y, L)
            dZ = gH * H * (1.0 - H)
            gth = np.einsum("snk,snd->kd", dZ, Xb)
            th_nb = th.copy(); th_nb[:, -1] = 0                  # pas de pénalité sur le biais
            nll += self.lam_alpha * (a @ a) + self.lam_beta * b * b + self.lam_theta * (th_nb ** 2).sum()
            return nll, np.r_[ga + 2 * self.lam_alpha * a, gb + 2 * self.lam_beta * b,
                              (gth + 2 * self.lam_theta * th_nb).ravel()]

        p0 = np.r_[np.ones(K), 1.0, theta0.ravel()]
        bounds = [(1e-8, None)] * (K + 1) + [(None, None)] * (K * (d + 1))
        res = minimize(f, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": self.max_iter})
        self.alpha_, self.beta_, self.theta_ = unpack(res.x)
        return self

    def predict(self, X):
        H = _sigmoid(np.c_[X, np.ones(len(X))] @ self.theta_.T)
        return self._predict_from_H(H)
