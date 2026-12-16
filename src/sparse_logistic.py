"""Accelerated soft thresholding for Sean's multinomial L1 path.

The loss uses the sum-loss convention of sklearn LogisticRegression(C=C),
divided throughout by n. The last column is the unpenalized intercept.
"""
import numpy as np
from scipy.special import log_softmax


def fit_l1(X, y, C, initial=None, tol=1e-6, max_iter=10000):
    """Minimize mean NLL + ||W||_1/(n*C) with an unpenalized intercept.

    X includes a final column of ones, y is one-hot. Accelerated proximal
    gradient uses a quadratic upper bound on the smooth loss. Check the
    largest absolute KKT violation on the actual, unextrapolated iterate.
    """
    n = len(X)
    penalty = np.full((X.shape[1], 1), 1.0 / (n * C))
    penalty[-1] = 0.0
    w = np.zeros((X.shape[1], y.shape[1])) if initial is None else initial.copy()
    z, logits = w, X @ w
    extrapolated = logits
    step = 1.0
    rows = np.arange(n), y.argmax(axis=1)
    for iteration in range(1, max_iter + 1):
        logp = log_softmax(extrapolated, axis=1)
        loss = -logp[rows].mean()
        grad = X.T @ (np.exp(logp) - y) / n
        step *= 1.05
        while True:
            u = z - step * grad
            candidate = np.sign(u) * np.maximum(np.abs(u) - step * penalty, 0)
            delta = candidate - z
            scores = X @ candidate
            log_new = log_softmax(scores, axis=1)
            new_loss = -log_new[rows].mean()
            bound = loss + (grad * delta).sum() + (delta * delta).sum() / (2 * step)
            if new_loss <= bound + 1e-14:
                break
            step *= 0.5
            if step < 1e-14:
                raise ArithmeticError("L1 line search failed")

        if iteration == 1 or iteration % 10 == 0 or iteration == max_iter:
            g = X.T @ (np.exp(log_new) - y) / n
            residual = np.where(candidate == 0, np.maximum(np.abs(g) - penalty, 0),
                                np.abs(g + penalty * np.sign(candidate))).max()
            if residual <= tol:
                return candidate, dict(
                    iterations=iteration, max_kkt=residual,
                    objective=new_loss + (penalty * np.abs(candidate)).sum(),
                    n_features_used=np.any(candidate[:-1] != 0, axis=1).sum(),
                    n_nonzero_coefs=np.count_nonzero(candidate[:-1]),
                )
        # Restart acceleration if momentum points uphill.
        momentum = 0 if (delta * (candidate - w)).sum() < 0 else (iteration - 1) / (iteration + 2)
        z = candidate + momentum * (candidate - w)
        extrapolated = scores + momentum * (scores - logits)
        w, logits = candidate, scores
    raise RuntimeError(f"L1 did not converge for C={C}, KKT residual {residual}")


class SparseLogistic:
    """Fit one C at a time. Use warm starts only on the same training matrix."""

    def fit(self, x, y, C, initial=None):
        self.classes_, group = np.unique(y, return_inverse=True)
        targets = np.eye(len(self.classes_))[group]
        design = np.column_stack((x, np.ones(len(x))))
        self.weights, self.info = fit_l1(design, targets, C, initial=initial)
        return self

    def predict(self, x):
        logits = x @ self.weights[:-1] + self.weights[-1]
        return self.classes_[logits.argmax(1)]
