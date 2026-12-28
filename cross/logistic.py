"""Deterministic double-precision logistic regression. Binary log-loss with L2 on non-intercept terms."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from signals import PENALTY

def fit_cpu(x,y):
    def loss(w):
        t=x@w
        value=(np.sum(np.logaddexp(0.,t)-y*t)+PENALTY*.5*np.dot(w[1:],w[1:]))/len(y)
        g=x.T@(expit(t)-y)
        g[1:]+=PENALTY*w[1:]
        return value,g/len(y)
    fit=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=300,ftol=1e-12,gtol=1e-8))
    if not fit.success or not np.isfinite(fit.x).all():raise RuntimeError(fit.message)
    return fit.x,dict(steps=fit.nit,cost=fit.fun,gradient_max=float(abs(fit.jac).max()))

