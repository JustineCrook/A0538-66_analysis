"""
Code to calculate radio polarisation upper limits. 
"""

##################################################################################################
## IMPORTS

from scipy.special import iv # modified Bessel function of the first kind of order zero 
from scipy.integrate import quad # numerical integration function
import numpy as np


##################################################################################################

## From Vaillancourt (2006)
def polarisation_limits(p, dp, confidence=0.9973, tol=1e-8):
    """
    Calculate the polarization limit for a given confidence interval.

    Parameters:
    - p (float): Measured polarization.
    - dp (float): Uncertainty in polarization.
    - confidence (float): Desired confidence interval (default: 0.9973 for 3-sigma).
    - tol (float): Tolerance for convergence (default: 1e-6).

    Returns:
    - float: Maximum intrinsic polarization (p0_max) for the given confidence interval.
    """
    
    # Precompute normalisation factor (Equation 9 with correction)
    # This is used to ensure that the probability distribution integrates to 1.
    N = (p / dp) * (np.pi / 2) ** 0.5 * np.exp(-p**2 / (4 * dp**2)) * iv(0, p**2 / (4 * dp**2))

    # Define the integrand (Equation 6), that represents the PDF of the intrinsic polarisation p0, derived from the observed polarisation p
    def integrand(p0):
        return (p / dp) * np.exp(-1 * (p**2 + p0**2) / (2 * dp**2)) * iv(0, p * p0 / dp**2) * (1.0 / dp) / N

    # Use a binary search to find the maximum intrinsic polarisation (p0_max) such that the integral of the PDF from 0 to p0_max equals the desired confidence.
    # The binary search shrinks the interval [p0_min, p0_max] until the result converges within a tolerance tol.
    p0_min = 0.01 * dp
    p0_max = 100 * dp
    while p0_max - p0_min > tol:
        mid = (p0_min + p0_max) / 2
        integral, _ = quad(integrand, 0, mid)  # Adaptive integration
        if integral >= confidence:
            p0_max = mid
        else:
            p0_min = mid

    return p0_max

##################################################################################################