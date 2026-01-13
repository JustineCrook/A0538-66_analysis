"""
PERIODOGRAM ANALYSIS:

** General notes:
- A periodogram is a graphical representation of the power spectral density of a signal, essentially showing the strength of different frequencies present in a time series data, allowing us to identify dominant periodic patterns within the data. 
- It's calculated by taking the squared magnitude of the Fourier transform of the signal at different frequencies, effectively highlighting which frequencies contribute most to the overall variation in the data. 
- Specifically, we use a Lomb-Scargle periodogram. See https://arxiv.org/abs/1703.09824 for further details.
- We make use of the lightkurve package. Example where this is used in other work: https://github.com/AnderssonAstro/MKT-J174641.0-321404-Paper-Figures/blob/main/TIC%20111898820-Mstar.ipynb
 

** Note on the Nyquist rate:
- To accurately detect a signal of period P, our data must be sampled at least twice per cycle; i.e., the sampling interval Δt should be: Δt≤ P/2. 
- Equivalently, the Nyquist frequncy is: f = 1/(2Δt), where f is the highest frequency that can be reliably detected. 
- For our ATLAS data, we have sampling about every 3 days. So the Nyquist frequency and period are: f = 1/6, and P = 6 days. Since our expected period is longer than the Nyquist period, the data is well-sampled for this signal. 


** Error on the period:
- Once we have created the periodogram, we need to estimate the error on the period P.
- Note that the error on period MUST be greater than Nyquist limit.

- The full width at half maximum (FWHM) of the peak in the power spectrum gives a measure of the uncertainty in frequency f. 
- The relationship between period P and frequency f is P=1/f. Thus, propagating uncertainties:
u(P) = P^2 u(f)
where u(P) is the uncertainty in the period, P=1/f is the best-estimate period, and u(f) is the uncertainty in frequency which is often taken as the FWHM of the peak in the periodogram.

This is the same as:
u(P) = P u(f) / f


** Useful links:
- Normalisation: https://lightkurve.github.io/lightkurve/reference/api/lightkurve.LightCurve.normalize.html
- to_periodogram converts the light curve to a Periodogram power spectrum object: https://lightkurve.github.io/lightkurve/reference/api/lightkurve.LightCurve.to_periodogram.html

"""

##################################################################################################
## Imports 

import lightkurve as lk
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from astropy import units as u
import sys, yaml, json


##################################################################################################
## Get the required parameters

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   
output_file = config["paths"]["figures"]


##################################################################################################

def rebin(arr, new_shape):
    """
    Downsamples a 2D array to a smaller shape by averaging equally sized blocks of the original array.
    """
    shape = (new_shape[0], arr.shape[0] // new_shape[0], new_shape[1], arr.shape[1] // new_shape[1])
    return arr.reshape(shape).mean(-1).mean(1)



def rebinned_data_plotting(time, flux):

    # Cadence for ATLAS is 2-3 days. So binfrac = 2 is roughly 6 days
    binfac = 2
    
    fig, ax = plt.subplots(figsize=(8,4))

    m       = np.median(flux)    
    flux    = 1e2 * ((flux / m) - 1)     # normalise to 0 
    N       = len(time)
    
    n       = int(np.floor(N/binfac)*binfac)    # bin the data 
    X       = np.zeros((2,n))
    X[0,:]  = time[:n]
    X[1,:]  = flux[:n]
    Xb      = rebin(X, (2,int(n/binfac)))
    time1    = Xb[0]
    flux1    = Xb[1]
    
    
    plt.plot(time, flux, color = 'purple', ms = 3, marker = '.', lw = 0, label = 'original')
    plt.plot(time1, flux1, color = cm.inferno(0.9), ms = 3, marker = '.', lw = 0, label = '~6 days')
    plt.legend(fontsize = 13)
    plt.xlabel("Time (MJD)", fontsize = 13)
    plt.ylabel("Normalised Flux", fontsize = 13)
    lgnd = plt.legend(markerscale=6)
    plt.grid(True)
    plt.show()


    
def periodogram_analysis(time, flux, unit='percent'):
    """
    Function to run the periodogram analysis. 
    """

    ## Get the periodogram
    lc = lk.lightcurve.LightCurve(time = time, flux = flux)
    if unit=='percent': pg = lc.normalize(unit='percent').to_periodogram() 
    else: pg = lc.normalize(unit='ppm').to_periodogram()

    ## Get the results
    f_max = pg.frequency_at_max_power  # Frequency of peak power
    P_max = pg.period_at_max_power  # Period at peak power
    p_max = pg.max_power # Peak power

    ## Print results
    print("Frequency of peak power: ", f_max)
    # Multiply f_max by *u.day to get rid of the unit
    # Period in days is 
    print(f"Period of peak power: {1/f_max*u.day} d = {P_max}")
    print("Peak power: ", p_max)

    print()
    print("Time resolution: ", lc.time[1] - lc.time[0])  # Check time resolution
    print(f"Minimimum frequency: {pg.frequency.min()}; maximum frequency: {pg.frequency.max()}")  # Check the frequency range


    ## Plot the results around the peak frequency
    
    # Select data around the peak 
    mask = (pg.frequency > f_max * 0.985) & (pg.frequency < f_max * 1.015)
    f_fit = pg.frequency[mask].value
    p_fit = pg.power[mask].value
    frequency = f_fit
    power = p_fit

    # Half power point:
    half_max_power = p_max.value / 2
    print("Half the maximum power: ", half_max_power)

    plt.figure(figsize=(10, 5))
    plt.scatter(frequency, power, label="Data", color="black", s=10)
    plt.axhline(half_max_power, linestyle="dashed", color="red", label="Half Max Power")  
    plt.xlabel("Frequency")
    plt.ylabel("Power")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)  # Added finer grid lines
    plt.minorticks_on()  
    plt.title("Periodogram")
    plt.show()


    ## GET THE ERROR ON THE PERIOD

    # Define a Gaussian function
    def gaussian(f, A, f0, sigma):
        return A * np.exp(-0.5 * ((f - f0) / sigma) ** 2)
    
    # Initial parameter guess: [amplitude, peak frequency, standard deviation]
    p0 = [np.max(p_fit), f_max.value, (f_fit[-1] - f_fit[0]) / 5]
    
    # Fit Gaussian to the peak
    popt_gauss, _ = curve_fit(gaussian, f_fit, p_fit, p0=p0)
    A_g, mu_g, sigma_g = popt_gauss
    
    # Compute FWHM
    fwhm = 2.355 * sigma_g
    
    # Compute period uncertainty
    # u(P) = P^2 u(f)
    errP = P_max.value**2 * fwhm
    
    # Print results
    print(f"Best-fit frequency: {mu_g:.5f}")
    print(f"Estimated FWHM: {fwhm:.5f}")
    print(f"Period: {P_max:.5f} days ± {errP:.5f} days")
    print(f"Period using fit results: {1/mu_g:.5f} days ± {errP:.5f} days")

    # Generate fits
    gaussian_fit = gaussian(frequency, *popt_gauss)
    
    # Compute residuals
    residuals_gauss = power - gaussian_fit
    
    # Plot periodogram with fits
    plt.figure(figsize=(10, 5))
    plt.scatter(frequency, power, label="Data", color="black", s=10)
    plt.plot(frequency, gaussian_fit, label="Gaussian Fit", linestyle="dashed", color="blue")
    plt.xlabel("Frequency")
    plt.ylabel("Power")
    plt.legend()
    plt.title("Periodogram with Gaussian fit")
    plt.show()
    
    # Plot residuals
    plt.figure(figsize=(10, 5))
    plt.scatter(frequency, residuals_gauss, label="Gaussian Residuals", color="blue", s=10)
    plt.axhline(0, color="black", linestyle="dashed")
    plt.xlabel("Frequency")
    plt.ylabel("Residuals")
    plt.legend()
    plt.title("Residuals of Gaussian fit")
    plt.show()


    ## PLOT THE FINAL PERIODOGRAM
    
    fig, axpg = plt.subplots(figsize=(8,4))
    axpg.text(f_max.value+5,p_max.value*0.5,s = '  P={:.4f} ± {:.4f}'.format(P_max.value, errP), fontsize=20)
    pg.plot(ax=axpg, color='purple')

    # With inset
    fig, axpg = plt.subplots(figsize=(8,4))
    axpg.text(f_max.value+0.5,p_max.value*0.85,s = '  P={:.4f} ± {:.4f} d'.format(P_max.value, errP), fontsize=14)
    pg.plot(ax=axpg, color='navy')
    #axpg.set_title('L-S Periodogram', fontsize=15)
    axpg.set_xlabel(r'Frequency [$\frac{1}{\text{d}}$]', fontsize=12)  
    if unit=='percent': axpg.set_ylabel('Power [%]',fontsize=12) 
    else: axpg.set_ylabel('Power [ppm]',fontsize=12) 
    #axpg.plot([f_zoom_start, f_zoom_start], [0, p_max_value], color="red", linestyle="--", linewidth=2)
    #axpg.plot([f_zoom_end, f_zoom_end], [0, p_max_value], color="red", linestyle="--", linewidth=2)
    axpg_inset = axpg.inset_axes([0.56, 0.55, .4, .4])
    axpg_inset.scatter(1/f_fit, p_fit, color="navy", s=10)
    #axpg_inset.text(f_max.value+5,p_max.value*0.5,s = 'P={:.4f} ± {:.4f}'.format(P_max.value, errP), fontsize=11)
    axpg_inset.set_xlabel(r'Period [$\text{d}$]', fontsize=8)
    if unit=='percent': axpg_inset.set_ylabel('Power [%]', fontsize=8)
    else: axpg_inset.set_ylabel('Power [ppm]', fontsize=8)
    axpg_inset.tick_params(axis='both', labelsize=8)

    plt.tight_layout()
    plt.savefig(output_file+"ATLAS_periodogram.png", dpi=300)
    plt.show()



def periodogram_error_alt(upper_bound, lower_bound, f_max, P_max):
    """
    Alternative way to calculate the error/uncertainty for the periodogram analysis. 

    Parameters:
    - upper_bound and lower_bound are the frequencies at which the power drops to half the peak value.
    - f_max and P_max are the peak frequency and period. 
    """

    ## ERROR ON PERIOD -- METHOD 1
    print("Error method alternative")

    # Get the full width at half maximum (FWHM) bounds of the peak in the periodogram
    errP = P_max*((upper_bound - lower_bound)/f_max)
    print(errP)
    
    # Equivalent to:
    fwhm = upper_bound - lower_bound 
    errP = P_max**2 * fwhm
    print(errP)


##################################################################################################

    


    
    
    
    




















