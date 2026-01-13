"""
Code to fit the results for the flux densities as a function of frequency (i.e. sub-band flux densities) to extract spectral indices. 
We assume a power law model for the flux density as a function of frequency. 
"""

####################################################################################
## IMPORTS

import numpy as np
import linmix
import matplotlib.pyplot as plt
import csv
import scipy.odr as odr
import sys, yaml, json

####################################################################################
## GET THE REQUIRED PARAMETERS

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

input_file = config["paths"]["data"]

####################################################################################


def read_subband_fluxes(ID =None):
    """
    Read the results for the flux densities as a function of frequency.
    """

    if ID==None: input = input_file +"meerkat_subband_flux_densities.txt"
    else: input= input_file+f"meerkat_subband_flux_densities_{ID}.txt"

    
    data = []
    freqs = None

    with open(input, "r", newline="") as f:
        reader = csv.reader(f)

        for row in reader:
            if not row:  # skip empty rows
                continue

            if row[0].startswith("Frequencies"):
                freqs = np.array([float(x) for x in row[1].split(",")])
                continue

            if row[0].startswith("ID"):
                continue

            ID = row[0]
            mid_MJD = row[1]
            fluxes = np.array([float(x) for x in row[2].split(",")])
            fluxes_unc = np.array([float(x) for x in row[3].split(",")])
            fluxes_uplims = np.array([float(x) for x in row[4].split(",")])

            data.append((ID, mid_MJD, fluxes, fluxes_unc, fluxes_uplims))

    ## Print everything
    if freqs is not None:
        print("Frequencies:", freqs)

    for ID, mid_MJD, fluxes, fluxes_unc, fluxes_uplims in data:
        print("ID:", ID)
        print("mid_MJD: ", mid_MJD)
        print("fluxes:", fluxes)
        print("fluxes_unc:", fluxes_unc)
        print("fluxes_uplims:", fluxes_uplims)
        print()

    return freqs, data


####################################################################################    


def linmix_fit(freqs, fluxes, fluxes_unc, fluxes_uplims, normalise =True, xsig=False):
    """
    Fit the flux density as a function of frequency using the linmix package.
    IMPORTANT: linmix has an additional scatter term in the y direction. 

    If normalise=True, I normalise the flux densities and frequencies before conducting the fit. 
    This gives quite identical results compared to when I do not normalise. 
    y = k x^alpha
    y/y0 = x0^alpha k/y0 (x/x0)^alpha
    log10(y/y0) = alpha*log10(x0) + log10(k/y0) + alpha*log10(x/x0), where the first two terms are the intercept in this case

    If xsig = True, conduct the fit with uncertainties on the x values (i.e. frequencies) too.
    This has a negligible impact on the results.
    """

    ## Process the data
    # Convert to nunpy arrays
    freqs= np.array(freqs)
    fluxes = np.array(fluxes)
    fluxes_unc = np.array(fluxes_unc)
    fluxes_uplims=np.array(fluxes_uplims)
    # For upper limits: Move the uplim fluxes to the fluxes array, and let the corresponding element in the array 'delta' be 0 (i.e., False). 
    uplim_mask = ~np.isnan(fluxes_uplims) # True when fluxes_uplims is not NaN
    fluxes[uplim_mask] = fluxes_uplims[uplim_mask]
    fluxes_unc[uplim_mask] = fluxes_uplims[uplim_mask] / 3
    delta = np.isnan(fluxes_uplims).astype(int) # 1 when fluxes_uplims is NaN, and 0 otherwise 

    ## Do not conduct the fitting if more than half of the sub-band flux densities are upper limits
    if sum(uplim_mask)>8: 
        print("Too many upper limits...")
        return np.nan, np.nan

    ## Get rid of NaNs
    mask = ~np.isnan(fluxes)
    freqs = freqs[mask]
    fluxes = fluxes[mask]
    fluxes_unc = fluxes_unc[mask]
    fluxes_uplims = fluxes_uplims[mask]
    uplim_mask = uplim_mask[mask]
    delta = delta[mask]

    ## Calculate delta_frequency
    freqs_unc = 0.5*(freqs[1]-freqs[0]) * np.ones(len(freqs))
    
    
    if normalise: # normalise the data

        freq_med = np.median(freqs)
        norm_freqs = freqs / freq_med
        norm_unc = freqs_unc / freq_med
        x = np.log10(norm_freqs)
        
        flux_med = np.median(fluxes)
        norm_flux = fluxes / flux_med
        norm_unc = fluxes_unc / flux_med
        y = np.log10(norm_flux) 

        # Conservative error estimate -- take the maximum of the upper and lower uncertainty
        log_flux = y
        log_upper = np.log10(norm_flux + norm_unc)
        log_lower = np.log10(norm_flux - norm_unc)
        dy = np.maximum(log_upper - log_flux, log_flux - log_lower)
        # Alternative error estimate:
        # dy = 0.5* ( np.log10(fluxes/ flux_med + fluxes_unc/ flux_med ) - np.log10(fluxes/ flux_med  - fluxes_unc/ flux_med ) ) 
        # print(dy)

        if xsig: # get uncertainties on the frequencies too
            log_freqs = x
            log_upper = np.log10(norm_freqs + norm_unc)
            log_lower = np.log10(norm_freqs - norm_unc)
            dx = np.maximum(log_upper - log_flux, log_flux - log_lower)   
        else: # use no uncertainties on the frequencies
            dx = None
    
    else: # no normalisation
        x = np.log10(freqs)
        y = np.log10(fluxes)
        dy = np.maximum( np.log10(fluxes + fluxes_unc) - np.log10(fluxes), np.log10(fluxes) - np.log10(fluxes - fluxes_unc) ) 
        if xsig: dx = np.maximum( np.log10(freqs + freqs_unc) - np.log10(freqs), np.log10(freqs) - np.log10(freqs - freqs_unc) ) 
        else: dx = None 


    ## Run linmix
    lm = linmix.LinMix(x=x, y=y, xsig=dx, ysig=dy, delta=delta, K=3, parallelize=False, seed=5)
    lm.run_mcmc(miniter=5000,maxiter=5000,silent=True)

    
    ## Extract the fitted parameters
    alphas = []
    betas = []
    sigmas = []
    for i in range(len(lm.chain)):
        alphas.append(lm.chain[i]['alpha']) # alpha = y-intercept = c, i.e. log(Xi)
        betas.append(lm.chain[i]['beta']) # m, i.e. slope beta
        sigmas.append(np.sqrt(lm.chain[i]['sigsqr'])) # "spread" of data around best-fit

    alpha_16 = np.percentile(alphas,16)
    alpha_50 = np.percentile(alphas,50) # median
    alpha_84 = np.percentile(alphas,84)
    alpha_mean = np.mean(alphas)
    beta_10 = np.percentile(betas,10)
    beta_16 = np.percentile(betas,16)
    beta_50 = np.percentile(betas,50)
    beta_84 = np.percentile(betas,84)
    beta_mean = np.mean(betas)
    sigma_16 = np.percentile(sigmas,16)
    sigma_50 = np.percentile(sigmas,50)
    sigma_84 = np.percentile(sigmas,84)
    sigma_mean = np.mean(sigmas)

    print ('Intercept =', np.round(alpha_50,3), ' -'+str(np.round(alpha_50 - alpha_16,3)), '+'+str(np.round(alpha_84- alpha_50,3)) )
    print ('Slope =', np.round(beta_50,3), ' -'+str(np.round(beta_50-beta_16,3)), '+'+str(np.round(beta_84-beta_50,3)) )
    print ('Sigma =', np.round(sigma_50,3), ' -'+str(np.round(sigma_50-sigma_16,3)), '+'+str(np.round(sigma_84-sigma_50,3)) )
    print ()

    slope = beta_50
    intercept = alpha_50
    slope_err = np.maximum(beta_50-beta_16,beta_84-beta_50 )

    ## Set up the results plot
    plt.figure(figsize=(15,8))

    # Plot the data that was fit
    plot, caps, bars = plt.errorbar(x, y, yerr=dy, xerr=dx, fmt='o', ms=5, mec='blue', mfc='blue', uplims=uplim_mask, capsize=1, ecolor="black", elinewidth=0.4)
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')

    # Plot the results
    plt.plot(x, slope * x + intercept, color='blue', label=f"fit (α = {slope:.2f} ± {slope_err:.2f})")
    if normalise: 
        plt.xlabel("Log (frequency / f_med)")
        plt.ylabel("Log (flux density / F_med)")
    else: 
        plt.xlabel("Log (frequency)")
        plt.ylabel("Log (flux density)")
    plt.legend()
    plt.show()

    
    if normalise: # Plot back on the original scale
    

        x_plot = np.linspace(min(freqs), max(freqs), 20)
        F_fit = flux_med*(x_plot/ freq_med)**slope * 10**intercept
        
        plt.figure(figsize=(15,8))
        plot, caps, bars = plt.errorbar(freqs, fluxes, yerr=fluxes_unc, xerr=freqs_unc, fmt='o', ms=5, mec='blue', mfc='blue', uplims=uplim_mask, capsize=1, ecolor="black", elinewidth=0.4)
        for cap in caps:
            cap.set_color('black')      # Set cap color
            cap.set_markeredgewidth(0.2)  # Set edge width
            cap.set_markersize(7) 
        for bar in bars:
            bar.set_color('black')
        plt.plot(x_plot, F_fit, color="blue")
        plt.xlabel("Frequency [GHz]")
        plt.ylabel("Flux density [Jy]")
        plt.show()


    return slope, slope_err



####################################################################################