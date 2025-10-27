import numpy as np
import linmix
import matplotlib.pyplot as plt
import csv
import scipy.odr as odr
import sys, yaml, json

####################################################################################

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

input_file = config["paths"]["data"]

####################################################################################

def read_subband_fluxes(ID =None):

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

    # print everything
    if freqs is not None:
        print("Frequencies:", freqs)

    for ID, mid_MJD, fluxes, fluxes_unc, fluxes_uplims in data:
        print("ID:", ID)
        print("mid_MJD: ", mid_MJD)
        print("  fluxes:", fluxes)
        print("  fluxes_unc:", fluxes_unc)
        print("  fluxes_uplims:", fluxes_uplims)
        print()

    return freqs, data


    


def odr_fit(freqs, fluxes, fluxes_unc, normalise=True):

    # Get rid of nans
    mask = ~np.isnan(fluxes)
    freqs = freqs[mask]
    fluxes = fluxes[mask]
    fluxes_unc = fluxes_unc[mask]

    # Linear regression to a model 
    # log(F) = alpha * log(nu) + k

    if normalise:
        freq_med = np.median(freqs)
        x = np.log10(freqs/ freq_med)
        
        flux_med = np.median(fluxes)
        y = np.log10(fluxes/ flux_med) 

        #dy = 0.5* ( np.log10(fluxes/ flux_med + fluxes_unc/ flux_med ) - np.log10(fluxes/ flux_med  - fluxes_unc/ flux_med ) ) 
        #print(dy)

        # Conservative error estimate
        norm_flux = fluxes / flux_med
        norm_unc = fluxes_unc / flux_med
        log_flux = np.log10(norm_flux)
        log_upper = np.log10(norm_flux + norm_unc)
        log_lower = np.log10(norm_flux - norm_unc)
        #dy = np.maximum( np.log10(fluxes/ flux_med + fluxes_unc/ flux_med ) - np.log10(fluxes/ flux_med), np.log10(fluxes/ flux_med) - np.log10(fluxes/ flux_med  - fluxes_unc/ flux_med )  )
        dy = np.maximum(log_upper - log_flux, log_flux - log_lower)

    else: 

        x = np.log10(freqs)
        y = np.log10(fluxes)
        dy = np.maximum( np.log10(fluxes + fluxes_unc) - np.log10(fluxes), np.log10(fluxes) - np.log10(fluxes - fluxes_unc) ) 

        
    # Define the linear model for ODR
    def linear_func(beta, x):
        return beta[0] * x + beta[1]
    
    # Create a model object
    model = odr.Model(linear_func)
    
    # Create a data object with errors
    data = odr.RealData(x, y, sy=dy)
    
    # Set up the ODR with an initial guess
    odr_instance = odr.ODR(data, model, beta0=[1.0, 0.0])
    
    # Run the regression
    output = odr_instance.run()
    
    # Get the fitted parameters
    slope, intercept = output.beta
    slope_err, intercept_err = output.sd_beta
    print(f"Fitted parameters:")
    print(f"  Slope = {slope:.3f} ± {slope_err:.3f}")
    print(f"  Intercept = {intercept:.3f} ± {intercept_err:.3f}")
    
    
    # Plot the results on the scale on which it was fitted 
    plt.figure(figsize=(15,8))
    plt.errorbar(x, y, yerr=dy,  fmt='.', ms=2, mec='blue', mfc='blue', capsize=0.5, ecolor="black", elinewidth=0.4)
    plt.plot(x, slope * x + intercept, color='blue', label=f"fit (α = {slope:.2f} ± {slope_err:.2f})")
    if normalise: 
        plt.xlabel("Log (frequency / f_med)")
        plt.ylabel("Log (flux density / F_med)")
    else: 
        plt.xlabel("Log (frequency)")
        plt.ylabel("Log (flux density)")
        
    plt.legend()
    plt.show()

    if normalise:
        # Back on normal scale
        x_plot = np.linspace(min(freqs), max(freqs), 20)
        F_fit = flux_med*(x_plot/ freq_med)**slope
        plt.figure(figsize=(15,8))
        plt.errorbar(freqs, fluxes, yerr=fluxes_unc, fmt='.', ms=2, mec='blue', mfc='blue', capsize=0.5, ecolor="black", elinewidth=0.4)
        plt.plot(x_plot, F_fit, color="blue")
        plt.xlabel("Frequency [GHz]")
        plt.ylabel("Flux density [Jy]")
        plt.show()
        




"""
Note, if wanted another naive way that doesn't account for upper limits:
from scipy.stats import linregress

# Linear fit: log(S) = alpha * log(nu) + const
slope, intercept, r_value, p_value, std_err = linregress(x, y)
alpha = slope

# Optional: plot
plt.plot(x, y, "o", label="data")
plt.plot(x, slope * x + intercept, label=f"fit (α={alpha:.2f})")
plt.xlabel("log₁₀(ν)")
plt.ylabel("log₁₀(S)")
plt.legend()
plt.show()

print(f"Spectral index α = {alpha:.4f} ± {std_err:.4f}")
"""



# linmix has an additional scatter term in the y direction
def linmix_fit(freqs, fluxes, fluxes_unc, fluxes_uplims, normalise =True):

    freqs= np.array(freqs)
    fluxes = np.array(fluxes)
    fluxes_unc = np.array(fluxes_unc)
    fluxes_uplims=np.array(fluxes_uplims)

    # Move the uplim fluxes to the fluxes array
    uplim_mask = ~np.isnan(fluxes_uplims)
    print(uplim_mask)
    fluxes[uplim_mask] = fluxes_uplims[uplim_mask]
    fluxes_unc[uplim_mask] = fluxes_uplims[uplim_mask] / 3
    delta = np.isnan(fluxes_uplims).astype(int)

    
    if sum(uplim_mask)>8: 
        print("Too many upper limits...")
        return np.nan, np.nan

    # Get rid of nans
    mask = ~np.isnan(fluxes)
    freqs = freqs[mask]
    fluxes = fluxes[mask]
    fluxes_unc = fluxes_unc[mask]
    fluxes_uplims = fluxes_uplims[mask]
    uplim_mask = uplim_mask[mask]
    delta = delta[mask]

    

    if normalise:
        freq_med = np.median(freqs)
        x = np.log10(freqs/ freq_med)
        
        flux_med = np.median(fluxes)
        y = np.log10(fluxes/ flux_med) 

        #dy = 0.5* ( np.log10(fluxes/ flux_med + fluxes_unc/ flux_med ) - np.log10(fluxes/ flux_med  - fluxes_unc/ flux_med ) ) 
        #print(dy)

        # Conservative error estimate
        norm_flux = fluxes / flux_med
        norm_unc = fluxes_unc / flux_med
        log_flux = np.log10(norm_flux)
        log_upper = np.log10(norm_flux + norm_unc)
        log_lower = np.log10(norm_flux - norm_unc)
        #dy = np.maximum( np.log10(fluxes/ flux_med + fluxes_unc/ flux_med ) - np.log10(fluxes/ flux_med), np.log10(fluxes/ flux_med) - np.log10(fluxes/ flux_med  - fluxes_unc/ flux_med )  )
        dy = np.maximum(log_upper - log_flux, log_flux - log_lower)

    else: 

        x = np.log10(freqs)
        y = np.log10(fluxes)
        dy = np.maximum( np.log10(fluxes + fluxes_unc) - np.log10(fluxes), np.log10(fluxes) - np.log10(fluxes - fluxes_unc) ) 


    # Run linmix
    lm = linmix.LinMix(x=x, y=y, xsig=None, ysig=dy, delta=delta, K=3, parallelize=False, seed=5)
    lm.run_mcmc(miniter=5000,maxiter=5000,silent=True)

    
    # Extract the fitted parameters
    alphas = []
    betas = []
    sigmas = []
    for i in range(len(lm.chain)):
        alphas.append(lm.chain[i]['alpha']) # alpha = y-intercept = c, i.e. log(Xi)
        betas.append(lm.chain[i]['beta']) # m, i.e. slope beta
        sigmas.append(lm.chain[i]['sigsqr']) # "spread" of data around best-fit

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

    print ('Alpha =', np.round(alpha_50,3), ' -'+str(np.round(alpha_50 - alpha_16,3)), '+'+str(np.round(alpha_84- alpha_50,3)) )
    print ('Beta =', np.round(beta_50,3), ' -'+str(np.round(beta_50-beta_16,3)), '+'+str(np.round(beta_84-beta_50,3)) )
    print ('Sigma =', np.round(sigma_50,3), ' -'+str(np.round(sigma_50-sigma_16,3)), '+'+str(np.round(sigma_84-sigma_50,3)) )
    print ()

    slope = beta_50
    intercept = alpha_50
    slope_err = np.maximum(beta_50-beta_16,beta_84-beta_50 )

    # Plot the results on the scale on which it was fitted 
    plt.figure(figsize=(15,8))
    plot, caps, bars = plt.errorbar(x, y, yerr=dy, fmt='o', ms=5, mec='blue', mfc='blue', uplims=uplim_mask, capsize=1, ecolor="black", elinewidth=0.4)
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')


    
    plt.plot(x, slope * x + intercept, color='blue', label=f"fit (α = {slope:.2f} ± {slope_err:.2f})")
    if normalise: 
        plt.xlabel("Log (frequency / f_med)")
        plt.ylabel("Log (flux density / F_med)")
    else: 
        plt.xlabel("Log (frequency)")
        plt.ylabel("Log (flux density)")
        
    plt.legend()
    plt.show()

    if normalise:
        # Back on normal scale
        x_plot = np.linspace(min(freqs), max(freqs), 20)
        F_fit = flux_med*(x_plot/ freq_med)**slope
        plt.figure(figsize=(15,8))
        plot, caps, bars = plt.errorbar(freqs, fluxes, yerr=fluxes_unc, fmt='o', ms=5, mec='blue', mfc='blue', uplims=uplim_mask, capsize=1, ecolor="black", elinewidth=0.4)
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



