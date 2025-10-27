import numpy as np
np.set_printoptions(threshold=np.inf)
import pandas as pd
import matplotlib.pyplot as plt
from astropy import units as u
from astropy.time import Time
from matplotlib import cm
import astropy.io.fits as pf
import matplotlib.dates as mdates
import matplotlib as mpl
import matplotlib.lines as mlines
import sys, yaml, json

from read_results import *

##################################################################################################

## PLOT FORMATTING
plt.rcParams['axes.formatter.useoffset'] = False  # Disable offset mode
plt.rcParams['axes.formatter.use_locale'] = False  # Locale settings can also influence formatting, but this line is optional.
plt.rcParams['axes.formatter.limits'] = (-5, 5)   # Range outside which scientific notation is used; set high to avoid sci-notation.
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams['font.size'] = 14
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['ytick.right'] = True
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['ytick.minor.visible'] = True
mpl.rcParams['ytick.labelsize'] = 'small'
mpl.rcParams['ytick.major.width'] = 1
mpl.rcParams['ytick.minor.width'] = 1
mpl.rcParams['ytick.major.size'] = 6.0
mpl.rcParams['ytick.minor.size'] = 3.0
mpl.rcParams['xtick.top'] = True
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['xtick.labelsize'] = 'small'
mpl.rcParams['xtick.minor.visible'] = True
mpl.rcParams['xtick.major.width'] = 1
mpl.rcParams['xtick.minor.width'] = 1
mpl.rcParams['xtick.major.size'] = 6.0
mpl.rcParams['xtick.minor.size'] = 3.0
mpl.rcParams['axes.linewidth'] = 1.5



##################################################################################################

## GET THE REQUIRED PARAMETERS

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

source_name = config["properties"]["name"]
input_file = config["paths"]["data"]
output_file = config["paths"]["figures"]

P =  config["orb_params"]["P"]
T0 =  config["orb_params"]["T0_mjd"]


filter_colors_atl = { "o": "navy", "c": "darkorange",}
filter_wavelength_atl = { "o": 690, "c": 535 ,} # nm
filter_colors_ml = {"i": "teal", "q": "darkorange", "u": "navy", }
filter_wavelength_ml =  {"i": 765, "q": 580, "u": 380 } # nm


##################################################################################################

# HELPER FUNCTIONS

def mjd2plot(mjd):
    '''Convert from mjd to matplotlib plot'''
    return Time(mjd, format="mjd", scale='utc').plot_date

def plot2mjd(t):
    '''Convert from matplotlib plot date to mjd'''
    return Time(t, format="plot_date", scale='utc').mjd


def FormatAxis(ax, start_mjd, end_mjd, interval = 60):
    '''Function for putting UTC on top of axis'''

    ax[0].set_xlabel('Observing Date (UTC)', fontfamily='serif')    
    ax[0].xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax[0].set_xlim(Time(start_mjd, format='mjd').datetime, Time(end_mjd, format='mjd').datetime)
    ax[0].xaxis.set_label_position('top') 
    xformatter = mdates.DateFormatter('%Y-%m-%d')
    plt.gcf().axes[0].xaxis.set_major_formatter(xformatter) #ax[0].xaxis.set_major_formatter(xformatter)
    ax[0].tick_params(axis='x', which='major',rotation=10,labeltop=True, labelbottom=False)

    # Format secondary x-axis
    mjd_ax = ax[-1].secondary_xaxis('bottom', functions=(plot2mjd, mjd2plot))
    mjd_ax.set_xlabel('Observing Date (MJD)', fontfamily='serif')  
    mjd_ax.minorticks_off()
    mjd_ax.tick_params(which='major', direction='in', length = 0.0, width = 0.0)
    

    ax[-1].tick_params(axis='x', labelbottom=False)  # Hide UTC labels on bottom axis

    # Extract the labels
    mjd_ticks = []
    labels = ax[0].get_xticklabels(which='major')
    for lab in labels:
        mjd_ticks.append(lab.get_text() + 'T00:00:00')

    # Line up MJD and Datetime labels 
    mjd_ticks = (Time(mjd_ticks, format='isot').mjd).astype(int)
    mjd_ax.set_xticks(mjd_ticks, labels = mjd_ticks)

    plt.draw()


def plot_errorbar(ax, t, y, yunc_l, y_unc_u, y_uplim_bool=None, label=""):

    if y_uplim_bool is None: y_uplim_bool = np.zeros(len(t), dtype=bool)
    
    plot, caps, bars = ax.errorbar(mjd2plot(t),y, yerr= [yunc_l, y_unc_u],fmt="o", ms =5,capsize=1, elinewidth=0.4, color="navy", label = label, uplims=y_uplim_bool )
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')
    

    

##################################################################################################

# GENERAL FUNCTION FOR PLOTTING TIME-SERIES DATA

# Flux is in units of mJy
def plot_lightcurve(mjds, flux, flux_unc_l, flux_unc_u, uplim_bool=None, log=False, label ="", yaxis_label = r"S$_\nu$ [mJy]", file_name="test"):

    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)
    interval = int((t1-t0)/5)

    if uplim_bool is None: uplim_bool = np.zeros(len(mjds), dtype=bool)

    fig, ax = plt.subplots(figsize=(9, 4))
    plot_errorbar(ax, mjds, flux, flux_unc_l, flux_unc_u, uplim_bool, label)
    plt.xlabel("MJD", fontsize=12)
    plt.ylabel(yaxis_label, fontsize=12)
    FormatAxis([ax], start_mjd = t0-5, end_mjd = t1+5, interval = interval)
    plt.tight_layout()
    plt.legend(fontsize=10)
    if log: plt.yscale('log')
    plt.savefig(f"{output_file}{file_name}.png", dpi=300)
    plt.show()



##################################################################################################

# PLOTTING MEERKAT DATA

def plot_mkt_data():

    # Load and process the flux densities
    mjds, flux, flux_unc, uplims_bool = get_meerkat_data(QL=False)
    if uplims_bool.size==0: uplims_bool = np.zeros(len(time), dtype=bool)
    # Convert to mJy
    flux = flux*1e3
    flux_err_l = flux_unc*1e3
    flux_err_u = flux_unc*1e3

    # Load and process the spectral indexes
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()

    ## Set the range
    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)
    ## Generate lines for the periastron passage 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    t_lines = np.arange(first_t, t1, P)

    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'hspace': 0})

    # Plot the flux density
    plot_errorbar(ax1, mjds, flux, flux_err_l, flux_err_u, uplims_bool, label="1.28 GHz")
    ax1.set_ylabel(r"S$_\nu$ [mJy]")
    ax1.set_yscale('log')
    ax1.set_ylim([3e-2, 9.1e1])
    ax1.legend()
    
    # Plot the spectral index
    plot_errorbar(ax2, mjds_spec, spec_ind, spec_ind_unc, spec_ind_unc, label="In-band spectral index")
    ax2.set_ylabel(r"$\alpha$")
    ax2.axhline(0, color="k", linestyle="--")
    ax2.legend()
    
    for ax in [ax1, ax2]:
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], color='grey', linestyle='--', alpha=0.2, lw=1)
    
    
    leg1 = ax1.legend(loc="upper right")
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Periastron passage")
    leg2 = ax1.legend(handles=[periastron_line], loc="upper left")
    ax1.add_artist(leg1)
    
    ax = (ax1, ax2)
    FormatAxis(ax, start_mjd = np.min(mjds)-5, end_mjd = np.max(mjds)+5, interval = 50)
    
    fig.tight_layout()
    plt.savefig(output_file+"MeerKAT_results.png", dpi=300)
    plt.show()





##################################################################################################


def plot_optical_data(limit_range=False, start_t=60710):

    ## GET DATA
    
    # ATLAS data
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = get_atlas_data()
    
    # MeerLICHT data
    mjds_ml, flux_ml, flux_unc_ml, filters_ml = get_meerlicht_data()
    
    
    ## Set the range
    mjds = np.concatenate([mjds_atl, mjds_ml])
    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)
    if limit_range:
        t0= start_t
        t1 = np.nanmax(mjds)

    ## Generate lines for the periastron passage 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    print(first_t)
    print(t1)
    t_lines = np.arange(first_t, t1, P)
    
    
    # Create figure and subplots with shared x-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'hspace': 0.00})


    #########
    
    # First subplot -- ATLAS optical data
    for f in filter_colors_atl:
        mask = filters_atl == f
        ax1.errorbar(Time(mjds_atl[mask], format='mjd').datetime, flux_atl[mask]*1e3, yerr=flux_unc_atl[mask]*1e3,  color=filter_colors_atl[f], label=f"ATLAS filter {f} ({filter_wavelength_atl[f]} nm)", fmt='o', ms=5, capsize=1, ecolor="black", elinewidth=0.4)
    
    ax1.set_ylabel("Flux Density (mJy)")
    ax1.legend(loc="best")
    
    #########
    
    # Second subplot -- MeerLICHT optical data
    for f in filter_colors_ml:
        mask = filters_ml == f
        ax2.errorbar(Time(mjds_ml[mask], format='mjd').datetime, flux_ml[mask]*1e3, yerr=flux_unc_ml[mask]*1e3,  color=filter_colors_ml[f], label=f"MeerLICHT filter {f} ({filter_wavelength_ml[f]} nm)", fmt='o', ms=5, capsize=1, ecolor="black", elinewidth=0.4)
    
    ax2.set_ylabel("Flux Density (mJy)")
    ax2.legend(loc="best")
 

    ########

    # Plot lines for the periastron passages
    
    for ax in [ax1, ax2]:
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], color='grey', linestyle='--', alpha=0.2, lw=1)


    leg1 = ax1.legend(loc="upper right")
    # second legend (just for periastron lines)
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Periastron passage")
    leg2 = ax1.legend(handles=[periastron_line], loc="upper left")
    ax1.add_artist(leg1)


    
    interval = int((t1-t0)/10)
    ax = (ax1, ax2)
    FormatAxis(ax, start_mjd = t0-5, end_mjd = t1+5, interval = interval)
    fig.tight_layout()
    plt.savefig(output_file+"optical_data.png", dpi=300)
    plt.show()




##################################################################################################

def plot_all_data(limit_range=False, start_t=60710, savefig=False):

    ## GET DATA

    # MeerKAT radio data
    mjds_pol, flux_pol, flux_unc_pol, uplims_bool_pol = get_meerkat_data(QL=False)
    mjds_ql, flux_ql, flux_unc_ql, uplims_bool_ql = get_meerkat_data(QL=True)
    
    # ATLAS data
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = get_atlas_data()
    
    # MeerLICHT data
    mjds_ml, flux_ml, flux_unc_ml, filters_ml = get_meerlicht_data()
    
    # Swift XRT data
    mjds_swift, counts_swift, counts_swift_er_u, counts_swift_er_l, uplims_swift= read_swift_xrt_data() 

    
    ## Set the range
    mjds = np.concatenate([mjds_ql, mjds_atl, mjds_ml, mjds_swift])
    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)
    if limit_range:
        t0= start_t
        t1 = np.nanmax(mjds)

    ## Generate lines for the periastron passage 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    print(first_t)
    print(t1)
    t_lines = np.arange(first_t, t1, P)
    
    
    # Create figure and subplots with shared x-axis
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 16), sharex=True, gridspec_kw={'hspace': 0.00})


    #########
    
    # First subplot -- ATLAS optical data
    for f in filter_colors_atl:
        mask = filters_atl == f
        
        plot, caps, bars = ax1.errorbar(Time(mjds_atl[mask], format="mjd").datetime, flux_atl[mask]*1e3, yerr=flux_unc_atl[mask]*1e3, fmt='o', ms=5, mec=filter_colors_atl[f], mfc=filter_colors_atl[f], capsize=1, ecolor="black", elinewidth=0.4, label=f"ATLAS filter {f} ({filter_wavelength_atl[f]} nm)")
        for cap in caps:
            cap.set_color('black')      # Set cap color
            cap.set_markeredgewidth(0.2)  # Set edge width
            cap.set_markersize(7) 
        for bar in bars:
            bar.set_color('black')
        
    ax1.set_ylabel("Flux Density (mJy)")
    ax1.legend(loc="best")
    
    #########
    
    # Second subplot -- MeerLICHT optical data
    for f in filter_colors_ml:
        mask = filters_ml == f
        
        plot, caps, bars = ax2.errorbar(Time(mjds_ml[mask], format='mjd').datetime, flux_ml[mask]*1e3, yerr=flux_unc_ml[mask]*1e3,  color=filter_colors_ml[f], label=f"MeerLICHT filter {f} ({filter_wavelength_ml[f]} nm)", fmt='o', ms=5, capsize=1, ecolor="black", elinewidth=0.4)
        for cap in caps:
            cap.set_color('black')      # Set cap color
            cap.set_markeredgewidth(0.2)  # Set edge width
            cap.set_markersize(7) 
        for bar in bars:
            bar.set_color('black')
    
    ax2.set_ylabel("Flux Density (mJy)")
    ax2.legend(loc="best")
 

    
    #########
    
    # Third subplot (MeerKAT Radio Data)

    plot, caps, bars = ax3.errorbar(Time(mjds_pol, format="mjd").datetime, flux_pol*1e3, yerr=flux_unc_pol*1e3, fmt='o', ms=5, mec='navy', mfc='navy', uplims=uplims_bool_pol, capsize=1, ecolor="black", elinewidth=0.4, label = "MeerKAT 1.28 GHz")
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')
    ax3.set_ylabel("Flux Density (mJy)")
    ax3.legend(loc="best")


     #########
    
    # Fourth subplot (Swift XRT data)
    plot, caps, bars = ax4.errorbar(Time(mjds_swift, format="mjd").datetime, counts_swift, yerr=[counts_swift_er_l, counts_swift_er_u], fmt='o', ms=5, mec='navy', mfc='navy', uplims=uplims_swift, capsize=1, ecolor="black", elinewidth=0.4, label = "Swift XRT 0.5-10 keV")
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')
    ax4.set_ylabel("Count Rate ($s^{-1}$)")
    ax4.legend(loc="best")


    ########

    # Plot lines for the periastron passages
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], color='grey', linestyle='--', alpha=0.2, lw=1)


    leg1 = ax1.legend(loc="upper right")
    # second legend (just for periastron lines)
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Periastron passage")
    leg2 = ax1.legend(handles=[periastron_line], loc="upper left")
    ax1.add_artist(leg1)


    interval = int((t1-t0)/10)
    ax = (ax1, ax2, ax3, ax4)
    dt = interval/5
    FormatAxis(ax, start_mjd = t0-dt, end_mjd = t1+dt, interval = interval)
    plt.tight_layout()
    if savefig: plt.savefig(output_file+"all_data.png", dpi=300)
    plt.show()




##################################################################################################

## PHASE FOLDING

"""
- Phase-fold the data following the ephemeris of this paper: https://ui.adsabs.harvard.edu/abs/2022A%26A...661A..22D/abstract
- See if it makes a nice 'composite' flare at a phase of 0 (periastron)
- Phase folding should just constitute taking their known T0 and P and calculating phi = (T0 + t) % P for all MJDs we have.
"""

def phase_folding(time, flux, flux_err_u, flux_err_l, label="1.28 GHz", uplims_bool=np.array([]), name="meerkat"):

    phi = ((time - T0) % P) / P
    #print(phi)

    if uplims_bool.size==0: uplims_bool = np.zeros(len(time), dtype=bool)

    # Convert to mJy
    flux = flux*1e3
    flux_err_l = flux_err_l*1e3
    flux_err_u = flux_err_u*1e3
    

    ## Plotting data once
    plt.figure(figsize=(9,4))
    plot, caps, bars = plt.errorbar(phi, flux, yerr=[flux_err_l, flux_err_u], uplims=uplims_bool, fmt='o', ms=5, mec='navy', mfc='navy', capsize=1, ecolor="black", elinewidth=0.4, label = label)
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(7) 
    for bar in bars:
        bar.set_color('black')
    plt.xlabel("Orbital phase (0 = periastron)", fontsize=12)
    plt.yscale("log")
    plt.ylabel(r"S$_\nu$ [mJy]", fontsize=12)
    plt.legend(fontsize=10)
    plt.xlim([-0.01, 1.0])
    plt.tight_layout()
    plt.show()


    ## Plotting data twice
    x = np.append(phi, phi+1)
    y = np.append(flux, flux)
    y_err_l = np.append(flux_err_l,flux_err_l)
    y_err_u = np.append(flux_err_u,flux_err_u)
    y_uplims = np.append(uplims_bool,uplims_bool)
    
    plt.figure(figsize=(9,4))
    plot, caps, bars = plt.errorbar(x, y, yerr=[y_err_l, y_err_u], uplims=y_uplims,  fmt='o', ms=5, mec='navy', mfc='navy', capsize=1, ecolor="black", elinewidth=0.4, label = label)
    plt.xlabel(r"Orbital phase (0 $\equiv$ 1 $\equiv$ 2 $\equiv$ periastron)", fontsize=12)
    plt.yscale("log")
    plt.ylabel(r"S$_\nu$ [mJy]", fontsize=12)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_file+"MeerKAT_phase_folded.png", dpi=300)
    plt.show()



    ## Plotting data as in Ducci+2025 — centered phase (-0.5 to 0.5; 0 = periastron)
    # Map phases from [0,1) to (-0.5, 0.5]; note phi=0.5 -> -0.5 to avoid duplication
    phi_centered = ((phi + 0.5) % 1.0) - 0.5
    #print(phi_centered)
    
    plt.figure(figsize=(9,4))
    plot, caps, bars = plt.errorbar(
        phi_centered, flux, yerr=[flux_err_l, flux_err_u], uplims=uplims_bool,
        fmt='o', ms=5, mec='navy', mfc='navy', capsize=1, ecolor="black",
        elinewidth=0.4, label=label
    )
    for cap in caps:
        cap.set_color('black')
        cap.set_markeredgewidth(0.2)
        cap.set_markersize(7)
    for bar in bars:
        bar.set_color('black')
    
    plt.xlabel(r"Orbital phase ($0$ = periastron)", fontsize=12)
    plt.yscale("log")
    plt.ylabel(r"S$_\nu$ [mJy]", fontsize=12)
    plt.legend(fontsize=10)
    plt.xlim([-0.5, 0.5])
    plt.tight_layout()
    plt.savefig(output_file+name+"_phase_folded_centered.png", dpi=300)
    plt.show()



def phase_folding_mkt_with_spec():

    # Load and process the flux densities
    mjds, flux, flux_unc, uplims_bool = get_meerkat_data(QL=False)
    if uplims_bool.size==0: uplims_bool = np.zeros(len(time), dtype=bool)
    # Convert to mJy
    flux = flux*1e3
    flux_err_l = flux_unc*1e3
    flux_err_u = flux_unc*1e3

    # Load and process the spectral indexes
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()
    

    ## Plotting data as in Ducci+2025 — centered phase (-0.5 to 0.5; 0 = periastron)
    # Map phases from [0,1) to (-0.5, 0.5]; note phi=0.5 -> -0.5 to avoid duplication
    phi_flux= ((mjds - T0) % P) / P # phase in [0, 1)
    phi_flux = ((phi_flux + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]
    phi_spec= ((mjds_spec - T0) % P) / P # phase in [0, 1)
    phi_spec = ((phi_spec + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'hspace': 0})
    
    # Plot the flux density
    plot, caps, bars = ax1.errorbar(
        phi_flux, flux, yerr=[flux_err_l, flux_err_u], uplims=uplims_bool,
        fmt='o', ms=5, mec='navy', mfc='navy', capsize=1, ecolor="black",
        elinewidth=0.4, label="1.28 GHz"
    )
    for cap in caps:
        cap.set_color('black')
        cap.set_markeredgewidth(0.2)
        cap.set_markersize(7)
    for bar in bars:
        bar.set_color('black')
    ax1.set_yscale("log")
    ax1.set_ylabel(r"S$_\nu$ [mJy]", fontsize=12)
    ax1.legend(fontsize=10)


    plot, caps, bars = ax2.errorbar(
        phi_spec, spec_ind, yerr=[spec_ind_unc, spec_ind_unc],
        fmt='o', ms=5, mec='navy', mfc='navy', capsize=1, ecolor="black",
        elinewidth=0.4, label="In-band spectral index"
    )
    for cap in caps:
        cap.set_color('black')
        cap.set_markeredgewidth(0.2)
        cap.set_markersize(7)
    for bar in bars:
        bar.set_color('black')
    ax2.set_ylabel(r"$\alpha$", fontsize=12)
    ax2.legend(fontsize=10)
    
    ax2.set_xlim([-0.5, 0.5])
    ax2.set_xlabel(r"Orbital phase ($0$ = periastron)", fontsize=12)

    fig.tight_layout()
    plt.savefig(output_file+"MeerKAT_phase_folded_centered_with_spec_ind.png", dpi=300)
    plt.show()












