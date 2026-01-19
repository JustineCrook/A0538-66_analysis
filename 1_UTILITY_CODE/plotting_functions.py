"""
Functions to plot results. 
"""

##################################################################################################
## IMPORTS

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
from matplotlib.ticker import FixedLocator, StrMethodFormatter, AutoMinorLocator
from datetime import timezone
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

FIGSIZE  = (8, 4)
MARGINS  = dict(left=0.08, right=0.92, bottom=0.12, top=0.85) 
#MARGINS2  = dict(left=0.08, right=0.95, bottom=0.12, top=0.95) 


##################################################################################################
## GET THE REQUIRED PARAMETERS FROM THE YAML FILE

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

source_name = config["properties"]["name"]
input_file = config["paths"]["data"]
output_file = config["paths"]["figures"]

P =  config["orb_params"]["P"]
T0 =  config["orb_params"]["T0_mjd"]

filter_colors_atl = { "o": "#BA5300", "c": "#0E7C86",}
filter_wavelength_atl = { "o": 690, "c": 535 ,} # nm

filter_colors_ml = {"i": "teal", "q": "darkorange", "u": "navy", }
filter_wavelength_ml =  {"i": 765, "q": 580, "u": 380 } # nm


## Colours used
# MeerKAT: navy
# VAST: #117733 -- dark green
# ATLAS o: #BA5300 -- orange
# ATLAS c: #0E7C86 -- teal
# Swift XRT: #A61C5A



##################################################################################################
## HELPER FUNCTIONS

def mjd2plot(mjd):
    """Convert from mjd to matplotlib plot date."""
    return Time(mjd, format="mjd", scale='utc').plot_date

def plot2mjd(t):
    """Convert from matplotlib plot date to mjd."""
    return Time(t, format="plot_date", scale='utc').mjd


def FormatAxis(ax, start_mjd, end_mjd, interval = 60):
    """Format axis with UTC dates on top and MJD on bottom."""

    ## Top (UTC)
    ax[0].set_xlabel('Observing Date (UTC)', fontfamily='serif', fontsize=14)    
    ax[0].xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax[0].set_xlim(Time(start_mjd, format='mjd').datetime, Time(end_mjd, format='mjd').datetime)
    ax[0].xaxis.set_label_position('top') 
    xformatter = mdates.DateFormatter('%Y-%m-%d')
    plt.gcf().axes[0].xaxis.set_major_formatter(xformatter) #ax[0].xaxis.set_major_formatter(xformatter)
    plt.gcf().axes[0].xaxis.set_minor_locator(AutoMinorLocator(5))
    plt.gcf().axes[0].tick_params(which='minor', length=3, labelbottom=False, labeltop=False)
    ax[0].tick_params(axis='x', which='major',rotation=10,labeltop=True, labelbottom=False)

    ## Bottom (MJD)
    mjd_ax = ax[-1].secondary_xaxis('bottom', functions=(plot2mjd, mjd2plot))
    mjd_ax.set_xlabel('Observing Date (MJD)', fontfamily='serif', fontsize=14)  
    mjd_ax.minorticks_off()
    mjd_ax.tick_params(which='major', direction='in', length = 0.0, width = 0.0)
    ax[-1].tick_params(axis='x', labelbottom=False)  # Hide UTC labels on bottom axis

    # Extract the labels from the top axis to set on the MJD axis
    mjd_ticks = []
    labels = ax[0].get_xticklabels(which='major')
    for lab in labels:
        mjd_ticks.append(lab.get_text() + 'T00:00:00')

    # Line up MJD and Datetime labels 
    mjd_ticks = (Time(mjd_ticks, format='isot').mjd).astype(int)
    mjd_ax.set_xticks(mjd_ticks, labels = mjd_ticks)

    plt.draw()


def FormatAxis_new(ax, start_mjd, end_mjd, interval=60, round_mjd_labels=True):
    """
    Format axis with UTC dates on top and MJD on bottom.
    
    Parameters: 
    - ax (array-like): Array of axes objects
    - start_mjd (float): Start MJD
    - end_mjd (float): End MJD        
    - interval (float, optional): Interval between ticks in days (default: 60)
    - round_mjd_labels (bool, optional): Whether to round MJD labels to integers (default: True)
    """
    primary = ax[0]
    
    # Configure minor ticks
    primary.xaxis.set_minor_locator(AutoMinorLocator(5))
    primary.tick_params(which='minor', length=3, labelbottom=False, labeltop=False)
    
    # Configure primary axis labels and ticks
    primary.set_xlabel('Observing Date (UTC)', fontfamily='serif', fontsize=14)
    primary.xaxis.set_label_position('top')
    primary.tick_params(axis='x', which='major', rotation=10, labeltop=True, labelbottom=False)
    
    # Create MJD grid
    mjd_grid = np.arange(start_mjd, end_mjd + 1e-10, interval)
    # Convert MJD grid to timezone-aware datetimes (integers represent midnight, so add 0.5 days to get noon UTC)
    datetimes = [Time(mjd + 0.5, format='mjd').to_datetime(timezone.utc) for mjd in mjd_grid]
    date_nums = mdates.date2num(datetimes)
    
    # Set x-limits with padding to ensure first and last ticks are visible
    start_dt = Time(start_mjd, format='mjd').to_datetime(timezone.utc)
    end_dt = Time(end_mjd + 1, format='mjd').to_datetime(timezone.utc)
    primary.set_xlim(mdates.date2num(start_dt), mdates.date2num(end_dt))
    
    # Set tick positions and UTC formatter
    primary.xaxis.set_major_locator(FixedLocator(date_nums))
    primary.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d', tz=timezone.utc))
    
    # Force draw to update tick positions
    fig = primary.get_figure()
    fig.canvas.draw()
    
    # Create secondary MJD axis with corrected conversion functions
    def datenum_to_mjd(x):
        """Convert matplotlib date number to MJD"""
        dt = mdates.num2date(x, tz=timezone.utc)
        return Time(dt).mjd
    
    def mjd_to_datenum(x):
        """Convert MJD to matplotlib date number"""
        dt = Time(x, format='mjd').to_datetime(timezone.utc)
        return mdates.date2num(dt)
    
    mjd_ax = ax[-1].secondary_xaxis('bottom', functions=(datenum_to_mjd, mjd_to_datenum))
    mjd_ax.set_xlabel('Observing Date (MJD)', fontfamily='serif', fontsize=14)
    mjd_ax.minorticks_off()
    mjd_ax.tick_params(which='major', direction='in', length=0.0, width=0.0)
    
    # Set MJD tick labels
    mjd_labels = np.round(mjd_grid).astype(int) if round_mjd_labels else mjd_grid
    mjd_ax.set_xticks(mjd_grid, labels=mjd_labels)
    
    # Turn off bottom labels on main axis
    ax[-1].tick_params(axis='x', labelbottom=False)
    fig.canvas.draw()

  


    

##################################################################################################
## GENERAL PLOTTING FUNCTIONS


def plot_errorbar(ax, x, y, yunc_l, y_unc_u, y_uplim_bool=None, label="", colour="navy", time=True):
    """
    Function to plot an error bar with downward black arrows for the upper limits.
    """

    if y_uplim_bool is None: y_uplim_bool = np.zeros(len(x), dtype=bool)

    if time: x = mjd2plot(x)
    plot, caps, bars = ax.errorbar(x,y, yerr= [yunc_l, y_unc_u],fmt="o", ms =5,capsize=1, elinewidth=0.4, color=colour, label = label, uplims=y_uplim_bool )
    for cap in caps:
        cap.set_color('black')      # Set cap color
        cap.set_markeredgewidth(0.2)  # Set edge width
        cap.set_markersize(5) 
    for bar in bars:
        bar.set_color('black')




def plot_lightcurve(mjds, flux, flux_unc_l, flux_unc_u, uplim_bool=None, log=False, label ="", yaxis_label = r"S$_\nu$ [mJy]", file_name="test", plot_lines=False, colour="navy", t0=None, t1=None, interval=None):
    """"
    Function to plot time series data. 
    If plot_lines is True, lines for the optical maximima (T0+ n*P) are also plotted. 

    Parameters:
    - mjds, flux, flux_unc_l, flux_unc_u, uplim_bool (arrays): data to be plotted 
    - log (bool): whether to set the y-scale to log 
    - label (String): label for the data 
    - yaxis_label (String): label for the y-axis
    - file_name (String): name of the png to save to 
    - plot_lines (bool): whether to plot vertical dashed lines for the optical maxima
    - colour (String): colour of the data points
    - t0, t1 (floats): start and end MJDs for plotting
    - interval (float): interval between MJD ticks in days
    """

    ## Print the orbital parameters (from the yaml file)
    print(f"T0: ", T0)
    print(f"P: ", P)

    ## If no uplim_bool array was specified, assume all the data are detections (i.e. no upper limits)
    if uplim_bool is None: uplim_bool = np.zeros(len(mjds), dtype=bool)

    ## Set up the plot
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=False)
    fig.subplots_adjust(**MARGINS) 
    plot_errorbar(ax, mjds, flux, flux_unc_l, flux_unc_u, uplim_bool, label, colour) # using the helper function defined above
    plt.xlabel("MJD", fontsize=14)
    plt.ylabel(yaxis_label, fontsize=14)
    
    leg1 = ax.legend(loc="upper right", fontsize=14)

    ## Set y-axis limits
    if log: 
        f = 0.9
        y0 = f*np.min(flux-flux_unc_l)
        f =1.9
        y1 = f*np.max(flux+flux_unc_u)
        plt.ylim([y0, y1])


    ## Get x-axis limits
    if t0==None: t0 = np.nanmin(mjds) - 15
    if t1==None: t1 = np.nanmax(mjds) + 15
    if interval==None: interval = int((t1-t0)/5)


    ## Generate lines for the optical maxima 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    t_lines = np.arange(first_t, t1, P)
    if plot_lines: 
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=y0, ymax=y1, color='grey', linestyle='--', alpha=0.2, lw=1)
        periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Optical maximum")
        leg2 = ax.legend(handles=[periastron_line], loc="upper left")
   
    if log: ax.set_yscale('log')  
    ax.add_artist(leg1)
    FormatAxis_new((ax, ), start_mjd = t0, end_mjd = t1, interval = interval)
    plt.savefig(f"{output_file}{file_name}.png", dpi=300)
    plt.show()



##################################################################################################
## PLOTTING MEERKAT DATA

def plot_mkt_data():
    """
    Function to read MeerKAT flux densities and spectral indices and plot them.
    """

    ## Load and process the flux densities -- use the polkat results.
    mjds, flux, flux_unc, uplims_bool = get_meerkat_data(QL=False)
    if uplims_bool.size==0: uplims_bool = np.zeros(len(mjds), dtype=bool)
    # Convert from Jy to mJy
    flux = flux*1e3
    flux_err_l = flux_unc*1e3
    flux_err_u = flux_unc*1e3

    ## Load and process the spectral indexes
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()

    ## Set the range
    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)


    ## Set up the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,6.5), constrained_layout=False, sharex=True, gridspec_kw={'hspace': 0})
    fig.subplots_adjust(**MARGINS) 

    ## Plot the flux density
    plot_errorbar(ax1, mjds, flux, flux_err_l, flux_err_u, uplims_bool, label="1.28 GHz") # use the helper function defined above
    ax1.set_ylabel(r"S$_\nu$ [mJy]",fontsize=14)
    ax1.set_yscale('log')
    ax1.set_ylim([3e-2, 9.1e1])
    ax1.legend(fontsize=14)
    
    ## Plot the spectral index
    plot_errorbar(ax2, mjds_spec, spec_ind, spec_ind_unc, spec_ind_unc, label="In-band spectral indices") # use the helper function defined above
    ax2.set_ylabel(r"$\alpha$",fontsize=14)
    ax2.axhline(0, color="k", linestyle="--")
    ax2.legend(fontsize=14)
    
    ## Generate lines for the optical maxima 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    t_lines = np.arange(first_t, t1, P)
    # Plot the lines for the optical maxima
    for ax in [ax1, ax2]:
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], color='grey', linestyle='--', alpha=0.2, lw=1)
    # Add legend
    leg1 = ax1.legend(loc="upper right")
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Optical maximum")
    leg2 = ax1.legend(handles=[periastron_line], loc="upper left")
    ax1.add_artist(leg1)
    
    ax = (ax1, ax2)
    FormatAxis(ax, start_mjd = np.min(mjds)-5, end_mjd = np.max(mjds)+5, interval = 50)
    fig.tight_layout()
    plt.savefig(output_file+"MeerKAT_results.png", dpi=300)
    plt.show()



##################################################################################################
## PLOTTING ATLAS AND MEERLICHT DATA

def plot_optical_data(start_t=0):
    """
    Function to read ATLAS and MeerLICHT flux densities and plot them.

    Parameters:
    - start_t (float): if this is not equal to zero, then use this as the start MJD to plot from, e.g. 60710. 
    """

    ## GET DATA
    
    # ATLAS data
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = get_atlas_data()
    
    # MeerLICHT data
    mjds_ml, flux_ml, flux_unc_ml, filters_ml = get_meerlicht_data()
    

    ## Create figure and subplots with shared x-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'hspace': 0.00})


    #########
    
    ## First subplot -- ATLAS optical data
    for f in filter_colors_atl:
        mask = filters_atl == f
        ax1.errorbar(Time(mjds_atl[mask], format='mjd').datetime, flux_atl[mask]*1e3, yerr=flux_unc_atl[mask]*1e3,  color=filter_colors_atl[f], label=f"ATLAS filter {f} ({filter_wavelength_atl[f]} nm)", fmt='o', ms=5, capsize=1, ecolor="black", elinewidth=0.4)
    ax1.set_ylabel("Flux Density (mJy)")
    ax1.legend(loc="best")
    
    #########
    
    ## Second subplot -- MeerLICHT optical data
    for f in filter_colors_ml:
        mask = filters_ml == f
        ax2.errorbar(Time(mjds_ml[mask], format='mjd').datetime, flux_ml[mask]*1e3, yerr=flux_unc_ml[mask]*1e3,  color=filter_colors_ml[f], label=f"MeerLICHT filter {f} ({filter_wavelength_ml[f]} nm)", fmt='o', ms=5, capsize=1, ecolor="black", elinewidth=0.4)
    ax2.set_ylabel("Flux Density (mJy)")
    ax2.legend(loc="best")
 

    ########

    ## Plot lines for the optical maxima

    ## Set the range
    mjds = np.concatenate([mjds_atl, mjds_ml])
    t0 = np.nanmin(mjds)
    t1 = np.nanmax(mjds)
    if start_t!=0: t0= start_t

    ## Generate lines for the optical maxima
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    print("First optical max: ", first_t)
    t_lines = np.arange(first_t, t1, P)
    # Plot the lines for optical maxima
    for ax in [ax1, ax2]:
        ax.vlines(Time(t_lines, format='mjd').datetime, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1], color='grey', linestyle='--', alpha=0.2, lw=1)


    ## Plot the legends
    leg1 = ax1.legend(loc="upper right")
    # Second legend (for optical maxima)
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Optical maximum")
    leg2 = ax1.legend(handles=[periastron_line], loc="upper left")
    ax1.add_artist(leg1)


    ## Axes formatting
    interval = int((t1-t0)/10)
    ax = (ax1, ax2)
    FormatAxis(ax, start_mjd = t0-5, end_mjd = t1+5, interval = interval)
    fig.tight_layout()
    plt.savefig(output_file+"optical_data.png", dpi=300)
    plt.show()




##################################################################################################
## PLOTTING ALL DATA


def plot_all_data(dt = 5):
    """
    Function to read the MeerKAT, ATLAS, and Swift/XRT data, and plot it. 
    """

    ## Print the orbital parameters
    print(f"P: {P}")
    print(f"T0: {T0}")

    ## MJD range to plot
    start_t=60710
    end_t =60961 
    
    
    ## GET DATA

    # MeerKAT radio data -- use polkat results
    mjds_pol, flux_pol, flux_unc_pol, uplims_bool_pol = get_meerkat_data(QL=False)
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()
    
    # ATLAS data
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = get_atlas_data()
    mask = ( (mjds_atl >= start_t) & (mjds_atl <= end_t))
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = mjds_atl[mask], flux_atl[mask], flux_unc_atl[mask], filters_atl[mask] 
    
    # Swift/XRT data
    mjds_swift, flux_swift, flux_swift_er_l, flux_swift_er_u = read_swift_xrt_data() 
    uplims_swift = np.zeros(len(mjds_swift), dtype=bool)

    
    ## Create figure and subplots with shared x-axis
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(8,11), constrained_layout=False, sharex=True, gridspec_kw={'hspace': 0})
    fig.subplots_adjust(**MARGINS) 


    #########
    
    # First subplot -- MeerKAT flux densities

    plot_errorbar(ax1, mjds_pol, flux_pol*1e3, flux_unc_pol*1e3, flux_unc_pol*1e3, label="MeerKAT 1.28 GHz", colour="navy") # use the helper function defined above
    ax1.set_ylabel(r"S$_\nu$ [mJy]")
    ax1.set_yscale('log')
    ax1.legend(loc="best")


    #########
    
    # Second subplot -- MeerKAT spectral indices

    plot_errorbar(ax2, mjds_spec, spec_ind, spec_ind_unc, spec_ind_unc, label="MeerKAT intra-band spectral indices", colour="navy") # use the helper function defined above
    ax2.set_ylabel(r"$\alpha$")
    ax2.legend(loc="best")
    vals = [-1.0, -0.5, 0.0, 0.5]   # the only ticks we want
    ax2.yaxis.set_major_locator(FixedLocator(vals))
    ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    ax2.set_ylim([-1.3, 0.6])


    #########
    
    # Third subplot -- ATLAS optical data
    
    for f in filter_colors_atl:
        mask = ((filters_atl == f) & (flux_atl > 1e-3))
        plot_errorbar(ax3, mjds_atl[mask], flux_atl[mask]*1e3, flux_unc_atl[mask]*1e3, flux_unc_atl[mask]*1e3, label=f"ATLAS filter {f} ({filter_wavelength_atl[f]} nm)", colour=filter_colors_atl[f]) # use the helper function defined above
    ax3.set_ylabel(r"S$_\nu$ [mJy]")
    ax3.set_yscale('log')
    ax3.legend(loc="best")
    ax3.set_ylim([1.1, 30])
    


    #########
    
    # Fourth subplot -- Swift/XRT data

    plot_errorbar(ax4, mjds_swift, flux_swift, flux_swift_er_l, flux_swift_er_u, label="Swift/XRT 1–10 keV", colour="#A61C5A") # use the helper function defined above
    ax4.set_ylabel(r"S [erg cm$^{-2}$ s$^{-1}$]")
    ax4.set_yscale('log')
    ax4.set_ylim([2e-14, 3.5e-9])



    ########

    ## Plot lines for the periastron passages

    ## Set the x-range
    mjds = np.concatenate([mjds_pol, mjds_spec, mjds_atl, mjds_swift])
    t0 = start_t - dt
    t1 = end_t + dt 

    ## Generate lines for the periastron passage 
    # Find the first occurrence of t satisfying (t - T0) % P == 0 within [t0, t1]
    first_t = T0 + np.ceil((t0 - T0) / P) * P  # Shift T0 forward to t0 or later
    # Generate array of t values satisfying (t - T0) % P == 0
    t_lines = np.arange(first_t, t1, P)


    ## Plot the lines
    for ax in [ax1, ax2, ax3, ax4]:
        for t in t_lines:
            ax.axvline(Time(t, format='mjd').datetime, color='grey', linestyle='--', alpha=0.2, lw=1)


    ########

    ## Legend 

    ## Make a legend for the lines
    periastron_line = mlines.Line2D([], [], color='grey', linestyle='--',alpha=0.6, lw=1, label="Optical maximum")
    leg1 = ax4.legend(handles=[periastron_line], loc='lower left',  ncol=1, frameon=True, fontsize=14)

    ## Add data legend
    leg2 = ax4.legend(loc="upper right")
    ax4.add_artist(leg1)


    ## Add labels for each sub-plot
    labels = ['(a)', '(b)', '(c)', '(d)']
    for ax, lab in zip((ax1, ax2, ax3, ax4), labels):
        ax.text(0.02, 0.98, lab, transform=ax.transAxes, fontsize=14, fontweight='bold', va='top', ha='left', zorder=30)


    ## Formatting axes
    interval = 50 # int((t1-t0)/5)
    ax = (ax1, ax2, ax3, ax4)
    FormatAxis_new(ax, start_mjd = t0, end_mjd = t1, interval = interval)
    plt.tight_layout()
    plt.savefig(output_file+"all_data.png", dpi=300)
    plt.show()




##################################################################################################
## PLOTTING PHASE-FOLDED RESULTS
# I fold on the optical maximum.
# Take the known T0 and P and calculate phi = (T0 + t) % P for all MJDs we have.


def phase_folding(mjds, flux, flux_err_l, flux_err_u, uplims_bool=np.array([]), label="1.28 GHz", yaxis_label=r"S$_\nu$ [mJy]", file_name="meerkat", colour="navy", T0=T0, P=P):
    """"
    Function to plot the phase-folded time series data. 

    Parameters:
    - mjds, flux, flux_unc_l, flux_unc_u, uplims_bool (arrays): data to be plotted 
    - label (String): label for the data 
    - yaxis_label (String): label for the y-axis
    - file_name (String): name of the png to save to 
    - colour (String): colour of the data points
    """


    ## Print the orbital parameters
    print(f"P: {P}")
    print(f"T: {T0}")

    ## Get the phase
    phi = ((mjds - T0) % P) / P # equivalent to phi = ((mjds - T0) / P) % 1.0
    #print(phi)

    ## If no uplim_bool array was specified, assume all the data are detections (i.e. no upper limits)
    if uplims_bool.size==0: uplims_bool = np.zeros(len(mjds), dtype=bool)

    
    ########

    ## PLOT 1

    ## Plotting data once
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=False)
    fig.subplots_adjust(**MARGINS) 
    plot_errorbar(ax, phi, flux, flux_err_l, flux_err_u, uplims_bool, label, colour, time=False) # use the helper function defined above
    plt.xlabel("Orbital phase (0 = optical maximum)", fontsize=14)
    plt.yscale("log")
    plt.ylabel(yaxis_label, fontsize=14)
    plt.legend(fontsize=14)
    plt.xlim([-0.01, 1.0])
    #plt.tight_layout()
    plt.show()


    ########

    ## PLOT 2

    ## Plotting data twice
    x = np.append(phi, phi+1)
    y = np.append(flux, flux)
    y_err_l = np.append(flux_err_l,flux_err_l)
    y_err_u = np.append(flux_err_u,flux_err_u)
    y_uplims = np.append(uplims_bool,uplims_bool)
    
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=False)
    fig.subplots_adjust(**MARGINS) 
    plot_errorbar(ax, x, y, y_err_l, y_err_u, y_uplims, label, colour, time=False) # use the helper function defined above
    plt.xlabel(r"Orbital phase (0 $\equiv$ 1 $\equiv$ 2 $\equiv$ optical maximum)", fontsize=14)
    plt.yscale("log")
    plt.ylabel(yaxis_label, fontsize=14)
    plt.legend(fontsize=14)
    #plt.tight_layout()
    plt.show()


    ########

    ## PLOT 3

    ## Plotting data as in Ducci+2025 — centered phase (-0.5 to 0.5; 0 = optical maximum)
    # Map phases from [0,1) to (-0.5, 0.5]; note phi = 0.5 -> -0.5 to avoid duplication
    # Equivalent to the following: mask = (phi>0.5); phi_centered = phi.copy(); phi_centered[mask] -=1.0
    phi_centered = ((phi + 0.5) % 1.0) - 0.5
    #print(phi_centered)
    
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=False)
    fig.subplots_adjust(**MARGINS) 
    plot_errorbar(ax, phi_centered, flux, flux_err_l, flux_err_u, uplims_bool, label, colour, time=False) # use the helper function defined above
    plt.xlabel(r"Phase, $\phi$ (0 = optical maximum)", fontsize=14)
    plt.yscale("log")
    plt.ylabel(yaxis_label, fontsize=14)
    plt.legend(fontsize=14)
    plt.xlim([-0.515, 0.515])
    ax.set_xticks(np.linspace(-0.5, 0.5, 5)) 
    plt.axvline(x=0, ls='--', alpha=0.2, color="grey")
    #plt.tight_layout()
    # Set y axis limits
    f = 0.9
    y0 = f*np.min(flux-flux_err_l)
    f =1.9
    y1 = f*np.max(flux+flux_err_u)
    plt.ylim([y0, y1])
    plt.savefig(output_file+file_name+"_phase_folded_centered.png", dpi=300)
    plt.show()
    
    
 

def phase_folding_mkt_with_spec():
    """"
    Function to read and plot the phase-folded MeerKAT time series data. 
    """

    ## Load and process the MeerKAT flux densities -- use the polkat results
    mjds, flux, flux_unc, uplims_bool = get_meerkat_data(QL=False)
    if uplims_bool.size==0: uplims_bool = np.zeros(len(mjds), dtype=bool)
    # Convert to mJy
    flux = flux*1e3
    flux_err_l = flux_unc*1e3
    flux_err_u = flux_unc*1e3

    ## Load and process the MeerKAT spectral indices
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()
    

    ## Get the phases
    # Plotting data as in Ducci+2025 — centered phase (-0.5 to 0.5; 0 = optical maximum)
    # Map phases from [0,1) to (-0.5, 0.5]; note phi=0.5 -> -0.5 to avoid duplication
    phi_flux= ((mjds - T0) % P) / P # phase in [0, 1)
    phi_flux = ((phi_flux + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]
    phi_spec= ((mjds_spec - T0) % P) / P # phase in [0, 1)
    phi_spec = ((phi_spec + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]


    ## Set up the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), constrained_layout=False, sharex=True, gridspec_kw={'hspace': 0}) 
    fig.subplots_adjust(**MARGINS) 
    
    ## Plot the flux density
    plot_errorbar(ax1, phi_flux, flux, flux_err_l, flux_err_u, uplims_bool, label="1.28 GHz", time=False) # use the helper function defined above
    ax1.set_yscale("log")
    ax1.set_ylabel(r"S$_\nu$ [mJy]", fontsize=14)
    ax1.legend(fontsize=14)

    ## Plot the spectral indexes
    plot_errorbar(ax2, phi_spec, spec_ind, spec_ind_unc, spec_ind_unc, label="In-band spectral index", time=False) # use the helper function defined above
    ax2.set_ylabel(r"$\alpha$", fontsize=14)
    ax2.legend(fontsize=14)
    ax2.axhline(0, color="k", linestyle="--")
    vals = [-1.0, -0.5, 0.0, 0.5]   # the only ticks you want
    ax2.yaxis.set_major_locator(FixedLocator(vals))
    ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    ax2.set_ylim([-1.3, 0.6])

    ## Formatting
    ax2.set_xlim([-0.5, 0.5])
    ax2.set_xlabel(r"Orbital phase ($0$ = optical maximum)", fontsize=14)
    ax1.axvline(x=0, ls='--', alpha=0.2, color="grey")
    ax2.axvline(x=0, ls='--', alpha=0.2, color="grey")
    fig.tight_layout()
    plt.savefig(output_file+"MeerKAT_phase_folded_centered_with_spec_ind.png", dpi=300)
    plt.show()




def phase_folding_all(dphi=0.1, T0=T0, P=P, binning_weighted_mean=True, save=True):
    """"
    Function to read and plot the phase-folded MeerKAT and ATLAS time series data. 
    """

    ## Print orbital parameters
    print(f"T0: {T0}")
    print(f"P: {P}")

    ## MJD range we would like to plot
    mjd1 = 60710
    mjd2 = 60961

    ## Load and process the MeerKAT flux densities -- use the polkat results
    mjds_mkt, flux_mkt, flux_unc_mkt, uplims_bool_mkt = get_meerkat_data(QL=False)
    if uplims_bool_mkt.size==0: uplims_bool_mkt = np.zeros(len(mjds_mkt), dtype=bool)
    # Convert to mJy
    flux_mkt = flux_mkt*1e3
    flux_err_l_mkt = flux_unc_mkt*1e3
    flux_err_u_mkt = flux_unc_mkt*1e3

    ## Load the MeerKAT spectral indices
    mjds_spec, spec_ind, spec_ind_unc = get_meerkat_spec_indexes()


    ## Load the ATLAS data
    mjds_atl, flux_atl, flux_unc_atl, filters_atl = get_atlas_data()
    # Filter to get the data of interest -- only filter 'o' and the date range quasi-simultaneous with the radio data 
    mask = ( (filters_atl =="o") & (mjds_atl> mjd1) &  (mjds_atl < mjd2) & (flux_atl>1e-3) ) 
    # Convert to mJy
    mjds_atl = mjds_atl[mask]
    flux_atl = flux_atl[mask]*1e3
    flux_unc_atl = flux_unc_atl[mask]*1e3
    

    ## Get the phases
    ## Plotting data as in Ducci+2025 — centered phase (-0.5 to 0.5; 0 = periastron)
    # Map phases from [0,1) to (-0.5, 0.5]; note phi=0.5 -> -0.5 to avoid duplication
    phi_mkt= ((mjds_mkt - T0) % P) / P # phase in [0, 1)
    phi_mkt = ((phi_mkt + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]
    phi_spec= ((mjds_spec - T0) % P) / P # phase in [0, 1)
    phi_spec = ((phi_spec + 0.5) % 1.0) - 0.5 # centered phase in (-0.5, 0.5]
    phi_atl = ((mjds_atl - T0) % P) / P
    phi_atl = ((phi_atl + 0.5) % 1.0) - 0.5


    ### PLOTTING
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8,8.1), constrained_layout=False, sharex=True, gridspec_kw={'hspace': 0})
    fig.subplots_adjust(**MARGINS) 
    

    ########

    ## PLOT 1: MeerKAT flux densities
    
    plot_errorbar(ax1, phi_mkt, flux_mkt, flux_err_l_mkt, flux_err_u_mkt, uplims_bool_mkt, label="MeerKAT 1.28 GHz", time=False) # use the helper function defined above
    ax1.set_yscale("log")
    ax1.set_ylabel(r"S$_\nu$ [mJy]", fontsize=14)
    ax1.legend(fontsize=14, loc= "upper right")
    ax1.axvline(x=0, ls='--', alpha=0.2, color="grey")

    ## Binning
    bins = np.arange(-0.5, 0.5 + dphi, dphi) # edges: -0.5, -0.4, ..., 0.5
    print("Bin edges:", bins)
    bin_left = bins[:-1] # left edges
    bin_width = np.diff(bins)[0] # dphi
    eps = 1e-20
    weights = 1.0 / (np.maximum(flux_err_l_mkt, eps) ** 2)
    idx = np.digitize(phi_mkt, bins, right=True) - 1 # ensure values equal to right edge go to last bin
    nbins = len(bins) - 1
    weighted_means = np.full(nbins, np.nan)
    weighted_errs  = np.full(nbins, np.nan)
    means = np.full(nbins, np.nan)
    counts = np.zeros(nbins, dtype=int)
    for i in range(nbins):
        mask = (idx == i)
        counts[i] = np.count_nonzero(mask)
        if counts[i] == 0: continue
        w = weights[mask]
        f = flux_mkt[mask]
        sumw = np.sum(w)
        if sumw <= 0: continue
        weighted_means[i] = np.sum(w * f) / sumw
        weighted_errs[i]  = np.sqrt(1.0 / sumw)
        means[i] = np.mean(f)
    # Prepare bar heights, mask empty bins    
    if binning_weighted_mean: 
        valid = ~np.isnan(weighted_means)
        bar_height = weighted_means[valid]
        #bar_err = weighted_errs[valid]
    else:
        valid = ~np.isnan(means) 
        bar_height = means[valid]
    bar_left = bin_left[valid]
    print("Bar values: ", bar_height)
    ax1.bar(bar_left, bar_height, width=bin_width, align='edge', alpha=0.1, color="#4b6b9a" , edgecolor="#4b6b9a",linewidth=0.1,zorder=2)


    ########

    ## PLOT 2: MeerKAT spectral indices

    plot_errorbar(ax2, phi_spec, spec_ind, spec_ind_unc, spec_ind_unc, label="MeerKAT intra-band \nspectral indices", time=False) # use the helper function defined above
    ax2.set_ylabel(r"$\alpha$", fontsize=14)
    ax2.legend(fontsize=14, loc="upper right")
    #ax2.axhline(0, color="k", linestyle="--")
    vals = [-1.0, -0.5, 0.0, 0.5]   # the only ticks we want
    ax2.yaxis.set_major_locator(FixedLocator(vals))
    ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    ax2.set_ylim([-1.3, 0.6])
    ax2.axvline(x=0, ls='--', alpha=0.2, color="grey")


    ########

    ## PLOT 3: ATLAS flux densities

    plot_errorbar(ax3, phi_atl, flux_atl, flux_unc_atl, flux_unc_atl, label="ATLAS filter o (690 nm)", colour = filter_colors_atl["o"], time=False) # use the helper function defined above
    ax3.set_yscale("log")
    ax3.set_ylabel(r"S$_\nu$ [mJy]", fontsize=14)
    ax3.legend(fontsize=14)
    ax3.axvline(x=0, ls='--', alpha=0.2, color="grey")
    ax3.set_xlabel(r"Phase, $\phi$ (0 = optical maximum)", fontsize=14)


    ########

    ## Formatting

    labels = ['(a)', '(b)', '(c)', '(d)']
    for ax, lab in zip((ax1, ax2, ax3), labels):
        ax.text(0.02, 0.98, lab,
                transform=ax.transAxes,
                fontsize=14, fontweight='bold',
                va='top', ha='left',
                zorder=30)


    plt.xlim([-0.515, 0.515])
    ax3.set_xticks(np.linspace(-0.5, 0.5, 5)) 

    fig.tight_layout()
    if save: plt.savefig(output_file+"phase_folded_centered_all.png", dpi=300)
    plt.show()


##################################################################################################











