##############################################################################################################
## IMPORTS

import sys, yaml, json
import os
os.makedirs('LOG_FILES', exist_ok=True)
os.makedirs('TEMP_FILES', exist_ok=True)
import numpy as np
from datetime import datetime, timezone, timedelta
from matplotlib import pyplot as plt
from astropy.wcs import WCS
from astropy.io import fits
from astropy.utils.data import get_pkg_data_filename
import math
from astropy.coordinates import SkyCoord
import astropy.units as u
from matplotlib.patches import Ellipse
from matplotlib.patches import FancyArrow
import copy
from astropy.utils.data import get_pkg_data_filename
from astropy.time import Time
import subprocess
import glob
import csv
from astropy.nddata import Cutout2D
from astropy.wcs.utils import proj_plane_pixel_scales

# Point CASA logging before any CASA module is imported
logpath = os.path.abspath('./LOG_FILES/casa.log')
os.environ['CASALOGFILE']  = logpath        # primary env var
os.environ['CASA_LOGFILE'] = logpath        # belt-and-braces for some builds
from casatasks import casalog, imstat, listobs, imhead, imfit, flagmanager, flagdata, imsubimage, exportfits

casalog.setlogfile(logpath)  
casalog.showconsole(False)   # keep console quiet; we’ll print ourselves
casalog.filter('WARN')       # or 'SEVERE'

from coordinate_conversions import rad_to_hms, rad_to_dms

##############################################################################################################

## GET THE REQUIRED PARAMETERS

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   


source_name = config["properties"]["name"]
output_folder = config["paths"]["data"]
fits_input = config["paths"]["fits_input"]
MS_input = config["paths"]["MS_input"]

source_ra_deg = config["coords_j2000"]["ra_deg"]
source_dec_deg = config["coords_j2000"]["dec_deg"]

mkt_IDs = config["MeerKAT"]["IDs"]

rmsBox_centre_ra_deg  = config["MeerKAT"]["rmsBox_centre_ra_deg"]
rmsBox_centre_dec_deg = config["MeerKAT"]["rmsBox_centre_dec_deg"]



##############################################################################################################

## GET OBSERVATION DATES

def extract_mjd_times(ms_file):
    """Extract start_mjd and end_mjd from listobs output."""

    try:
        obs_data = listobs(ms_file, listfile="", verbose=False)
    except: 
        print("listobs failed")
        return float('nan'), float('nan')
    
    scan_times = []
    for key, scan in obs_data.items():
        if key.startswith("scan_") and isinstance(scan, dict):
            for sub_key, scan_info in scan.items():
                if isinstance(scan_info, dict) and scan_info.get('FieldName') == source_name:
                    scan_times.append((scan_info['BeginTime'], scan_info['EndTime']))
    
    if not scan_times:
        return float('nan'), float('nan')
    
    start_mjd = min(t[0] for t in scan_times)
    end_mjd = max(t[1] for t in scan_times)
    mid_MJD = 0.5 * (start_mjd + end_mjd)
    mjd_length = end_mjd - start_mjd
    
    return mid_MJD, mjd_length


def get_dates(IDs=mkt_IDs):

    output_file = output_folder+"meerkat_dates.txt"
    
    results = []
    for ID in IDs:
        print(ID)    

        ms_path_pattern = MS_input + f'{ID}*/{ID}*.ms' 
        matching_files = glob.glob(ms_path_pattern)
        
        if matching_files:
            ms_file = matching_files[0]
            print(f"Using MS file: {ms_file}")
            mid_MJD, mjd_length = extract_mjd_times(ms_file)
        else:
            print(f"No MS files found matching {ms_path_pattern}")
            mid_MJD, mjd_length = float('nan'), float('nan')
        
        results.append([ID, mid_MJD, mjd_length])
    
    # Save results to CSV
    # Expand the ~ using os.path.expanduser
    output_file = os.path.expanduser(output_file)
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "mid_MJD", "mjd_length"])
        writer.writerows(results)
    
    print(f"Results saved to {output_file}")





##############################################################################################################

## GET FILE INFO    

def get_beam_info(file_name):

    with fits.open(file_name) as f:
        hdu = f[0]
        header = hdu.header
    
        # Get beam dimensions
        bmaj = header['BMAJ'] * 3600  # In degrees... Convert to arcseconds
        bmin = header['BMIN'] * 3600  # In degrees... Convert to arcseconds
        bpa = header['BPA']  # Position angle, in degrees
        # pixel_scale = abs(header['CDELT1']) * 3600  # In degrees... Convert to arcseconds

        freq = header['CRVAL3']/1e9 # GHz 
    
    print("The major main-beam FWHM [arcsec]: ", bmaj)
    print("The minor main-beam FWHM [arcsec]: ", bmin)
    print("Axial ratio: ", bmaj/bmin)
    print("The beam position angle [degrees east of north]: ", bpa)

    return bmaj, bmin, bpa, freq



def get_pix_coords(file_name, ra_deg_1, dec_deg_1, ra_deg_2, dec_deg_2, l_arcsec=120):
    """
    Given a FITS file and two sky coordinates, return:
    - pixel coordinates of both positions
    - number of pixels corresponding to l_arcsec

    Parameters:
    - file_name (str): path to FITS file
    - ra_deg_1, dec_deg_1: First sky position in degrees
    - ra_deg_2, dec_deg_2: Second sky position in degrees
    - l_arcsec (float): length in arcseconds to convert to pixels

    Returns:
    - (x1_pix, y1_pix): pixel coordinates of first position
    - (x2_pix, y2_pix): pixel coordinates of second position
    - length_pix: number of pixels corresponding to l_arcsec
    """
    
    # Open FITS file
    with fits.open(file_name) as hdul:
        header = hdul[0].header
        wcs = WCS(header).celestial  # Use celestial WCS only

        # Convert both world coords to pixel
        x1_pix, y1_pix = wcs.world_to_pixel_values(ra_deg_1, dec_deg_1)
        x2_pix, y2_pix = wcs.world_to_pixel_values(ra_deg_2, dec_deg_2)

        # Get pixel scale from header (cdelt1 and cdelt2 should be the same)
        cdelt1_arcsec = abs(header['CDELT1']) * 3600
        cdelt2_arcsec = abs(header['CDELT2']) * 3600
        pixel_scale = np.mean([cdelt1_arcsec, cdelt2_arcsec])

        # Convert length in arcsec to pixels
        length_pix = l_arcsec / pixel_scale

    return (float(x1_pix), float(y1_pix)), (float(x2_pix), float(y2_pix)), float(length_pix)



##############################################################################################################

## STATS
# https://casadocs.readthedocs.io/en/latest/api/tt/casatasks.information.imstat.html



# Get the peak flux within a 5" circular region centered on xc_pix, yc_pix
def get_source_peak_flux(file_name, xc_pix, yc_pix, l_pix=5):

    stats = imstat(file_name, region=f'circle[[{xc_pix}pix,{yc_pix}pix],{l_pix}pix]',listit=False, verbose=False)
    peak = stats['max'][0]
    print("Peak [Jy/beam]:", peak)

    return peak


# Get RMS from a box, where we specify the box corners 
# For box = "x1, y1, x2, y2": x1, y1 are the pixel coordinates of the bottom-left corner of the box & x2, y2 are the pixel coordinates of the top-right corner of the box
def get_rms_corners(file_name, x1, y1, x2, y):
    
    stats = imstat(imagename = file_name, box=f'{x1},{y1},{x2},{y2}',listit=False, verbose=False)
    rms = stats['rms'][0]
    print("RMS [Jy/beam]: ", rms) 

    #three_sigma = 3*rms/1e-6 # uJy/beam
    #print("3-sigma [uJy/beam]: ", three_sigma)

    return rms


# Get RMS from a box, where we specify the box centre and lengths
def get_rms(file_name, xc_pix = 5127, yc_pix = 5172, l_pix = 109.091):
    
    region = f"centerbox[[{xc_pix}pix,{yc_pix}pix],[{l_pix}pix,{l_pix}pix]]"
    stats = imstat(imagename=file_name, region=region,listit=False, verbose=False)   
    rms   = stats['rms'][0]
    print(f"RMS  [Jy/beam]: {rms}")
    
    #three_sigma = 3 * rms * 1e6        # convert to µJy/beam
    #print(f"3-sigma [µJy/beam]: {three_sigma:.2f}")

    return rms 


# Get RMS from an annulus
# x1 and x2 are the central pixel coordinates
"""
Get RMS from an annular region imstat, centered on the source
position, where we fixed the inner radius to be 1.5 times the major axis of
the synthesized beam. 
Synthesized beam with bmaj and bmin in arsec 
Annulus with inner radius r1 and outer radius r2
r1 = 1.5*bmaj

Option 1:
Scale the outer radius such that the annular area comprises the area of 100 synthesized beams.
A = 100*pi/(4 * ln(2))*bmaj*bmin = pi*(r2**2 - r1**2)
=> 100*bmaj*bmin + r1**2 = r2**2
=> r2 = sqrt(100/(4 * ln(2))*bmaj*bmin + (1.5*bmaj)**2)
However, this results in an area that is rather small. 


Option 2 (adopted below):
Rather set r2 such that the total area is 4 squared arcmin = 14400 squared arcsec. 
A = 14400 = pi*(r2**2 - r1**2)
=> r2 = 14400/pi + r1**2
"""
def get_rms_annulus(file_name, x1, x2):

    with fits.open(file_name) as f:
        hdu = f[0]
        header = hdu.header
        scale = np.abs(header['CDELT1'])* 3600  # In degrees... Convert to arcseconds
        # Get beam dimensions
        bmaj = header['BMAJ'] * 3600  # In degrees... Convert to arcseconds
        bmin = header['BMIN'] * 3600  # In degrees... Convert to arcseconds
        bpa = header['BPA']  # Position angle, in degrees

    r1 = 1.5 * bmaj # arcsec
    #r2 = np.sqrt((r1)**2 + (100 / (4 * np.log(2))) * bmaj * bmin) # arcsec
    r2 = np.sqrt(14400/np.pi + r1**2) # arcsec

    # Area in arcseconds
    A_asec = np.pi*r2**2 - np.pi*r1**2
    print("Area in arcsec^2: ", A_asec)
    print("Area in arcmin^2: ", A_asec/60**2)
    
    pix_r1 = r1/scale # inner radius in pixels
    print(f"Inner radius: {pix_r1} pix")
    pix_r2 = r2/scale # outer radius in pixels
    print(f"Outer radius: {pix_r2} pix") 
    
    stats = imstat(file_name, region = f'annulus[[{x1}pix,{x2}pix],[{pix_r1}pix,{pix_r2}pix]]',listit=False, verbose=False)
    rms = stats['rms'][0]
    print("RMS [Jy/beam]: ", rms) 

    return rms





##############################################################################################################

## FITTING FUNCTIONS

"""
https://casadocs.readthedocs.io/en/latest/api/tt/casatasks.analysis.imfit.html

Initial estimates of fit parameters (peak intensity, peak x pixel coordinate, peak y pixel coordinate, major axis, minor axis, position angle) may be specified via an estimates text file. Each line of this file should contain a set of parameters for a single Gaussian. Optionally, some of these parameters can be fixed during the fit. The format of each line is: peak intensity, peak x-pixel value, peak y-pixel value, major axis, minor axis, position angle, fixed.

The fixed parameter is optional. The peak intensity is assumed to be in the same units as the image pixel values (eg Jy/beam). The peak coordinates are specified in pixel coordinates. The major and minor axes and the position angle are the convolved parameters if the image has been convolved with a clean beam and are specified as quantities. The fixed parameter is optional and is a string. It may contain any combination of the following characters ‘f’ (peak intensity), ‘x’ (peak x position), ‘y’ (peak y position), ‘a’ (major axis), ‘b’ (axial ratio, R = (major axis FWHM)/(minor axis FWHM)), ‘p’ (position angle).
"""


"""
Constrained fit means the Gaussian is fixed to the shape of the synthesized beam.
"""
def constrained_fit(file_name, flux_guess_Jy, major_asec, minor_asec, pa,  peak_x_pixel, peak_y_pixel, pixel_radius=60, forced=False):

    print(">>>>>>>>>>>>>>>>>>>>>>CONSTRAINED FIT:")

    if forced==False: # forced aperture -- fix the source position
        output_line = f"{flux_guess_Jy}, {peak_x_pixel}, {peak_y_pixel}, {major_asec}arcsec, {minor_asec}arcsec, {pa}deg, abp\n"
    else: 
        output_line = f"{flux_guess_Jy}, {peak_x_pixel}, {peak_y_pixel}, {major_asec}arcsec, {minor_asec}arcsec, {pa}deg, xyabp\n"
    

    ## Write the initial guesses to a text file
    with open("./TEMP_FILES/fit_guesses.txt", "w") as file:
        file.write(output_line)
    print("Written initial guesses to file.")

    fit_result = imfit(imagename=file_name, region=f'circle [ [ {peak_x_pixel}pix , {peak_y_pixel}pix] ,{pixel_radius}pix ]', logfile='./LOG_FILES/imfit.log', estimates='./TEMP_FILES/fit_guesses.txt', summary="./TEMP_FILES/results.txt") 

    #print()
    #print(fit_result['results']['component0'])
    #print()
    #print(fit_result['deconvolved']['component0'])
    
    return fit_result # dictionary


"""
Before running the fit and getting the residuals, crop the image -- to reduce processing time. 
I also create a residual image.  
"""
def constrained_fit_with_residual(file_name, flux_guess_Jy, peak_x_pixel, peak_y_pixel, major_asec, minor_asec, pa, pixel_radius=60):

    print(">>>>>>>>>>>>>>>>>>>>>>CONSTRAINED FIT:")
    
    # Define box corners -- crop 100 pixels on eeach side of the source position
    x1 = int(peak_x_pixel) - 100
    x2 = int(peak_x_pixel) + 100
    y1 = int(peak_y_pixel) - 100
    y2 = int(peak_y_pixel) + 100

    region_str = f'box[[{x1}pix,{y1}pix],[{x2}pix,{y2}pix]]'

    imsubimage(
    imagename=file_name,
    outfile='./TEMP_FILES/cropped.image',
    region=region_str, 
    overwrite=True
    )

    # Make this into a fits image
    exportfits(imagename='./TEMP_FILES/cropped.image', fitsimage='./TEMP_FILES/cropped.fits', overwrite=True)


    ## Write the initial guesses to a text file
    # The source is in the centre (100, 100)
    output_line = f"{flux_guess_Jy}, 100, 100, {major_asec}arcsec, {minor_asec}arcsec, {pa}deg, abp\n"
    with open("./TEMP_FILES/fit_guesses.txt", "w") as file:
        file.write(output_line)
    print("Written initial guesses to file.")

    fit_result = imfit(imagename='./TEMP_FILES/cropped.fits', region=f'circle [ [ 100pix , 100pix] ,{pixel_radius}pix ]', logfile='./LOG_FILES/imfit.log', estimates='./TEMP_FILES/fit_guesses.txt', summary="./TEMP_FILES/results.txt", residual='./TEMP_FILES/residual.image') 

    # Export residual image to FITS format
    exportfits(imagename='./TEMP_FILES/residual.image', fitsimage='./TEMP_FILES/residual.fits', overwrite=True)
    
    #print()
    #print(fit_result['results']['component0'])
    #print()
    #print(fit_result['deconvolved']['component0'])
    
    return fit_result # dictionary



"""
Run imfit without fixing anything.
"""
def unconstrained_fit(file_name, peak_x_pixel, peak_y_pixel, pixel_radius=60):

    print(">>>>>>>>>>>>>>>>>>>>>>UNCONSTRAINED FIT:")

    fit_result = imfit(imagename=file_name, region=f'circle [ [ {peak_x_pixel}pix , {peak_y_pixel}pix] ,{pixel_radius}pix ]', logfile='./LOG_FILES/imfit.log', summary="./TEMP_FILES/results.txt")
    
    #print()
    #print(fit_result['results']['component0'])
    #print()
    #print(fit_result['deconvolved']['component0'])

    return fit_result # dictionary


##############################################################################################################

## GETTING FIT RESULTS

"""
Note for the fit_results dictionary: 

I checked that fit_comp['shape']['direction']['error']['longitude']['value'] and fit_comp['shape']['direction']['error']['latitude']['value'] are the correct values for the errors, by comparing to the summary result text file.

For the synthesized beam:
fit_result['results']['component0']['beam']['beamarcsec']['positionangle']

For the fitted Gaussian component:
fit_result['results']['component0']['shape']['positionangle']

'results' show the source sizes convolved with the beam, while 'deconvolved' can show smaller "physical" sizes
"""


# fit_result is the dictionary of results from the fit
def get_fit_results(fit_result):

    fit_comp = fit_result['results']['component0']
    fit_comp_deconv = fit_result['deconvolved']['component0']


    ## POSITION RESULTS
    print("POSITION RESULTS:")
    ra = fit_comp['shape']['direction']['m0']['value']  # Fitted center X (RA) in rad
    dec = fit_comp['shape']['direction']['m1']['value']  # Fitted center Y (Dec) in rad
    ra_err_arcsec = fit_comp['shape']['direction']['error']['longitude']['value'] # Error on RA in arcseconds
    dec_err_arcsec = fit_comp['shape']['direction']['error']['latitude']['value'] # Error on dec in arcseconds

    # MeerKAT systematic error on position = 1 arcsec
    pos_sys_er_arcsec = 1 # arcsec
    ra_er_arcsec = np.sqrt((ra_err_arcsec)**2 + pos_sys_er_arcsec**2) # if I want the 90% interval error, multiply m0_err_arcsec by 1.645 
    dec_er_arcsec = np.sqrt((dec_err_arcsec)**2 + pos_sys_er_arcsec**2)
    
    print("Central RA [h:m:s]: ", rad_to_hms(ra))
    ra_deg = ra*180/np.pi
    if ra_deg<0: ra_deg+=360
    dec_deg = dec*180/np.pi
    print("Central RA [deg]: ", ra_deg)
    print("Central dec [d:m:s]: ", rad_to_dms(dec))
    print("Central dec [deg]: ", dec_deg)
    print("RA fit error [arcsec]: ", ra_err_arcsec)
    print("RA error [arcsec]: ", ra_er_arcsec)
    print("dec fit error [arcsec]: ", dec_err_arcsec)
    print("dec error [arcsec]: ", dec_er_arcsec)



    ## FITTED GAUSSIAN RESULTS
    fit_major = fit_comp['shape']['majoraxis']['value']    # Observed major axis (in arcseconds)
    fit_minor = fit_comp['shape']['minoraxis']['value']    # Observed minor axis (in arcseconds)
    fit_pa = fit_comp['shape']['positionangle']['value']   # Observed position angle (in degrees)
    print("Fit major [arcsec]: ",fit_major )
    print("Fit minor [arcsec]: ",fit_minor )
    print("PA [deg]: ", fit_pa)


    ## FLUX DENSITY RESULTS
    # Use the integrated flux density result
    flux = fit_comp['flux']['value'][0]
    flux_er = fit_comp['flux']['error'][0]
    
    print()
    print("INTEGRATED FLUX DENSITY RESULTS:")
    print("Integrated flux (results) [Jy]: ", flux)
    print("Integrated flux error (results) [Jy]: ", flux_er)
    print("Integrated flux (deconvolved) [Jy]: ", fit_comp_deconv['flux']['value'][0])
    print("Integrated flux error (deconvolved) [Jy]: ", fit_comp_deconv['flux']['error'][0])

    print()
    print("PEAK FLUX DENSITY RESULTS:")
    try:
        print("Peak flux (results) [Jy/beam]: ", fit_comp['peak']['value']) 
        print("Peak flux error (results) [Jy/beam]: ", fit_comp['peak']['error'])
        print("Peak flux (deconvolved) [Jy/beam]: ", fit_comp_deconv['peak']['value']) 
        print("Peak flux error (deconvolved) [Jy/beam]: ", fit_comp_deconv['peak']['error'])  
    except:
        print("None.")

    
    # Return: 
    # fitted center X (RA) in rad
    # fitted center Y (Dec) in rad
    # error on RA in arcsec (without systematic)
    # error on dec in arcsec (without systematic)
    # observed major axis (in arcseconds)
    # observed minor axis (in arcseconds)
    # observed position angle (in degrees)
    # flux density
    # flux density fit uncertainty
    return ra, dec, ra_err_arcsec, dec_err_arcsec, fit_major, fit_minor, fit_pa, flux, flux_er
    



##############################################################################################################

## PLOT FIT RESULTS


def auto_vmin_vmax(data, lower_percentile=1, upper_percentile=99):
    """
    Calculate robust vmin and vmax based on image data percentiles.

    Parameters:
    - data: 2D numpy array
    - lower_percentile: lower clipping percentile (default: 1%)
    - upper_percentile: upper clipping percentile (default: 99%)

    Returns:
    - (vmin, vmax): Tuple of min and max values for plotting
    """
    finite_data = data[np.isfinite(data)]  # Mask NaNs/Infs if present
    vmin = np.percentile(finite_data, lower_percentile)
    vmax = np.percentile(finite_data, upper_percentile)
    return vmin, vmax


## Show fit on image
# ra_rad, dec_rad, fit_major_asec, fit_minor_asec, fit_pa_deg are the fit parameters for the Gaussian
# reg_size_pix is the square region size in pixels to plot
def plot_fit_results(file_name, ra_rad, dec_rad, fit_major_asec, fit_minor_asec, fit_pa_deg, reg_size_pix=100, draw_pa=False):

    ## Get the necessary file info
    with fits.open(file_name) as f:
        hdu = f[0]
        header = hdu.header

        data = hdu.data[0,0,:,:]
        
        # WCS
        wcs = WCS(header)
        wcsslice = wcs.celestial # = wcs.slice(np.s_[0,0,:,:]) ... just the RA/Dec WCS

        # Get beam dimensions
        bmaj = header['BMAJ'] * 3600  # In degrees... Convert to arcseconds
        bmin = header['BMIN'] * 3600  # In degrees... Convert to arcseconds
        bpa = header['BPA']  # Position angle, in degrees
        pixel_scale = abs(header['CDELT1']) * 3600  # In degrees... Convert to arcseconds

        # Pixel scale above is equivalent to:
        pix_scales = proj_plane_pixel_scales(wcsslice) * 3600.0  # arcsec/pixel
        sx_as, sy_as = float(pix_scales[0]), float(pix_scales[1])
        
    
    
    ## Source position
    # Convert source position from radian tp degrees
    ra_deg = np.degrees(ra_rad)
    dec_deg = np.degrees(dec_rad)
    # Convert source position to pixel coordinates using WCS
    pos = SkyCoord(ra_deg*u.deg, dec_deg*u.deg, frame='icrs')
    fit_x_pix, fit_y_pix =  wcsslice.world_to_pixel(pos) # = wcsslice.world_to_pixel_values(ra_deg, dec_deg)
    
    
    ## Crop the original image
    # Make the centre of the cropped image the source position
    
    # Way 1
    #centre_x, centre_y = int(np.rint(fit_x_pix)), int(np.rint(fit_y_pix))
    #y0 = centre_y - reg_size_pix//2 
    #y1 = centre_y + reg_size_pix//2
    #x0 = centre_x - reg_size_pix//2
    #x1 = centre_x + reg_size_pix//2
    #hdudata_central = data[y0:y1, x0:x1] 
    #cropped_wcs = copy.deepcopy(wcs)  # Create a copy of the WCS object
    #cropped_wcs.wcs.crpix[0] -= x0  # Adjust reference pixel for RA
    #cropped_wcs.wcs.crpix[1] -= y0  # Adjust reference pixel for Dec
    #cropped_wcs = cropped_wcs.slice(np.s_[0,0,:,:])
    # Source position in pixels in the cropped image
    #c_pix_x =  fit_x_pix - x0
    #c_pix_y = fit_y_pix - y0

    # Way 2
    hdu_central = Cutout2D(data, (fit_x_pix, fit_y_pix), size=(reg_size_pix,reg_size_pix), wcs=wcsslice, mode='trim')
    hdudata_central = hdu_central.data
    cropped_wcs = hdu_central.wcs
    c_pix_x, c_pix_y = cropped_wcs.world_to_pixel(pos)
    


    ## Get a good vmin and vmax
    vmin, vmax = auto_vmin_vmax(hdudata_central)
    
    ## Set up the plot
    plt.figure(figsize=(7, 7), dpi=120)
    ax = plt.subplot(projection= cropped_wcs)
    ax.imshow(hdudata_central, origin='lower', cmap="inferno", vmin=vmin, vmax=vmax)
    ax.set_xlabel('Right Ascension (ICRS)')
    ax.set_ylabel('Declination (ICRS)')
    plt.colorbar(ax.images[0], ax=ax)
    
    ## Plot the beam 
    # pa: angle measured relative to the north celestial pole (NCP), turning positive into the direction of the right ascension
    # matplotlib ellipse: Rotation in degrees anti-clockwise, from the positive x-axis
    beam_ellipse = Ellipse(xy=(8, 8), width=bmaj/pixel_scale, height=bmin/pixel_scale, angle=bpa -90, edgecolor='grey', facecolor='grey', linewidth=0.8)
    ax.add_patch(beam_ellipse)
    
    ## Overplot the fitted Gaussian component as an ellipse
    fit_ellipse = Ellipse(xy=(c_pix_x, c_pix_y), width=fit_major_asec / pixel_scale, height=fit_minor_asec / pixel_scale, angle=fit_pa_deg - 90 , edgecolor='green', facecolor='none', linewidth=1.5, linestyle='--')
    ax.add_patch(fit_ellipse)


    if draw_pa:
        angle_rad = np.radians(fit_pa_deg) 
        arrow_length = 3
        dx = -arrow_length * np.sin(angle_rad)  # X component (negative for leftward direction)
        dy = arrow_length * np.cos(angle_rad)  # Y component (upward)
        arrow = FancyArrow(c_pix_x, c_pix_y ,dx, dy, width=0.1, color='blue', alpha=0.7)
        ax.add_patch(arrow)


    # Red cross at the catalogued source position
    src_pos = SkyCoord(source_ra_deg * u.deg, source_dec_deg * u.deg, frame='icrs')
    src_x, src_y = cropped_wcs.world_to_pixel(src_pos)
    ax.plot(src_x, src_y, marker='+', linestyle='None', color='red',
            markersize=12, markeredgewidth=2, zorder=5)

    
    # Show the plot
    plt.show()



def plot_fit_and_residual(ra_rad, dec_rad, fit_major_asec, fit_minor_asec, fit_pa_deg , draw_pa=False):

    ## Open the cropped fit image
    with fits.open('./TEMP_FILES/cropped.fits') as f:
        img_data = f[0].data[0, 0, :, :]
        img_header = f[0].header
        wcs_img_full = WCS(img_header)
        wcs_img = wcs_img_full.celestial 

        bmaj = img_header['BMAJ'] * 3600  # arcsec
        bmin = img_header['BMIN'] * 3600
        bpa = img_header['BPA']
        pixel_scale = abs(img_header['CDELT1']) * 3600

    ## Open the residual image
    with fits.open('./TEMP_FILES/residual.fits') as f:
        res_data = f[0].data[0, 0, :, :]
        res_header = f[0].header
        wcs_res_full = WCS(res_header)
        wcs_res = wcs_res_full.celestial

    ## Source position
    # Convert sky coordinates to pixel position
    ra_deg = np.degrees(ra_rad)
    dec_deg = np.degrees(dec_rad)
    fit_x_pix, fit_y_pix = wcs_img.world_to_pixel_values(ra_deg, dec_deg)
    

    ## Get a good vmin and vmax
    vmin, vmax = auto_vmin_vmax(img_data)

    
    ## Set up the plot
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'projection': wcs_img})
    
    # Plot cropped original image 
    im0 = axs[0].imshow(img_data, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
    axs[0].set_title('Cropped Image with Fit')
    axs[0].set_xlabel('RA')
    axs[0].set_ylabel('Dec')
    fig.colorbar(im0, ax=axs[0], orientation='vertical', fraction=0.045)

    # Plot beam
    beam_ellipse = Ellipse(xy=(8, 8), width=bmaj/pixel_scale, height=bmin/pixel_scale, angle=bpa - 90,edgecolor='grey', facecolor='grey', linewidth=0.8)
    axs[0].add_patch(beam_ellipse)

    # Plot fitted ellipse
    fit_ellipse = Ellipse(xy=(fit_x_pix, fit_y_pix), width=fit_major_asec / pixel_scale, height=fit_minor_asec / pixel_scale, angle=fit_pa_deg - 90, edgecolor='lime', facecolor='none', linewidth=1.5, linestyle='--')
    axs[0].add_patch(fit_ellipse)

    # Draw position angle arrow
    if draw_pa:
        angle_rad = np.radians(fit_pa_deg)
        arrow_length = 3
        dx = -arrow_length * np.sin(angle_rad)
        dy = arrow_length * np.cos(angle_rad)
        arrow = FancyArrow(fit_x_pix, fit_y_pix, dx, dy, width=0.1, color='blue', alpha=0.7)
        axs[0].add_patch(arrow)

    
    ## Plot residual image
    im1 = axs[1].imshow(res_data, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
    axs[1].set_title('Residual Image')
    axs[1].set_xlabel('RA')
    axs[1].set_ylabel('Dec')
    fig.colorbar(im1, ax=axs[1], orientation='vertical', fraction=0.045)

    plt.tight_layout()
    plt.show()




##############################################################################################################

## RUNNER FUNCTIONS


"""
Runner function to run a fit on a fits image. 
"""    
def run_fit(file_name, significance=3, uplims_forced=True, plot_residuals=True, unconstrained_comparison=True):

    print("BEAM INFO:")
    # Get file parameters needed for the fit
    bmaj, bmin, bpa, freq = get_beam_info(file_name)

    print()
    # Calculate pixel equivalents for source position and RMS box
    (source_ra_pix, source_dec_pix), (rms_ra_pix, rms_dec_pix), length_pix = get_pix_coords(file_name, source_ra_deg, source_dec_deg, rmsBox_centre_ra_deg, rmsBox_centre_dec_deg, l_arcsec=120)

    # For the peak flux, use a 5" radius ... 120/24 = 5"
    peak_flux= get_source_peak_flux(file_name, xc_pix=source_ra_pix, yc_pix=source_dec_pix, l_pix = length_pix/24 )

    # Get the rms
    rms = get_rms(file_name, rms_ra_pix, rms_dec_pix, length_pix)
    
    # Determine whether this observation is an upper limit
    if peak_flux< significance*rms: 
        print(f">>>>UPPER LIMIT... Peak flux = {peak_flux} Jy and {significance}*rms = {significance*rms} Jy\n")

        if uplims_forced: 
            print("Running forced aperture fit.")
            fit_result =  constrained_fit(file_name, flux_guess_Jy=peak_flux, major_asec=bmaj, minor_asec=bmin, pa=bpa,  peak_x_pixel=source_ra_pix, peak_y_pixel=source_dec_pix, pixel_radius=60, forced=True)
            ra, dec, ra_err_arcsec, dec_err_arcsec, fit_major, fit_minor, fit_pa, flux, flux_er = get_fit_results(fit_result)
            flux = np.minimum(0, flux)
            ra = np.degrees(ra)
            dec = np.degrees(dec)
            return np.nan, np.nan, flux + significance*rms, freq, rms, ra, dec, ra_err_arcsec, dec_err_arcsec

        
        else: return np.nan, np.nan, significance*rms, freq, rms, ra, dec, ra_err_arcsec, dec_err_arcsec

    
    # If we are at this point, the observation is a detection
    print(f">>>>DETECTION... Peak flux = {peak_flux} Jy and {significance}*rms = {significance*rms} Jy")
    print(f"Peak/rms = {peak_flux/rms}\n")

    # Constrained fit
    fit_result = constrained_fit_with_residual(file_name, flux_guess_Jy=peak_flux, major_asec=bmaj, minor_asec=bmin, pa=bpa, peak_x_pixel=source_ra_pix, peak_y_pixel=source_dec_pix, pixel_radius=60)
    ra, dec, ra_err_arcsec, dec_err_arcsec, fit_major, fit_minor, fit_pa, flux, flux_er = get_fit_results(fit_result)

    # Plot results
    plot_fit_results(file_name, ra, dec, fit_major, fit_minor, fit_pa, reg_size_pix=80, draw_pa=True)
    if plot_residuals: plot_fit_and_residual(ra, dec, fit_major, fit_minor, fit_pa, draw_pa=True)

    ra = np.degrees(ra)
    dec = np.degrees(dec)


    if unconstrained_comparison:
        # Run an unconstrained fit for comparison
        for r in [16, 12]:
            try:
                fit_result = unconstrained_fit(file_name, source_ra_pix, source_dec_pix, pixel_radius=r)
                ra_temp, dec_temp, ra_err_arcsec_temp, dec_err_arcsec_temp, \
                fit_major_temp, fit_minor_temp, fit_pa_temp, flux_temp, flux_er_temp = get_fit_results(fit_result)
        
                plot_fit_results(file_name, ra_temp, dec_temp, fit_major_temp,
                                 fit_minor_temp, fit_pa_temp, reg_size_pix=80, draw_pa=True)
                break  # success: stop trying others
            except Exception as e:
                last_err = e
                print(f"Unconstrained fit failed with pixel_radius={r}: {e}")


    return flux, flux_er, np.nan, freq, rms, ra, dec, ra_err_arcsec, dec_err_arcsec





def fit_all_IDs_runner(IDs= mkt_IDs):

    
    if IDs==mkt_IDs: output_file = output_folder + "meerkat_polkat_results.txt"
    else: output_file = output_folder + f"meerkat_polkat_results_{IDs}.txt"

    # Write header first
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "middle_mjd", "flux", "flux_er", "uplim_flux", "RMS", "RA[deg]", "RA_unc[arcsec]", "dec[deg]", "dec_unc[arcsec]" ])

    for ID in IDs:

        print(f"{ID}:")

        print("FILES:")
        ms_path_pattern = MS_input+ f'{ID}*/{ID}*.ms'
        matching_files = glob.glob(ms_path_pattern)
    
        if not matching_files:
            print(f"No MS match found for ID {ID}")
            continue
    
        ms_file = matching_files[0]
        print("MS file:", ms_file)
    
        mid_MJD, mjd_length = extract_mjd_times(ms_file)
    
        # Match FITS image
        input_fits_pattern = fits_input + f"{ID}/IMAGES/img_{ID}*_A0535-66.ms_pcalmask-MFS-I-image.fits"
        matches = glob.glob(input_fits_pattern)
    
        if not matches:
            print(f"No FITS match found for ID {ID}")
            continue
    
        file_name = matches[0]
        print("FITS file:", file_name)

        print()
        # Run fit
        flux, flux_er, uplim_flux, freq, rms, ra, dec, ra_err_arcsec, dec_err_arcsec = run_fit(file_name, unconstrained_comparison=True)
    
        # Append result to file
        with open(output_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ID, mid_MJD, flux, flux_er, uplim_flux, rms, ra, ra_err_arcsec, dec, dec_err_arcsec])

        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")
        print("--------------------------------------------------------------------------------------------")

        


##############################################################################################################

## SPECTRAL INDEX FUNCTIONALITY


def get_subband_fluxes(ID, n_subbands=16, save=False):
    
    fluxes = []
    fluxes_unc= []
    fluxes_uplims = []
    freqs = []
    
    for i in range(n_subbands):

        print("BAND ", i)

        print("FILES:")
        input_fits_pattern = fits_input + f"{ID}/IMAGES/img_{ID}*A0535-66.ms_pcalmask-{i:04d}-I-image.fits"
        matching_files = glob.glob(input_fits_pattern)
        if matching_files:
            file_name = matching_files[0]
            print(file_name)
        else:
            print("No matching files found.")

        # Get the MJD of the observation
        ms_path_pattern = MS_input+f'{ID}*/{ID}*.ms'
        matching_files = glob.glob(ms_path_pattern)
        if not matching_files:
            print(f"No MS match found for ID {ID}")
            continue
        ms_file = matching_files[0]
        print("MS file:", ms_file)
        mid_MJD, mjd_length = extract_mjd_times(ms_file)

        
        print()
    
        try:
            flux, flux_er, uplim_flux, freq, rms, ra, dec, ra_err_arcsec, dec_err_arcsec = run_fit(file_name, plot_residuals=False, unconstrained_comparison=False)
            print("Results: ", flux, flux_er, uplim_flux, freq )
    
        except: # data all flagged
            flux, flux_er, uplim_flux, freq = np.nan, np.nan, np.nan, np.nan
    
        fluxes.append(flux)
        fluxes_unc.append(flux_er)
        fluxes_uplims.append(uplim_flux)
        freqs.append(freq)

        print("----------")


    if save: 
        output_file = output_folder+ f"meerkat_subband_flux_densities_{ID}.txt"

        # Write header first
        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)

            freqs_str = ",".join(map(str, np.asarray(freqs)))
            writer.writerow(["Frequencies:", freqs_str])
            writer.writerow(["ID", "mid_MJD", "flux", "flux_er", "uplim_flux"])
            fluxes_str = ",".join(map(str, np.asarray(fluxes)))
            fluxes_unc_str = ",".join(map(str, np.asarray(fluxes_unc)))
            fluxes_uplims_str = ",".join(map(str, np.asarray(fluxes_uplims)))
        
            writer.writerow([ID, mid_MJD, fluxes_str, fluxes_unc_str, fluxes_uplims_str])


    return mid_MJD,  np.array(fluxes), np.array(fluxes_unc), np.array(fluxes_uplims), np.array(freqs)


def show_subband_results(freqs, fluxes, fluxes_unc):
    
    plt.figure(figsize=(15,8))
    plt.errorbar(freqs, fluxes, yerr=fluxes_unc, fmt=".")
    plt.xlabel("Frequency [GHz]")
    plt.ylabel("Flux density [Jy]")
    plt.show()
    
    
    plt.figure(figsize=(15,8))
    plt.errorbar(freqs, fluxes, yerr=fluxes_unc, fmt=".")
    plt.xlabel("Frequency [GHz]")
    plt.ylabel("Flux density [Jy]")
    plt.yscale('log')
    plt.xscale('log')
    plt.show()




def get_subband_fluxes_runner(IDs=mkt_IDs):

    output_file = output_folder+  "meerkat_subband_flux_densities.txt"

    # Write header first
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)

        for i, ID in enumerate(IDs):
            print(ID)
    
            mid_MJD, fluxes, fluxes_unc, fluxes_uplims, freqs = get_subband_fluxes(ID)
    
            # write header once
            if i == 0:
                freqs_str = ",".join(map(str, np.asarray(freqs)))
                writer.writerow(["Frequencies:", freqs_str])
                writer.writerow(["ID", "mid_MJD", "flux", "flux_er", "uplim_flux"])

            fluxes_str = ",".join(map(str, np.asarray(fluxes)))
            fluxes_unc_str = ",".join(map(str, np.asarray(fluxes_unc)))
            fluxes_uplims_str = ",".join(map(str, np.asarray(fluxes_uplims)))

            writer.writerow([ID, mid_MJD, fluxes_str, fluxes_unc_str, fluxes_uplims_str])

            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
            print("--------------------------------------------------------------------------------------------")
        

##############################################################################################################



    