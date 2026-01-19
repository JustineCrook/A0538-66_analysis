"""
Code to read results from the ./0_DATA folder.
"""

####################################################################################
## IMPORTS

import numpy as np
import pandas as pd
import os
from astropy.time import Time
import sys, yaml, json

####################################################################################
## GET THE REQUIRED PARAMETERS FROM THE YAML FILE

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

input_file = config["paths"]["data"] # ./0_DATA folder


####################################################################################
## AKAP VAST DATA

def get_vast_data():

    file_vast = input_file+"VAST_data.csv"
    df = pd.read_csv(file_vast)
    
    ## Convert time from UTC to MJD 
    times = pd.to_datetime(df["dateobs"], utc=True, errors="coerce")
    times_conv = times.dt.tz_convert("UTC").dt.tz_localize(None)
    mjd = Time(times_conv.tolist(), format="datetime", scale="utc").mjd
    df["MJD"] = mjd
    
    ## Sort by time 
    df = df.sort_values("MJD")

    ## Get the values
    mjds = df["MJD"].values
    flux = df["flux_int"].values
    flux_unc =  yerr=df["flux_int_err"].values
    rms = df["rms_image"].values
    uplim_bool = ~df["detection"].values
    uplim_mask = (uplim_bool == True)
    flux[uplim_mask] = 3*rms[uplim_mask]
    flux_unc[uplim_mask] = rms[uplim_mask] # set uncertainty for the upper limits to be = RMS (this will be the length of the uplim arrows)

    # Alternative, using peak flux densities instead
    #flux = df["flux_peak"].values
    #flux_unc =  yerr=df["flux_peak_err"].values
    #flux = df["flux_peak"].values
    #flux_unc =  yerr=df["flux_peak_err"].values

    # return values in Jy
    return mjds, flux, flux_unc, uplim_bool




####################################################################################

## MEERKAT DATA

def get_meerkat_data(QL=False):
    
    ## Read the text file
    if QL: df = pd.read_csv(input_file+"meerkat_QL_results.txt", skipinitialspace=True)
    else: df = pd.read_csv(input_file+"meerkat_polkat_results.txt", skipinitialspace=True)

    ## Process the dataframe
    df["uplims_bool"] = df["uplim_flux"].notna() # returns True where uplim_flux is not NaN
    mask = df["uplims_bool"] # True for the upper limits
    # For the upper limits, move the value from uplim_flux into flux
    df.loc[mask, "flux"] = df.loc[mask, "uplim_flux"]
    # For the upper limits, set the corresponding flux error to one third of that value
    df.loc[mask, "flux_er"] = df.loc[mask, "uplim_flux"] / 3.0
    
    ## Get the values
    id = df["ID"].values
    mjds = df["middle_mjd"].values
    flux = df["flux"].values # Jy
    flux_unc = df["flux_er"].values # Jy
    uplim = df["uplims_bool"].values 

    # return values in Jy
    return mjds, flux, flux_unc, uplim



def get_meerkat_spec_indexes():

    ## Read the text file
    spec_indexes = np.load(input_file+"meerkat_linmix_spectral_indexes.npz")

    ## Get the values
    mjds_spec = spec_indexes["mid_MJDs"].astype(float)
    spec_ind = spec_indexes["slopes"]
    spec_ind_unc = spec_indexes["slope_errs"]
    
    return mjds_spec, spec_ind, spec_ind_unc



####################################################################################

## ATLAS DATA

def get_atlas_data():
    """
    Get the ATLAS flux densities.
    """ 

    ## Define column names
    columns = ["MJD", "m", "dm", "uJy", "duJy", "F", "err", "chi/N", "RA", "Dec", "x", "y", "maj", "min", "phi", "apfit", "mag5sig", "Sky", "Obs"]
    
    ## Read data into a pandas DataFrame
    file_path = input_file+"optical_ATLAS_data.txt" 
    df = pd.read_csv(file_path, delim_whitespace=True, comment='#', names=columns)
    
    ## Filter data to remove points where duJy > 200 and uJy < 0
    filtered_df = df[(df["duJy"] <= 200) & (df["uJy"]>0)]
    
    ## Extract required columns
    mjds = filtered_df["MJD"].values
    uJy = filtered_df["uJy"].values
    duJy = filtered_df["duJy"].values
    filters = filtered_df["F"].values

    # return values in Jy
    return mjds, uJy*1e-6, duJy*1e-6, filters



def get_atlas_mags():
    """
    Get the ATLAS magnitudes.
    """ 

    ## Define column names
    columns = ["MJD", "m", "dm", "uJy", "duJy", "F", "err", "chi/N", "RA", "Dec", "x", "y", "maj", "min", "phi", "apfit", "mag5sig", "Sky", "Obs"]
    
    ## Read data into a pandas DataFrame
    file_path = input_file+"optical_ATLAS_data.txt" 
    df = pd.read_csv(file_path, delim_whitespace=True, comment='#', names=columns)
    
    ## Filter data to remove points where duJy > 200 and uJy < 0
    filtered_df = df[(df["duJy"] <= 200) & (df["uJy"]>0)]
    
    ## Extract required columns
    mjds = filtered_df["MJD"].values
    mag = filtered_df["m"].values
    dmag = filtered_df["dm"].values
    filters = filtered_df["F"].values


    return mjds, mag, dmag, filters



####################################################################################

## MEERLICHT DATA

def get_meerlicht_data():
    """
    Get the MeerLICHT flux densities.
    """ 

    ## Read data into a pandas DataFrame
    file_path = input_file + "optical_meerlicht_data.csv" 
    df = pd.read_csv(file_path)

    ## Extract required columns
    mjds = df["MJD-OBS"].values
    filters = df["FILTER"].values
    filters = np.array([f[2:3] for f in filters])
    mAB = df["MAG_ZOGY_PLUSREF"].values
    sigma_mAB = df["MAGERR_ZOGY_PLUSREF"].values
    uJy = (3.631e9)*10**(-mAB/2.5)
    duJy = uJy * sigma_mAB * np.log(10) / 2.5 


    # Above, I use the PLUSREF values. An alternative is to use the results without the red added.
    # #filtered_df = df[df["Flux_zogy [μJy]"] > 0]
    #mjds = filtered_df ["MJD"].values
    #uJy = abs(filtered_df ["Flux_zogy [μJy]"].values)
    #duJy = filtered_df ["Fluxerr_zogy [μJy]"].values
    #filters = filtered_df ["Filter"].values 

    # return values in Jy
    return mjds, uJy*1e-6, duJy*1e-6, filters




def get_meerlicht_data_alt():
    """
    Get the MeerLICHT flux densities.
    """ 

    ## Read data into a pandas DataFrame
    file_path = input_file + "optical_meerlicht_data.csv" 
    df = pd.read_csv(file_path)

    ## Extract required columns
    mjds = df["MJD-OBS"].values
    filters = df["FILTER"].values
    filters = np.array([f[2:3] for f in filters])
    mAB = df["MAG_OPT"].values
    sigma_mAB = df["MAGERR_OPT"].values
    uJy = (3.631e9)*10**(-mAB/2.5)
    duJy = uJy * sigma_mAB * np.log(10) / 2.5 

    # return values in Jy
    return mjds, uJy*1e-6, duJy*1e-6, filters





def get_meerlicht_mags():
    """
    Get the MeerLICHT magnitudes.
    """ 

    # Read data into a pandas DataFrame
    file_path = input_file + "optical_meerlicht_data.csv" 
    df = pd.read_csv(file_path)

    mjds = df["MJD-OBS"].values
    filters = df["FILTER"].values
    filters = np.array([f[2:3] for f in filters])
    mAB = df["MAG_ZOGY_PLUSREF"].values
    sigma_mAB = df["MAGERR_ZOGY_PLUSREF"].values

    return mjds, mAB, sigma_mAB, filters


####################################################################################

## SWIFT/XRT DATA

def read_swift_xrt_counts():
    """
    Get the Swift/XRT count rates.
    """ 
    
    file_path = input_file + 'swift_xrt_counts.txt'
    

    ## Initialise lists to hold the columns
    mjds_swift = []
    counts_swift = []
    counts_swift_er_u = []  
    counts_swift_er_l =[]
    uplims_swift =[]
    
    ## Open the file and read the contents
    with open(file_path, 'r') as file:
    
        uplims = False

        ## Process each line in the file
        for line in file:
    
            if line.startswith("#"):
                continue
    
            if not line.strip(): # line is empty
                continue 
    
            if line.startswith("! PC upper limits"):
                uplims=True
                continue
    
            if line.startswith("!"):
                uplims = False
                continue
                
            # Split the line into columns by whitespace and remove blank spaces
            columns = line.split()
            
            # Assign each column to the corresponding variable
            mjds_swift.append(float(columns[0]))  # Convert to float if necessary
            counts_swift.append(float(columns[3]))
            counts_swift_er_u.append(abs(float(columns[4])))
            counts_swift_er_l.append(abs(float(columns[5])))
    
            if uplims: uplims_swift.append(True)
            else: uplims_swift.append(False)
       
            
    ## Convert to numpy arrays
    mjds_swift = np.array(mjds_swift)
    counts_swift = np.array(counts_swift)
    counts_swift_er_u = np.array(counts_swift_er_u)
    counts_swift_er_l = np.array(counts_swift_er_l)
    uplims_swift = np.array(uplims_swift)
    
    ## Sort the data
    index = np.argsort(mjds_swift)
    mjds_swift= mjds_swift[index]
    counts_swift =counts_swift[index]
    counts_swift_er_u = counts_swift_er_u[index]
    counts_swift_er_l = counts_swift_er_l[index]
    uplims_swift =uplims_swift[index]

    return mjds_swift, counts_swift, counts_swift_er_u, counts_swift_er_l, uplims_swift
    



def read_swift_xrt_hr():
    """
    Get the Swift/XRT hardness ratio.
    """ 
    
    file_path =input_file + 'swift_xrt_HR.txt'    

    ## Initialise lists to hold the columns
    mjds_swift_hr = []
    swift_hr = []
    swift_hr_err = []  
    
    ## Open the file and read the contents
    with open(file_path, 'r') as file:
        # Skip the first line
    
        ## Process each line in the file
        for line in file:
    
            if line.startswith("#"):
                continue
    
            if not line.strip(): # line is empty
                continue 

            if line.startswith("!"):
                continue
            
            
            # Split the line into columns by whitespace and remove blank spaces
            columns = line.split()
            
            # Assign each column to the corresponding variable
            mjds_swift_hr.append(float(columns[0]))  # Convert to float if necessary
            swift_hr.append(float(columns[3]))
            swift_hr_err.append(abs(float(columns[4])))

         
    ## Convert to numpy arrays
    mjds_swift_hr = np.array(mjds_swift_hr)
    swift_hr = np.array(swift_hr)
    swift_hr_err = np.array(swift_hr_err)
    
    ## Sort the data
    index = np.argsort(mjds_swift_hr)
    mjds_swift_hr = mjds_swift_hr[index]
    swift_hr = swift_hr[index]
    swift_hr_err = swift_hr_err[index]


    return mjds_swift_hr, swift_hr, swift_hr_err
    



def read_swift_xrt_data():
    """
    Get the Swift/XRT fluxes.
    """ 

    ## Read the text file
    df = pd.read_csv("../0_DATA/swift_XRT_final.txt", sep=None, engine="python")
    
    ## Trim spaces for the column names
    df.columns = [c.strip() for c in df.columns]
    col = {c.lower(): c for c in df.columns}  # case-insensitive lookup

    ## Ignore the upper limits (date_utc is empty)  
    mask = df["date_utc"].notna() & df["date_utc"].astype(str).str.strip().ne("")
    df_filtered = df.loc[mask].copy()
    
    ## Get the required columns
    t_x = df_filtered["t"].to_numpy()
    fx = df_filtered["fx"].to_numpy()
    fx_unc_l = df_filtered["fx_unc_l"].to_numpy()
    fx_unc_u = df_filtered["fx_unc_u"].to_numpy()


    return t_x, fx, fx_unc_l, fx_unc_u



####################################################################################


