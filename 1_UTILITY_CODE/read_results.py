import numpy as np
import pandas as pd
import os
from astropy.time import Time
import sys, yaml, json

####################################################################################

with open("/users/justine/work/RADIO_REDUCTION_RESULTS/A0535/1_UTILITY_CODE/A0535_parameters.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)   

input_file = config["paths"]["data"]

####################################################################################

## AKAP VAST DATA

def get_vast_data():

    file_vast = input_file+"VAST_data.csv"
    df = pd.read_csv(file_vast)

    # (Optional) keep only forced photometry rows
    # df = df[df["forced"] == True]
    
    # Convert time to MJD 
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    # Astropy expects datetime objects
    times_conv = times.dt.tz_convert("UTC").dt.tz_localize(None)
    mjd = Time(times_conv.tolist(), format="datetime", scale="utc").mjd
    df["MJD"] = mjd
    
    # Sort by time 
    df = df.sort_values("MJD")

    # Only use valid entries
    mask = (df["flux_peak"] > 0)
    mjds = df["MJD"][mask].values
    flux = df["flux_peak"][mask].values
    flux_unc =  yerr=df["flux_peak_err"][mask].values
    uplim = np.zeros(len(mjds), dtype=bool)

    
    return mjds, flux, flux_unc, uplim




####################################################################################

## MEERKAT DATA

def get_meerkat_data(QL=False):
    
    # Read the text file
    if QL: df = pd.read_csv(input_file+"meerkat_QL_results.txt", skipinitialspace=True)
    else: df = pd.read_csv(input_file+"meerkat_polkat_results.txt", skipinitialspace=True)

    ## Process the dataframe
    df["uplims_bool"] = df["uplim_flux"].notna()
    mask = df["uplims_bool"]
    # Move the value from 'uplim_flux' into 'flux'
    df.loc[mask, "flux"] = df.loc[mask, "uplim_flux"]
    # Set the corresponding flux error to one third of that value
    df.loc[mask, "flux_er"] = df.loc[mask, "uplim_flux"] / 3.0
    
    # Assign to individual variables
    ID = df["ID"].values
    mjds = df["middle_mjd"].values
    flux = df["flux"].values # Jy
    flux_unc = df["flux_er"].values # Jy
    uplim = df["uplims_bool"].values 

    return mjds, flux, flux_unc, uplim



def get_meerkat_spec_indexes():

    spec_indexes = np.load(input_file+"meerkat_linmix_spectral_indexes.npz")

    mjds_spec = spec_indexes["mid_MJDs"].astype(float)
    spec_ind = spec_indexes["slopes"]
    spec_ind_unc = spec_indexes["slope_errs"]
    
    return mjds_spec, spec_ind, spec_ind_unc



####################################################################################

## ATLAS DATA

def get_atlas_data():

    # Define column names
    columns = ["MJD", "m", "dm", "uJy", "duJy", "F", "err", "chi/N", "RA", "Dec", "x", "y", "maj", "min", "phi", "apfit", "mag5sig", "Sky", "Obs"]
    
    # Read data into a pandas DataFrame
    file_path = input_file+"optical_ATLAS_data.txt" 
    df = pd.read_csv(file_path, delim_whitespace=True, comment='#', names=columns)
    
    # Filter data to remove points where duJy > 200 and uJy < 0
    filtered_df = df[(df["duJy"] <= 200) & (df["uJy"]>0)]
    
    # Extract required columns
    mjds = filtered_df["MJD"].values
    uJy = filtered_df["uJy"].values
    duJy = filtered_df["duJy"].values
    filters = filtered_df["F"].values


    return mjds, uJy*1e-6, duJy*1e-6, filters




def get_atlas_mags():

    # Define column names
    columns = ["MJD", "m", "dm", "uJy", "duJy", "F", "err", "chi/N", "RA", "Dec", "x", "y", "maj", "min", "phi", "apfit", "mag5sig", "Sky", "Obs"]
    
    # Read data into a pandas DataFrame
    file_path = input_file+"optical_ATLAS_data.txt" 
    df = pd.read_csv(file_path, delim_whitespace=True, comment='#', names=columns)
    
    # Filter data to remove points where duJy > 200 and uJy < 0
    filtered_df = df[(df["duJy"] <= 200) & (df["uJy"]>0)]
    
    # Extract required columns
    mjds = filtered_df["MJD"].values
    mag = filtered_df["m"].values
    dmag = filtered_df["dm"].values
    filters = filtered_df["F"].values


    return mjds, mag, dmag, filters

####################################################################################

## MEERLICHT DATA

def get_meerlicht_data():

    # Read data into a pandas DataFrame
    file_path = input_file + "optical_meerlicht_data.csv" 
    df = pd.read_csv(file_path)


    #filtered_df = df[df["Flux_zogy [μJy]"] > 0]
    #mjds = filtered_df ["MJD"].values
    #uJy = abs(filtered_df ["Flux_zogy [μJy]"].values)
    #duJy = filtered_df ["Fluxerr_zogy [μJy]"].values
    #filters = filtered_df ["Filter"].values


    mjds = df["MJD-OBS"].values
    filters = df["FILTER"].values
    filters = np.array([f[2:3] for f in filters])
    mAB = df["MAG_ZOGY_PLUSREF"].values
    sigma_mAB = df["MAGERR_ZOGY_PLUSREF"].values
    uJy = (3.631e9)*10**(-mAB/2.5)
    duJy = uJy * sigma_mAB * np.log(10) / 2.5 

    return mjds, uJy*1e-6, duJy*1e-6, filters



def get_meerlicht_mags():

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

## SWIFT DATA

def read_swift_xrt_data():
    
    file_path = input_file + 'swift_xrt_counts.txt'
    

    # Initialise lists to hold the columns
    mjds_swift = []
    counts_swift = []
    counts_swift_er_u = []  
    counts_swift_er_l =[]
    uplims_swift =[]
    
    # Open the file and read the contents
    with open(file_path, 'r') as file:
        # Skip the first line
    
        uplims = False
        # Process each line in the file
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
       
            
    # Convert to numpy arrays
    mjds_swift = np.array(mjds_swift)
    counts_swift = np.array(counts_swift)
    counts_swift_er_u = np.array(counts_swift_er_u)
    counts_swift_er_l = np.array(counts_swift_er_l)
    uplims_swift = np.array(uplims_swift)
    
    
    index = np.argsort(mjds_swift)
    mjds_swift= mjds_swift[index]
    counts_swift =counts_swift[index]
    counts_swift_er_u = counts_swift_er_u[index]
    counts_swift_er_l = counts_swift_er_l[index]
    uplims_swift =uplims_swift[index]

    return mjds_swift, counts_swift, counts_swift_er_u, counts_swift_er_l, uplims_swift
    


def read_swift_xrt_hr():
    
    file_path =input_file + 'swift_xrt_HR.txt'    

    # Initialise lists to hold the columns
    mjds_swift_hr = []
    swift_hr = []
    swift_hr_err = []  
    
    # Open the file and read the contents
    with open(file_path, 'r') as file:
        # Skip the first line
    
        # Process each line in the file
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

       
            
    # Convert to numpy arrays
    mjds_swift_hr = np.array(mjds_swift_hr)
    swift_hr = np.array(swift_hr)
    swift_hr_err = np.array(swift_hr_err)
    
    
    index = np.argsort(mjds_swift_hr)
    mjds_swift_hr = mjds_swift_hr[index]
    swift_hr = swift_hr[index]
    swift_hr_err = swift_hr_err[index]


    return mjds_swift_hr, swift_hr, swift_hr_err
    




