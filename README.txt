This is the repository for the paper "Detection of an Extremely Luminous Radio Counterpart to the Be/X-ray Binary A0538–66" (Crook-Mansour et. al 2026).


* 0_DATA:
- Contains results for the optical, X-ray, and radio processing. 

* 1_UTILITY_CODE:

Contains the script used to:
- Create a stacked radio image using data from all the epochs: script_stacked.sh 
- Run polkat in batch for all the epochs (batch_polkat.py)

Contains code to process the radio images:
- Extract flux densities from the radio images, using the parameters in A0535_parameters.yaml: radio_image_processing.py. The results are saved in ./0_DATA.
- Extract spectral indices using flux density results: spectral_index_fitting.py. The results are saved in ./0_DATA. 
- Calculate polarisation upper limits using polarisation constraints: radio_polarisation_uplims.py

Also contains code to process results:
- Read the results from ./0_DATA (read_results.py).
- Run a periodogram analysis on light curves to see if their are any periodicities: periodogram_analysis.py.
- Plot the data: plotting_functions.py

It also contains helper code to:
- Convert coordinates (coordinate_conversions.py), convert between UTC and MJD dates (date_conversions.py)


* 3_MEERKAT_PROCESSING:
- Contains notebooks in which I call functions from ./1_UTILITY_CODE to process the radio images. 

- In the sub-folder EACH_EPOCH, I run CASA imfit on individual epochs.
- In the sub-folder AUTOMATED, I run CASA imfit on all the epochs in an automated fashion. 
- In the sub-folder QUICK_LOOK, I note the results from inspecting the MeerKAT pipeline ("quick-look") image products.


* 4_RESULTS:
- Contains notebooks in which I generate all the plots for the paper, using the results stored in ./DATA and functions in ./1_UTILITY_CODE


* 5_ROUGH_LRLX:
- Contains notebooks where I generate the LrLx plot for the paper. 


* 6_OTHER:
- position.ipynb is where I check the position of the source. 
- calculations.ipynb shows the calculations I conducted to obtain the numerical values in the paper. 
