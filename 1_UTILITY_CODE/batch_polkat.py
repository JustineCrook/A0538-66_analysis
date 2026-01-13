## Run the following in a screen session in the batch_polkat folder
# screen -r polkat_run
# python runner.py
# sacct -u justine --starttime=2025-10-12 --format=User,JobID,Jobname,partition,state,time,start,end,elapsed,MaxRss,MaxVMSize,nnode,ncpus,nodelist

import os
import glob
from os import path
import json
import time
import subprocess


def wait_for_job(jobid, wait_time_s = 60):
    """Polls squeue until the given jobid is gone."""
    while True:
        try:
            output = subprocess.check_output(f"squeue -j {jobid}", shell=True).decode()
            if str(jobid) not in output or "invalid job id" in output.lower():
                print(f"Job {jobid} finished.")
                break
            else:
                print(f"Waiting for job {jobid} to finish...")
        except subprocess.CalledProcessError:
            break  # Job no longer in queue
        time.sleep(wait_time_s)  # check every wait_time_s seconds


source_name = "A0535-66"
#IDs = ['1738683492','1739131269','1739550674','1740245473']
#IDs = ['1740665469','1741361478','1742131093']
#IDs = ['1742666474'] # issue
#IDs = ['1743177670','1743694273','1744380974', '1745153302']
#IDs = ['1745670971'] # issue
#IDs = [1746352330,	1746882071	,1747401129	,1747991866,1748769632]
#IDs = [1749474067,1749885133, 1750574057]
#IDs = [1751263273]
#IDs = [1751626870]
#IDs = [1752469878]
#IDs = [1753074548, 1753679629]
#IDs = [1754200092]
#IDs = [1754805674,1755316877,1756003587]
#IDs = [1756616474]
#IDs = [1757731574,1759029492,1759635268 ]
IDs = [1760240117]
rootdir = '/idia/raw/xkat/SCI-20230907-RF-01/'

nchannels = 16

for ID in IDs:

	os.chdir("/scratch3/users/justine/A0535/batch_polkat")

	print(f"ID: {ID}")

	folder = f"polkat_{ID}_{nchannels}ch"


	##################################################################################
	## Get the required files

	os.mkdir(folder)
	os.chdir(folder)
	#os.system('git clone -b polkat_casa https://github.com/AKHughes1994/polkat.git')
	os.system('git clone -b polkat_QC_selfcal https://github.com/AKHughes1994/polkat.git')
	os.system(f"ln -s {rootdir}{ID}*/{ID}*.ms") 
	os.system("mv polkat/* .")

	print("\n\nWorking directory: ", os.getcwd()) # in the folder directory


	##################################################################################
	## Edit the config file

	print("\n\nEditing the config file...")
	file_path_config = "./oxkat/config.py"

	  
	# Read the config file
	with open(file_path_config, 'r') as file:
		lines = file.readlines()

	# Replace section between PRE_FIELDS and POLANG_MOD
	start_idx = end_idx = None
	for i, line in enumerate(lines):
		if line.startswith('PRE_FIELDS'):
			start_idx = i
		if start_idx is not None and line.startswith('POLANG_MOD'):
			end_idx = i
			break
	if start_idx is not None and end_idx is not None:
		replacement_block = [
			"PRE_FIELDS = 'A0535-66,J0408-6545,J0521+1638'\n",
			"POLANG_NAME = 'J0521+1638'         # Specify the name of the field you want to use as a Polarization angle calibrator -- 3C138\n",
			"POLANG_DIR  = '05:21:09.890000,+16.38.22.10000' # CASA Format\n",
			"POLANG_MOD  = [1.0, 0.3, -0.05, 0.0]\n"
		]
		lines = lines[:start_idx] + replacement_block + lines[end_idx+1:]
	else:
		print("Couldn't find the specified lines in the config file.")
		exit()

	# Update WSC_IMAGE_CHANNELSOUT line
	for i, line in enumerate(lines):
		if line.strip().startswith('WSC_IMAGE_CHANNELSOUT'):
			lines[i] = f'WSC_IMAGE_CHANNELSOUT = {nchannels}\n'
			break
	# Write updated config back to file
	with open(file_path_config, 'w') as file:
		file.writelines(lines)

	print("Config file updated successfully.")



	##################################################################################
	## Run the scripts

	dir = os.getcwd()
	print("\n\nWorking directory: ", os.getcwd())

	# Step 1
	print("\n\nINFO STEP:")
	subprocess.run("python setups/0_GET_INFO.py idia", shell=True)
	print("RUNNING SUBMIT_INFO_JOB.SH...") # will only run once 0_GET_INFO.py has finished running
	subprocess.run("./submit_info_job.sh", shell=True)
	with open(dir+"/SCRIPTS/kill_info_job.sh") as f: # will run after submit_info_job.sh has been submitted
		line = f.read().strip()
		jobid = line.split()[-1]  # Extract job ID from 'scancel <jobid>'
	wait_for_job(jobid, wait_time_s=60)
	print("FINISHED SUBMIT_INFO_JOB.SH...")


	dir = os.getcwd()
	print("\n\nWorking directory: ", os.getcwd())


	# Step 2
	print("\n\n1GC STEP:")
	subprocess.run("python setups/1GC.py idia", shell=True)
	print("RUNNING SUBMIT_1GC_JOBS.SH...")
	subprocess.run("./submit_1GC_jobs.sh", shell=True)
	with open(dir+"/SCRIPTS/kill_1GC_jobs.sh") as f:
		line = f.read().strip()
		jobid = line.split()[-1]  # Extract job ID from 'scancel <jobid>'
	wait_for_job(jobid, wait_time_s=300)
	print("FINISHED SUBMIT_1GC_JOBS.SH...")


	dir = os.getcwd()
	print("\n\nWorking directory: ", os.getcwd())

	
	# Step 3
	print("\n\n2GC STEP:")
	subprocess.run("python setups/2GC.py idia", shell=True)
	print("RUNNING SUBMIT_2GC_JOBS.SH...")
	subprocess.run("./submit_2GC_jobs.sh", shell=True)
	with open(f"{dir}/SCRIPTS/kill_2GC_jobs_{source_name}.sh") as f:
		line = f.read().strip()
		jobid = line.split()[-1]  # Extract job ID from 'scancel <jobid>'
	wait_for_job(jobid, wait_time_s=300)
	print("FINISHED SUBMIT_2GC_JOBS.SH...")
	
	

	##################################################################################
	## Modify the data/rmsynth/rmsynth_info.json file

	print("\n\nEditing rmsynth_info.json...")
	file_path_rmsynth_config = "./data/rmsynth/rmsynth_info.json"

	json_content = {
		"image_directory": ["IMAGES"],
		"image_identifier": ["pcalmask"],
		"image_suffix": ["image.fits"],
		"image_timing": [False],
		"source_name": ["A0535-66"],
		"source_ulim": [[False]],
		"rms_region": [False],
		"source_pos": [["05:35:40.9970566152,-66.51.53.547559416"]], # previously "05:35:41.10019850,-66.51.53.38263652"
		"pos_coeff": [[[]], [[]]],
		"time0": [[], []]
	}

	with open(file_path_rmsynth_config, 'w') as file:
		json.dump(json_content, file, indent=4)
	print(f"Updated file: {file_path_rmsynth_config}")


	##################################################################################
	## Running the rmsynth step

	dir = os.getcwd()
	print("\n\nWorking directory: ", os.getcwd())

	# Step 4
	subprocess.run("python setups/RMSYNTH.py idia", shell=True)
	print("RUNNING SUBMIT_RMSYNTH_JOBS.SH...")
	subprocess.run("./submit_rmsynth_jobs.sh", shell=True)
	with open(f"{dir}/SCRIPTS/kill_rmsynth_jobs.sh") as f:
		line = f.read().strip()
		jobid = line.split()[-1]  # Extract job ID from 'scancel <jobid>'
	wait_for_job(jobid, wait_time_s=60)

	##################################################################################
	
	print("Finished.")
	

	
