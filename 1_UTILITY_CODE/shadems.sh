#!/bin/bash
#SBATCH --job-name=shadems_extra
#SBATCH --time=2:00:00
#SBATCH --partition=Main
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --output=/scratch3/users/justine/A0535/batch_polkat/polkat_1742666474_16ch/LOGS/shadems_extra.log
SECONDS=0
singularity exec /idia/software/containers/polkat-0.1.2.sif shadems --field 'J0408-6545' --xaxis BASELINE --yaxis CORRECTED_DATA:phase:XX --colour-by ANTENNA1 --dir VISPLOTS_NEW  /scratch3/users/justine/A0535/batch_polkat/polkat_1742666474_16ch/1742666474_sdp_l0_1024ch.ms
echo "****ELAPSED "$SECONDS" shadems"