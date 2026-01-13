#!/usr/bin/env bash
#SBATCH --job-name=wsc_deep
#SBATCH --time=12:00:00
#SBATCH --partition=Main
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --output=/scratch3/users/justine/A0535/batch_polkat/LOGS/%x_%j.log

set -euo pipefail


# Run using sbatch script_stacked.sh
# sacct -u justine --starttime=2025-10-24 --format=User,JobID,Jobname,partition,state,time,start,end,elapsed,MaxRss,MaxVMSize,nnode,ncpus,nodelist
# Takes about 6 hours and 140GB

CONTAINER="/idia/software/containers/polkat-0.1.2.sif"
WORKDIR="/scratch3/users/justine/A0535/batch_polkat"         # directory that contains polkat_*_16ch/
OUTDIR="$WORKDIR/DEEP_OUT"                                   # where WSClean outputs go
OUTNAME="deep"                                               # output prefix
DATACOL="CORRECTED_DATA"                                     # or DATA if that’s where vis live

# WSClean imaging params
SIZE_X=4096
SIZE_Y=4096
SCALE="1.1asec"
PADDING=1.3
ROBUST="0.0"
NITER=800000
MGAIN=0.9
AUTOTHRESH=2.5       
AUTOMASK=5.0         
# Optional: only write central cutout
# TRIM_OPTS=(-trim 2560 2560)
# --------------------------------

mkdir -p "$OUTDIR"
cd "$WORKDIR"

# Pass thread env into the container
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS"

# (Sometimes WSClean/aio hits many open files; bump soft limit)
ulimit -n 4096 || true

# Gather MSs
mapfile -t MS_LIST < <(find . -type d -path "./polkat_*_16ch/*1024ch_A0535-66.ms" -print | sort)
if ((${#MS_LIST[@]}==0)); then
  echo "No MS found matching ./polkat_*_16ch/*1024ch_A0535-66.ms" >&2
  exit 2
fi

echo "Found ${#MS_LIST[@]} MS:"
printf '  %s\n' "${MS_LIST[@]}"

# Build WSClean command
WSCLEAN_CMD=(wsclean
  -log-time
  -abs-mem 225
  -parallel-reordering 8
  -parallel-gridding 8
  -name "$OUTDIR/$OUTNAME"
  -size "$SIZE_X" "$SIZE_Y"
  -scale "$SCALE"
  -padding "$PADDING"
  -weight briggs "$ROBUST"
  -pol I
  -gridder wgridder
  -data-column "$DATACOL"
  -multiscale
  -auto-mask "$AUTOMASK"
  -auto-threshold "$AUTOTHRESH"
  -mgain "$MGAIN"
  -niter "$NITER"
)

# Optional central cutout
if [[ ${TRIM_OPTS+x} ]]; then
  WSCLEAN_CMD+=("${TRIM_OPTS[@]}")
fi

# Append MSs
WSCLEAN_CMD+=("${MS_LIST[@]}")

echo
echo "Running inside Singularity:"
printf ' %q' "${WSCLEAN_CMD[@]}"; echo
echo

SECONDS=0
# Bind paths so the container sees your files (adjust if your site needs more binds)
#   --bind /scratch3:/scratch3,/idia:/idia \
singularity exec \
  "$CONTAINER" \
  "${WSCLEAN_CMD[@]}"

echo "****ELAPSED "$SECONDS" WSCLEAN"