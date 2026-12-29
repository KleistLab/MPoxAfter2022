#!/bin/bash

#SBATCH --job-name=run1_2022
#SBATCH --mail-user=nilsg94@zedat.fu-berlin.de 
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2000M
#SBATCH --qos=standard
#SBATCH --time=200:00:00

python abc_smc.py $((SLURM_ARRAY_TASK_ID*100)) $((SLURM_ARRAY_TASK_ID*100+100)) model2022has run1 --workers=8


