#!/bin/bash

#SBATCH --job-name=2ndinf_exp
#SBATCH --mail-user=nilsg94@zedat.fu-berlin.de 
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2000M
#SBATCH --qos=standard
#SBATCH --time=200:00:00

python3 -m scripts.explicit_network_simulator.abc_smc_full_timeline 0 10000 model_2ndinf run2 --input inputs/model_2ndinf_exp/run2.csv --output results/model_2ndinf_exp/ --workers 8


