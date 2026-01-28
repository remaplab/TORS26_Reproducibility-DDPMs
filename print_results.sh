#!/bin/sh
python3 run_SIGIR23_DiffRec_experiment.py --print_results==True
python3 run_SIGIR23_LDiffRec_experiment.py --print_results==True
python3 run_SIGIR23_TDiffRec_experiment.py --print_results==True
python3 run_SIGIR23_LTDiffRec_experiment.py --print_results==True
python3 run_SIGIR24_CF_Diff_experiment.py --print_results==True
python3 run_SIGIR24_GiffCF_experiment.py --print_results==True
python3 run_SIGIR24_DDRM_experiment.py --print_results==True
rsync -am --include='*_latex_results.txt' --include='*/' --exclude='*' ./result_experiments/ ./result_experiments_latex/
cp $(find result_experiments -name "*_latex_results.txt") ./result_experiments_latex/