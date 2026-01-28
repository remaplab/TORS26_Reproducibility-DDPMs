#!/bin/bash

python3 run_SIGIR24_GiffCF_experiment.py -b True -a True -t True -p True
python3 run_SIGIR24_CF_Diff_experiment.py -b True -a True -p True
python3 run_SIGIR24_DDRM_experiment.py -b True -a True -p True
python3 run_SIGIR23_DiffRec_experiment.py -b True -a True -p True
python3 run_SIGIR23_LDiffRec_experiment.py -b True -a True -p True
python3 run_SIGIR23_LTDiffRec_experiment.py -b True -a True -p True
python3 run_SIGIR23_TDiffRec_experiment.py -b True -a True -p True
python3 run_SIGIR23_DiffRec_experiment_FINAL_HPARAMS.py -b True -a True -p True
python3 run_SIGIR23_LDiffRec_experiment_FINAL_HPARAMS.py -b True -a True -p True
python3 run_SIGIR23_LTDiffRec_experiment_FINAL_HPARAMS.py -b True -a True -p True
python3 run_SIGIR24_DDRM_experiment_FINAL_HPARAMS.py -b True -a True -p True


for SEED in 1 42 12345 1000 98765 73 512 654 2468 3957
  do
    python3 run_SIGIR24_GiffCF_experiment.py -a True -s $SEED
    python3 run_SIGIR24_CF_Diff_experiment.py -a True -s $SEED
    python3 run_SIGIR24_DDRM_experiment.py -a True -s $SEED
    python3 run_SIGIR23_DiffRec_experiment.py -a True -s $SEED
    python3 run_SIGIR23_LDiffRec_experiment.py -a True -s $SEED
    python3 run_SIGIR23_LTDiffRec_experiment.py -a True -s $SEED
    python3 run_SIGIR23_TDiffRec_experiment.py -a True -s $SEED
    python3 run_SIGIR23_DiffRec_experiment_FINAL_HPARAMS.py -a True -s $SEED
    python3 run_SIGIR23_LDiffRec_experiment_FINAL_HPARAMS.py -a True -s $SEED
    python3 run_SIGIR23_LTDiffRec_experiment_FINAL_HPARAMS.py -a True -s $SEED
    python3 run_SIGIR24_DDRM_experiment_FINAL_HPARAMS.py -a True -s $SEED
  done