# Diffusion Recommender Models and the Illusion of Progress: A Concerning Study of Reproducibility and a Conceptual Mismatch — Source Code

This repository contains the source code and scripts to reproduce all experiments from the paper:
**_"Diffusion Recommender Models and the Illusion of Progress: A Concerning Study of Reproducibility and a Conceptual Mismatch"_**

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Running Experiments](#running-experiments)
  - [Example](#example)
- [What the Scripts Do](#what-the-scripts-do)
- [Installation](#installation)
  - [Conda](#conda)
  - [Docker](#docker)
- [Output & Results](#output--results)
- [License](#license)

---
<a id="repository-structure"></a>
## Repository Structure

All source codes from the candidate papers are organized in the `DiffusionRecommender` folder.  
For each algorithm, you will find two subfolders:

- **`_github`**  
  Contains the full original repository with minor fixes to ensure proper execution.  
  >⚠️ **_NOTE:_** *Original data splits are provided in compressed format to reduce storage requirements. You must decompress them before running the code.*

- **`_our_interface`**  
  Contains Python wrappers to integrate each algorithm into our evaluation framework.  
  The main class for each algorithm ends with the suffix `Wrapper`.  
  This folder also includes functions for data loading and splitting according to our standardized procedure.

---
<a id="running-experiments"></a>
## Running Experiments

Before running experiments, follow the [Installation](#installation) instructions below.
Each experiment is executed via dedicated scripts named as follows:

```
run_<Conference>_<Algorithm>_experiment.py
```

These scripts accept the following optional parameters:

| Option                        | Description                                                                 | Default |
|-------------------------------|-----------------------------------------------------------------------------|---------|
| `-b`, `--baseline_tune`       | Run baseline hyperparameter search                                          | False   |
| `-a`, `--article_default`     | Train using the original hyperparameters from the paper                     | False   |
| `-c`, `--article_shared_checkpoint` | Evaluate recommendations from the original shared checkpoint (**requires manual download**, see below) | False   |
| `-t`, `--article_tune`        | Run hyperparameter search for the algorithm (*only available for GiffCF*)   | False   |
| `-p`, `--print_results`       | Generate LaTeX tables with the experiment results                           | False   |
| `-s`, `--seed`                | Set a custom random seed                                                    | -       |

<a id="example"></a>
### Example

To run all experiments for **GiffCF** with a custom seed:

```bash
python3 run_SIGIR24_GiffCF_experiment.py -b True -a True -t True -c True -p True -s 1000
```

To execute all experiments using our predefined seeds:

```bash
bash create_splits.sh
bash run_many_seeds.sh
```

>⚠️ **NOTE: Original Checkpoints**
>
>The original model checkpoints are **not included** in this repository due to their large size (several GB in some cases).  
>If you wish to evaluate using the `--article_shared_checkpoint` option, you must manually download the corresponding checkpoint files from the original repositories located in each `_github` folder.
>
>Refer to the README or instructions within each `_github` subfolder for download links or guidelines provided by the original authors.
>
>If you want to skip checkpoint evaluation, omit the `-c True` flag when executing the Python scripts.


>⚠️ **NOTE: Original Data Splits**
>
>Some original datasets contained overlapping interactions, which we removed.  
>The final data splits used in our experiments are stored in the `result_experiments` folder.
>
>️**Note:** The original data splits are provided in compressed format within each `_github` folder to save space. You must decompress them before running any experiment that regenerates data splits.
>
>To **re-run the full pipeline**:
>
>1. Delete the `result_experiments` folder.
>2. Decompress the original data splits from each algorithm's `_github` folder.
>3. If evaluating shared checkpoints, manually download them as described above.

---
<a id="what-the-scripts-do"></a>
## What the Scripts Do

Each experiment script will:

1. Set the specified seed.
2. Load the final data split from `result_experiments/<Conference>/<Algorithm>_<Dataset>/data/data_split`, if available.
3. If not available, load original data, remove overlaps, and save the final split.
4. Perform Bayesian hyperparameter optimization on baselines.
5. Train & test using:
   - Original hyperparameters.
   - The shared checkpoint (if provided).
   - Best hyperparameters found via search.
6. Generate:
   - LaTeX tables of results.
7. Store all outputs in the `result_experiments` folder.

---
<a id="installation"></a>
## Installation
You can install the required environment directly on your local machine, or launch a Docker container to ensure a clean and isolated setup.

<a id="conda"></a>
### Conda
We recommend using Conda to manage your environment.

    > ✅ Tested with Conda 25.3.1, Ubuntu 22.04.4 LTS.

1. Update Conda First

    Before proceeding, ensure that you are using a recent version of Conda.
    Older versions may take a very long time to resolve dependencies or even fail to complete the environment setup. 
    You can update Conda with:
    ```bash
    conda update -n base -c defaults conda
    ```

2. Install the Conda environment:
    ```bash
    conda env create -f environment.yml
    ```

    > ⚠️ **_NOTE:_** The environment requires *CUDA 11.8*.

3. Install system dependencies (for Cython)
    ```bash
    sudo apt install gcc python3-dev
    ```

4. Compile Cython Modules
    ```bash
    conda activate RSFramework-diffusion
    python3 run_compile_all_cython.py
    ```
   *Note: Warnings during compilation are expected.*

<a id="docker"></a>
### Docker
You can also reproduce the environment using Docker, ensuring a consistent and portable setup.
To run docker with a GPU, you first need to install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

1. Build the Docker Image
    From the root of the repository (where the Dockerfile is located):
    ```bash
    sudo docker build -t diffusion-recsys .
    ```
2. Start a Container
    ```bash
    sudo docker run --gpus all -it diffusion-recsys 
    ```
   This launches an interactive session where all dependencies are already installed. 

---
<a id="output-results"></a>
## Output & Results

All experimental outputs, including final datasets, trained models, result tables, and plots, will be saved in the `result_experiments` folder.

---
<a id="license"></a>
## License

This project is licensed under the AGPL-3.0 license. See the [LICENSE](LICENSE) file for details.

---