import os
import traceback

import numpy as np

from Recommenders.DataIO import DataIO
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.GraphBased.GraphFilterCFRecommender import GraphFilterCFRecommender, GraphFilterCF_W_Recommender
from Recommenders.GraphBased.LightGCNRecommender import LightGCNRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender

######################################################################
##########                                                  ##########
##########                  PURE COLLABORATIVE              ##########
##########                                                  ##########
######################################################################
from Recommenders.KNN.UserKNNCFRecommender import UserKNNCFRecommender
from Recommenders.MatrixFactorization.Cython.MatrixFactorization_Cython import MatrixFactorization_BPR_Cython, \
    MatrixFactorization_WARP_Cython, MatrixFactorization_SVDpp_Cython
from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender
from Recommenders.MatrixFactorization.PureSVDRecommender import PureSVDRecommender
from Recommenders.Neural.MultVAE_PyTorch_Recommender import \
    MultVAERecommender_PyTorch_OptimizerMask as MultVAERecommender_PyTorch

######################################################################
##########                                                  ##########
##########                  NON PERSONALIZED                ##########
##########                                                  ##########
######################################################################
from Recommenders.NonPersonalizedRecommender import TopPop, Random, GlobalEffects
from Recommenders.SLIM.Cython.SLIM_BPR_Cython import SLIM_BPR_Cython
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender


def tot_experiments_time():
    tot_time = 0.0
    num_recs = 0
    num_recs_optimization = 0
    for subdir, dirs, files in os.walk("metadata_for_time"):
        if "baselines" in subdir:
            for file in files:
                file_path = os.path.join(subdir, file)
                if file.endswith("_metadata.zip"):# and (not exc in subdir for exc in dirs_to_exclude):
                    try:
                        dataIO = DataIO(subdir)
                        metadata = dataIO.load_data(file)
                        if metadata['algorithm_name_recommender'] not in ["GraphFilterCF_W_Recommender"]:
                            tot_time += metadata["time_on_train_total"]
                            tot_time += metadata["time_on_validation_total"]

                            test_time = 0
                            index = metadata['hyperparameters_best_index']
                            if index is not None:
                                test_time = metadata["time_df"]["test"].iloc[index]
                                if np.isnan(test_time):
                                    test_time = 0
                            else:
                                print("ERROR INDEX:", file_path)
                                raise Exception("INDEX is None")
                            tot_time += test_time

                            num_recs += 1
                            num_recs_optimization += metadata["time_df"].shape[0]
                        if np.isnan(tot_time):
                            print("ERROR:", file_path)
                    except Exception as e:
                        print(file_path, e)
    print("Total Time (h): ", tot_time / 3600, " hours")
    print("Total Time (d): ", tot_time / 3600 / 24, " days")
    print("Total Time (d): ", tot_time / 3600 / 24 / 30, " months")
    print("Total Time (d): ", tot_time / 3600 / 24 / 30 / 12, " years")
    print("Num. Models: ", num_recs)
    print("Num. Models (for optimization): ", num_recs_optimization)




def check_baseline_time_limit():
    global index
    recommender_class_list = [
        # MultVAERecommender,
        MultVAERecommender_PyTorch,
        LightGCNRecommender,
        GraphFilterCF_W_Recommender,
        GraphFilterCFRecommender,
        Random,
        TopPop,
        GlobalEffects,
        IALSRecommender,
        MatrixFactorization_BPR_Cython,
        MatrixFactorization_WARP_Cython,
        MatrixFactorization_SVDpp_Cython,
        # MatrixFactorization_AsySVD_Cython,
        PureSVDRecommender,
        # NMFRecommender,
        EASE_R_Recommender,
        SLIMElasticNetRecommender,
        # MultiThreadSLIM_SLIMElasticNetRecommender,
        SLIM_BPR_Cython,
        # NegHOSLIMRecommender,
        # NegHOSLIMElasticNetRecommender,
        # NegHOSLIMLSQR,
        UserKNNCFRecommender,
        ItemKNNCFRecommender,
        P3alphaRecommender,
        RP3betaRecommender,
        # LightFMCFRecommender,
        # ItemRankRecommender,
        # ItemRankSVDRecommender,
        # ItemRankInferenceRecommender,
        # UserKNNCBFRecommender,  # CB
        # ItemKNNCBFRecommender,  # CB
        # UserKNN_CFCBF_Hybrid_Recommender,  # CB
        # ItemKNN_CFCBF_Hybrid_Recommender,  # CB
        # LightFMUserHybridRecommender,  # CB
        # LightFMItemHybridRecommender,  # CB
    ]  # 36 tot, 5 commented, 6 Content-Based/Hybrid
    for folder in ["SIGIR23", "SIGIR24"]:
        dirs = os.listdir(os.path.join("result_experiments", folder))
        for folder_exp in dirs:
            if os.path.isdir(os.path.join("result_experiments", folder, folder_exp)):
                dataIO = DataIO(os.path.join("result_experiments", folder, folder_exp, "baselines"))

                for index, recommender_model in enumerate(recommender_class_list):
                    try:
                        metadata = dataIO.load_data(file_name=recommender_model.RECOMMENDER_NAME + "_metadata.zip")
                        time_df = metadata["time_df"]
                        too_long_iterations = time_df[time_df["train"] > 2.5 * 24 * 60 * 60]
                        if too_long_iterations.shape[0] > 0:
                            print("[{}/{}] - Model: {}".format(index + 1, len(recommender_class_list),
                                                               recommender_model.RECOMMENDER_NAME + " " + folder_exp))
                            for i in range(too_long_iterations.shape[0]):
                                print(too_long_iterations["train"].iloc[i] / 60 / 60 / 24, " gg")

                    except FileNotFoundError:
                        pass



if __name__ == '__main__':
    tot_experiments_time()
