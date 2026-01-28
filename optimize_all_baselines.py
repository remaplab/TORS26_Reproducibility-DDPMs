#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 17/12/2022

@author: Maurizio Ferrari Dacrema
"""

import os
import shutil
import traceback
from collections import namedtuple
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

from HyperparameterTuning.hyperparameter_space_library import getHyperparameterSpace, runHyperparameterSearch
from Recommenders.BaseCBFRecommender import BaseItemCBFRecommender, BaseUserCBFRecommender
from Recommenders.DataIO import DataIO
# import mkl
from Recommenders.Recommender_import_list import *
from diffusion_evaluation_utils import evaluate_on_test_removing_validation_interactions

OPTIMIZED_BASELINES = [
    Random,
    TopPop,
    GlobalEffects,
    None,
    UserKNNCFRecommender,
    ItemKNNCFRecommender,
    P3alphaRecommender,
    RP3betaRecommender,
    GraphFilterCFRecommender,
    GraphFilterCF_W_Recommender,
    None,
    EASE_R_Recommender,
    SLIM_BPR_Cython,
    SLIMElasticNetRecommender,
    #MultiThreadSLIM_SLIMElasticNetRecommender,
    #NegHOSLIMRecommender,
    #NegHOSLIMElasticNetRecommender,
    #NegHOSLIMLSQR,
    # MatrixFactorization_AsySVD_Cython,
    MatrixFactorization_BPR_Cython,
    MatrixFactorization_WARP_Cython,
    MatrixFactorization_SVDpp_Cython,
    PureSVDRecommender,
    #NMFRecommender,
    IALSRecommender,
    #LightFMCFRecommender,
    #ItemRankRecommender,
    #ItemRankSVDRecommender,
    #ItemRankInferenceRecommender,
    # MultVAERecommender,
    MultVAERecommender_PyTorch,
    LightGCNRecommender,
    #None,
    #ItemKNNCBFRecommender,
    #UserKNNCBFRecommender,
    #None,
    #ItemKNN_CFCBF_Hybrid_Recommender,
    #UserKNN_CFCBF_Hybrid_Recommender,
    #LightFMItemHybridRecommender,
    #LightFMUserHybridRecommender,
]



def set_affinity_on_worker():
    """When a new worker process is created, the affinity is set to all CPUs"""
    print("I'm the process %d, setting affinity to all CPUs." % os.getpid())
    os.system("taskset -p 0xffffffff %d" % os.getpid())



def _get_model_list(recommender_class_list, KNN_similarity_list, ICM_dict, UCM_dict):
    recommender_class_list = recommender_class_list.copy()

    # Model list format: recommender class, KNN heuristic, ICM/UCM name, ICM/UCM matrix
    model_list = []

    for recommender_class in recommender_class_list:

        if issubclass(recommender_class, BaseItemCBFRecommender):
            for ICM_name, ICM_object in ICM_dict.items():
                if recommender_class in [ItemKNNCBFRecommender, ItemKNN_CFCBF_Hybrid_Recommender]:
                    for KNN_similarity in KNN_similarity_list:
                        model_list.append((recommender_class, KNN_similarity, ICM_name, ICM_object))
                else:
                    model_list.append((recommender_class, None, ICM_name, ICM_object))

        elif issubclass(recommender_class, BaseUserCBFRecommender):
            for UCM_name, UCM_object in UCM_dict.items():
                if recommender_class in [UserKNNCBFRecommender, UserKNN_CFCBF_Hybrid_Recommender]:
                    for KNN_similarity in KNN_similarity_list:
                        model_list.append((recommender_class, KNN_similarity, UCM_name, UCM_object))
                else:
                    model_list.append((recommender_class, None, UCM_name, UCM_object))


        else:
            if recommender_class in [ItemKNNCFRecommender, UserKNNCFRecommender]:
                for KNN_similarity in KNN_similarity_list:
                    model_list.append((recommender_class, KNN_similarity, None, None))

            else:
                model_list.append((recommender_class, None, None, None))

    return model_list



def _optimize_single_model(model_tuple, experiment_configuration, model_folder_path="result_experiments/"):
    try:

        recommender_class, KNN_similarity, ICM_UCM_name, ICM_UCM_object = model_tuple

        runHyperparameterSearch(recommender_class=recommender_class,
                                experiment_configuration=experiment_configuration,
                                output_folder_path=model_folder_path,
                                ICM_UCM_object=ICM_UCM_object,
                                ICM_UCM_name=ICM_UCM_name,
                                similarity_type=KNN_similarity,
                                allow_weighting=True,
                                )

        ################################################################################################
        ######
        ######      PAPER EVALUATION (removed validation interactions even if trained only on the training set)
        ######
        _, recommender_input_args, _ = getHyperparameterSpace(
            recommender_class,
            experiment_configuration,
            ICM_UCM_object, KNN_similarity,
            allow_weighting=True
        )

        recommender_name_full = "{}{}{}".format(recommender_class.RECOMMENDER_NAME,
                                                "_{}".format(ICM_UCM_name) if ICM_UCM_name is not None else "",
                                                "_{}".format(KNN_similarity) if KNN_similarity is not None else "")

        evaluate_on_test_removing_validation_interactions(recommender_class=recommender_class,
                                                          experiment_configuration=experiment_configuration,
                                                          recommender_input_args=recommender_input_args,
                                                          output_folder_path=model_folder_path,
                                                          output_file_name_root=recommender_name_full,
                                                          )

    except Exception as e:
        print("On CBF recommender {} Exception {}".format(model_tuple[0], str(e)))
        traceback.print_exc()



def _baseline_tune(experiment_configuration, output_folder_path):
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
        #MatrixFactorization_AsySVD_Cython,
        PureSVDRecommender,
        #NMFRecommender,
        EASE_R_Recommender,
        SLIMElasticNetRecommender,
        #MultiThreadSLIM_SLIMElasticNetRecommender,
        SLIM_BPR_Cython,
        #NegHOSLIMRecommender,
        #NegHOSLIMElasticNetRecommender,
        #NegHOSLIMLSQR,
        UserKNNCFRecommender,
        ItemKNNCFRecommender,
        P3alphaRecommender,
        RP3betaRecommender,
        #LightFMCFRecommender,
        #ItemRankRecommender,
        #ItemRankSVDRecommender,
        #ItemRankInferenceRecommender,
        #UserKNNCBFRecommender,  # CB
        #ItemKNNCBFRecommender,  # CB
        #UserKNN_CFCBF_Hybrid_Recommender,  # CB
        #ItemKNN_CFCBF_Hybrid_Recommender,  # CB
        #LightFMUserHybridRecommender,  # CB
        #LightFMItemHybridRecommender,  # CB
    ]  # 36 tot, 5 commented, 6 Content-Based/Hybrid

    model_cases_list = _get_model_list(recommender_class_list,
                                       experiment_configuration.KNN_similarity_to_report_list,
                                       experiment_configuration.ICM_DICT,
                                       experiment_configuration.UCM_DICT)

    _optimize_single_model_partial = partial(_optimize_single_model,
                                             experiment_configuration=experiment_configuration,
                                             model_folder_path=output_folder_path)

    #mkl.set_num_threads(4)

    pool = Pool(processes=experiment_configuration.n_processes,
                maxtasksperchild=1)  #, initializer=set_affinity_on_worker)
    resultList = pool.map(_optimize_single_model_partial, model_cases_list, chunksize=1)

    pool.close()
    pool.join()



def copy_reproduced_metadata_in_baseline_folder(recommender_classes, this_model_folder_path, baseline_folder_path,
                                                paper_results=None, baselines_to_print=None,
                                                results_key="result_on_last"):
    """
    @param: recommender_classes: list of Recommender classes (if a recommender has multiple variants and you want to
    display them in the same table)
    @param: this_model_folder_path: folder path where reproduced models are saved
    @param: baseline_folder_path: folder path where baselines are saved
    @param: paper_results: dictionary where keys are models names and values are the results DataFrames. The method
    accepts also only one DataFrame if the model in the paper is only one
    """
    # Use named tuple because the object used to read results expects the field RECOMMENDER_NAME to be available
    recommender_tuples = {recommender_class.RECOMMENDER_NAME: namedtuple(str(recommender_class.RECOMMENDER_NAME).replace(
        "-", ""), "RECOMMENDER_NAME") for recommender_class in recommender_classes}

    other_algorithm_list = []

    os.makedirs(this_model_folder_path, exist_ok=True)
    # Copy results of reproduced paper to allow the creation of the result table
    for file in os.listdir(this_model_folder_path):
        if file.endswith("metadata.zip"):
            try:
                shutil.copyfile("{}/{}".format(this_model_folder_path, file),
                                "{}/{}".format(baseline_folder_path, file))
                dataIO = DataIO(this_model_folder_path)
                alg_name = dataIO.load_data(file)['algorithm_name_recommender']
                if alg_name not in recommender_tuples.keys():
                    alg_name = list(recommender_tuples.keys())[0]  # first variant
                other_algorithm_list.append(recommender_tuples[alg_name](file.replace("_metadata.zip", "")))
            except FileNotFoundError:
                pass

    try:
        for recommender_class in recommender_classes:
            shutil.copyfile(
                "{}/{}/{}_metadata.zip".format(this_model_folder_path, "hyperopt", recommender_class.RECOMMENDER_NAME),
                "{}/{}_metadata.zip".format(baseline_folder_path, recommender_class.RECOMMENDER_NAME + "_hyperopt"))
            other_algorithm_list.append(recommender_tuples[recommender_class.RECOMMENDER_NAME](recommender_class.RECOMMENDER_NAME + "_hyperopt"))
    except FileNotFoundError:
        pass

    if paper_results is not None:
        if not isinstance(paper_results, dict):
            paper_results = {recommender_class.RECOMMENDER_NAME: paper_results}

        dataIO = DataIO(baseline_folder_path)
        baselines_to_print = baselines_to_print.copy()
        baselines_to_print.extend([None])

        for paper_results_key, paper_results_value in paper_results.items():
            data_dict_to_save = {
                results_key: paper_results_value,
                "time_df": pd.DataFrame(columns=["train", "validation", "test"], index=np.arange(1)),
                "hyperparameters_best_index": None,
            }

            label = "{}_paper".format(paper_results_key)
            dataIO.save_data(label + "_metadata.zip", data_dict_to_save=data_dict_to_save)

            if paper_results_key not in recommender_tuples.keys():
                baselines_to_print.extend([recommender_tuples[list(recommender_tuples.keys())[0]](label)])
            else:
                baselines_to_print.extend([recommender_tuples[paper_results_key](label)])

    other_algorithm_list.sort(key=lambda x: x.RECOMMENDER_NAME)
    #baselines_to_print.sort(key=lambda x: x.RECOMMENDER_NAME)

    return other_algorithm_list, baselines_to_print
