#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 19/06/2020

@author: Maurizio Ferrari Dacrema
"""

import multiprocessing, traceback
from functools import partial
import itertools

import pandas as pd
import numpy as np

from Evaluation.Evaluator import EvaluatorHoldout
from Data_manager.data_consistency_check import assert_disjoint_matrices, assert_implicit_data
import HyperparameterTuning.functions_for_parallel_model as functions_for_parallel_model
from Utils.RecommenderInstanceIterator import RecommenderInstanceIterator, RecommenderConfigurationTupleIterator
from HyperparameterTuning.hyperparameter_space_library import ExperimentConfiguration
from HyperparameterTuning.hyperparameter_space_library import runHyperparameterSearch
from HyperparameterTuning.functions_for_parallel_model import _prune_cases_too_long_k0, _prune_cases_too_long_k5, _prune_cases_excessve_ram
from threadpoolctl import threadpool_limits

def _unpack_tuple_and_search(dataset_model_tuple,
                             n_cases = None, resume_from_saved = False, max_total_time = None,
                             metric_to_optimize = None, cutoff_list = None, cutoff_to_optimize = None,
                             ):

    try:

        dataset_class, model_tuple, split_type, k_cores, preprocessing = dataset_model_tuple

        dataSplitter, result_folder_path, data_folder_path, model_folder_path = functions_for_parallel_model._get_data_split_and_folders(dataset_class, split_type, preprocessing, k_cores)

        URM_train, URM_validation, URM_test = dataSplitter.get_holdout_split()
        URM_train_last_test = URM_train + URM_validation

        # Ensure disjoint test-train split
        assert_disjoint_matrices([URM_train, URM_validation, URM_test])

        if preprocessing == "implicit":
            assert_implicit_data([URM_train, URM_validation, URM_test, URM_train_last_test])

        evaluator_validation = EvaluatorHoldout(URM_validation, cutoff_list=cutoff_list)
        evaluator_validation_earlystopping = EvaluatorHoldout(URM_validation, cutoff_list=[cutoff_to_optimize])
        evaluator_test = EvaluatorHoldout(URM_test, cutoff_list=cutoff_list)

        experiment_configuration = ExperimentConfiguration(
            URM_train=URM_train,
            URM_train_last_test=URM_train_last_test,
            ICM_DICT=dataSplitter.get_loaded_ICM_dict(),
            UCM_DICT=dataSplitter.get_loaded_UCM_dict(),
            n_cases=n_cases,
            n_random_starts=int(n_cases / 3),
            resume_from_saved=resume_from_saved,
            save_model="last",
            evaluate_on_test="best",
            evaluator_validation=evaluator_validation,
            KNN_similarity_to_report_list=None,
            evaluator_test=evaluator_test,
            max_total_time=max_total_time,
            evaluator_validation_earlystopping=evaluator_validation_earlystopping,
            metric_to_optimize=metric_to_optimize,
            cutoff_to_optimize=cutoff_to_optimize,
            n_processes=None,
        )

        if model_tuple.ICM_name is not None:
            ICM_UCM_object = experiment_configuration.ICM_DICT[model_tuple.ICM_name]
            ICM_UCM_name = model_tuple.ICM_name
        elif model_tuple.UCM_name is not None:
            ICM_UCM_object = experiment_configuration.UCM_DICT[model_tuple.UCM_name]
            ICM_UCM_name = model_tuple.UCM_name
        else:
            ICM_UCM_object = None
            ICM_UCM_name = None

        with threadpool_limits(limits=4, user_api='blas'):
            runHyperparameterSearch(model_tuple.recommender_class, experiment_configuration,
                                    output_folder_path = model_folder_path,
                                    ICM_UCM_object = ICM_UCM_object,
                                    ICM_UCM_name = ICM_UCM_name,
                                    similarity_type = model_tuple.KNN_similarity,
                                    allow_weighting = True,
                                    allow_bias_URM = False,
                                    allow_bias_ICM = False,
                                    allow_dropout_MF = False)

    except Exception as e:
        print("On Config {} Exception {}".format(dataset_model_tuple, str(e)))
        traceback.print_exc()


def _get_dataset_data(dataset_class, split_type, preprocessing, k_cores, recommender_class_list, KNN_similarity_to_report_list):

    this_cases_list = []

    for split_type_ in split_type:
        for preprocessing_ in preprocessing:
            for k_cores_ in k_cores:

                if preprocessing_ == "implicit" and dataset_class.IS_IMPLICIT:
                    # if preprocessing should be applied, only run the experiment for datasets that were not already implicit
                    print("Dataset {} is already implicit, skipping...".format(dataset_class))
                    continue

                try:
                    dataSplitter, result_folder_path, data_folder_path, model_folder_path = functions_for_parallel_model._get_data_split_and_folders(dataset_class, split_type_, preprocessing_, k_cores_)
                    URM_train, URM_validation, URM_test = dataSplitter.get_holdout_split()
                    URM_all = URM_train + URM_validation + URM_test

                    configuration_iterator = RecommenderConfigurationTupleIterator(recommender_class_list=recommender_class_list,
                                                                                   KNN_similarity_list=KNN_similarity_to_report_list,
                                                                                   ICM_name_list=dataset_class.AVAILABLE_ICM,
                                                                                   UCM_name_list=dataset_class.AVAILABLE_UCM,
                                                                                   )

                    configuration_iterator = list(configuration_iterator)

                    if k_cores_ == 0:
                        configuration_iterator = _prune_cases_too_long_k0(dataset_class, configuration_iterator)
                    elif k_cores_ == 5:
                        configuration_iterator = _prune_cases_too_long_k5(dataset_class, configuration_iterator)

                    configuration_iterator = _prune_cases_excessve_ram(dataset_class, configuration_iterator, URM_all)

                    new_cases_list = [(dataset_class, configuration_tuple, split_type_, k_cores_, preprocessing_) for configuration_tuple in configuration_iterator]
                    this_cases_list.extend(new_cases_list)

                except Exception as e:
                    print("On dataset {} Exception {}".format(dataset_class, str(e)))
                    traceback.print_exc()

    return this_cases_list


def read_data_split_and_search(dataset_list,
                               recommender_class_list,
                               KNN_similarity_to_report_list = [],
                               flag_baselines_tune=False,
                               metric_to_optimize = None,
                               cutoff_to_optimize = None,
                               cutoff_list = None,
                               n_cases = None,
                               max_total_time = None,
                               n_processes = 4,
                               resume_from_saved = True,
                               split_type = None,
                               k_cores = None,
                               preprocessing = None):


    dataset_model_cases_list = []

    if flag_baselines_tune:

        _get_dataset_data_partial = partial(_get_dataset_data,
                                                   split_type=split_type,
                                                   preprocessing=preprocessing,
                                                   k_cores=k_cores,
                                                   recommender_class_list=recommender_class_list,
                                                   KNN_similarity_to_report_list=KNN_similarity_to_report_list)

        if n_processes is None:
            for dataset_class in dataset_list:
                try:
                    new_cases_list = _get_dataset_data_partial(dataset_class)
                    dataset_model_cases_list.extend(new_cases_list)
                except Exception as e:
                    print("On dataset {} Exception {}".format(dataset_class, str(e)))
                    traceback.print_exc()

        else:
            pool = multiprocessing.Pool(processes=n_processes, maxtasksperchild=1)
            result_list = pool.map(_get_dataset_data_partial, dataset_list, chunksize=1)

            pool.close()
            pool.join()

            dataset_model_cases_list = list(itertools.chain(*result_list))

    print("\n\n\n##################################################################################################################################")
    print("############# Identified a total of {} models to optimize.".format(len(dataset_model_cases_list)))
    print("##################################################################################################################################\n\n\n")

    _unpack_tuple_and_search_partial = partial(_unpack_tuple_and_search,
                                               n_cases=n_cases,
                                               resume_from_saved=resume_from_saved,
                                               max_total_time=max_total_time,
                                               metric_to_optimize=metric_to_optimize,
                                               cutoff_list=cutoff_list,
                                               cutoff_to_optimize=cutoff_to_optimize)

    if n_processes is None:
        for dataset_model_tuple in dataset_model_cases_list:
            try:
                _unpack_tuple_and_search_partial(dataset_model_tuple)
            except Exception as e:
                print("On dataset {} Exception {}".format(dataset_model_tuple[0], str(e)))
                traceback.print_exc()

    else:
        pool = multiprocessing.Pool(processes=n_processes, maxtasksperchild=1)
        result_list = pool.map(_unpack_tuple_and_search_partial, dataset_model_cases_list, chunksize=1)

        pool.close()
        pool.join()
