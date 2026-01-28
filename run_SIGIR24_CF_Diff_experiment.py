#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 28/04/2024

@author: Maurizio Ferrari Dacrema
"""

import argparse
import os
import traceback

import numpy as np
import pandas as pd
import torch

from DiffusionRecommenders.CF_Diff_our_interface.CFDiffDataReader import CFDiffDataReader
from DiffusionRecommenders.CF_Diff_our_interface.CF_Diff_RecommenderWrapper import CF_Diff_RecommenderWrapper
from DiffusionRecommenders.CF_Diff_our_interface.inference import test_shared_model_checkpoint
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from HyperparameterTuning.SearchSingleCase import SearchSingleCase
from HyperparameterTuning.hyperparameter_space_library import ExperimentConfiguration
from Recommenders.DataIO import DataIO
from Utils.ResultFolderLoader import ResultFolderLoader
from Utils.assertions_on_data_for_experiments import assert_implicit_data
from Utils.plot_popularity import plot_popularity_bias, save_popularity_statistics
from data_statistics import save_data_statistics, assert_disjoint_URMs, check_warm_users_overlaps
from diffusion_evaluation_utils import evaluate_on_test_removing_validation_interactions, \
    _article_checkpoint_evaluation, get_best_hyperparams_and_file_name
from optimize_all_baselines import _baseline_tune, copy_reproduced_metadata_in_baseline_folder, OPTIMIZED_BASELINES
from randomness import set_seeds_torch



def _run_algorithm_fixed_hyperparameters(experiment_configuration,
                                         dataset_name,
                                         multi_hop_data_train,
                                         multi_hop_data_train_last_test,
                                         output_folder_path, use_gpu):
    try:
        if dataset_name == 'ML-1M':
            hyperparameters = {
                # Optimizer Hyperparameters
                "epochs": 1000,  # default
                "batch_size": 128,  # default
                "learning_rate": 0.0001,  # default
                "weight_decay": 0.0,  # default
                "sgd_mode": 'adam-w',  # default

                # Diffusion Hyperparameters
                "mean_type": 'x0',  # default
                "noise_schedule": 'linear-var',  # default
                "noise_scale": 0.01,
                "noise_min": 0.001,
                "noise_max": 0.01,
                "steps": 5,
                "reweight": True,  # default
                "sampling_steps": 0,  # default
                "sampling_noise": False,  # default
                "history_num_per_term": 10,  # default
                "beta_fixed": True,  # default

                "norm": False,  # from saved model
                "time_emb_size": 10,  # from saved model
                "time_type": 'cat',  # from saved model

                # Model Hyperparameters
                "d_model": 16,  # from saved model
                "num_heads": 4,  # from saved model
                "num_layers": 2,  # from saved model
                "dropout": 0.5,  # from saved model
                "k": 512,  # from saved model
                "n_hops": 3,
            }
        elif dataset_name == 'yelp2018':
            hyperparameters = {
                # Optimizer Hyperparameters
                "epochs": 1000,  # default
                "batch_size": 128,  # default
                "test_batch_size": 500,  # NEEDED SINCE "torch.OutOfMemoryError: CUDA out of memory."
                "learning_rate": 0.0001,  # default
                "weight_decay": 0.0,  # default
                "sgd_mode": 'adam-w',  # default

                # Diffusion Hyperparameters
                "mean_type": 'x0',  # default
                "noise_schedule": 'linear-var',  # default
                "noise_scale": 0.01,
                "noise_min": 0.001,
                "noise_max": 0.01,
                "steps": 20,
                "reweight": True,  # default
                "sampling_steps": 0,  # default
                "sampling_noise": False,  # default
                "history_num_per_term": 10,  # default
                "beta_fixed": True,  # default

                "norm": False,  # from saved model
                "time_emb_size": 10,  # from saved model
                "time_type": 'cat',  # from saved model

                # Model Hyperparameters
                "d_model": 128,  # from saved model
                "num_heads": 1,  # from saved model
                "num_layers": 2,  # from saved model
                "dropout": 0.5,  # from saved model
                "k": 1300,  # from saved model
                "n_hops": 2,
            }
        elif dataset_name == 'anime':
            hyperparameters = {
                # Optimizer Hyperparameters
                "epochs": 1000,  # default
                "batch_size": 128,  # default
                "test_batch_size": 500,  # NEEDED SINCE "torch.OutOfMemoryError: CUDA out of memory."
                "learning_rate": 0.0001,  # default
                "weight_decay": 0.0,  # default
                "sgd_mode": 'adam-w',  # default

                # Diffusion Hyperparameters
                "mean_type": 'x0',  # default
                "noise_schedule": 'linear-var',  # default
                "noise_scale": 0.003,
                "noise_min": 0.0001,
                "noise_max": 0.01,
                "steps": 10,
                "reweight": True,  # default
                "sampling_steps": 0,  # default
                "sampling_noise": False,  # default
                "history_num_per_term": 10,  # default
                "beta_fixed": True,  # default

                "norm": False,  # from saved model
                "time_emb_size": 10,  # from saved model
                "time_type": 'cat',  # from saved model

                # Model Hyperparameters
                "d_model": 16,  # from saved model
                "num_heads": 1,  # from saved model
                "num_layers": 2,  # from saved model
                "dropout": 0.5,  # from saved model
                "k": 1500,  # from saved model
                "n_hops": 2,
            }
        else:
            raise Exception("dataset {} not supported.".format(dataset_name))

        multi_hop_data_train = multi_hop_data_train[str(hyperparameters["n_hops"])]
        multi_hop_data_train_last_test = multi_hop_data_train_last_test[str(hyperparameters["n_hops"])]

        hyperparameters_dictionary = hyperparameters.copy()
        set_seeds_torch(SEED, use_gpu)
        earlystopping_hyperparameters = {"validation_every_n": 5,
                                         "stop_on_validation": True,
                                         "lower_validations_allowed": 4,  # 20 epochs
                                         "evaluator_object": experiment_configuration.evaluator_validation_earlystopping,
                                         "validation_metric": experiment_configuration.metric_to_optimize,
                                         "epochs_min": 0}
        earlystopping_hyperparameters, hyperparameters_dictionary, output_file_name_root = get_best_hyperparams_and_file_name(
            earlystopping_hyperparameters, hyperparameters_dictionary, output_folder_path,
            RECOMMENDER_CLASS.RECOMMENDER_NAME, SEED)

        # The SearchSingleCase object will train the method and evaluate it, saving all data in a zip folder
        hyperparameterSearch = SearchSingleCase(RECOMMENDER_CLASS,
                                                evaluator_validation=experiment_configuration.evaluator_validation,
                                                evaluator_test=experiment_configuration.evaluator_test)

        # This data structure contains the attributes needed to create an instance of the recommender, additional
        # attributes needed by the fit function but that are not hyperparameters to tune and earlystopping hyperparameters
        recommender_input_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train, multi_hop_data_train],
            CONSTRUCTOR_KEYWORD_ARGS={"use_gpu": use_gpu, "verbose": True},
            FIT_KEYWORD_ARGS={},
            EARLYSTOPPING_KEYWORD_ARGS=earlystopping_hyperparameters)

        # A copy of the SearchInputRecommenderArgs is needed to specify that the "last" instance will be trained
        # on the union of training and validation data. If earlystopping is used, the "last" instance will be trained for the
        # selected number of epochs. The "last" model will be evaluated on the test data and the results saved in a zip file.
        recommender_input_args_last_test = recommender_input_args.copy()
        recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[0] = experiment_configuration.URM_train_last_test
        recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[1] = multi_hop_data_train_last_test

        hyperparameterSearch.search(recommender_input_args,
                                    # recommender_input_args_last_test=recommender_input_args_last_test,
                                    fit_hyperparameters_values=hyperparameters_dictionary,
                                    metric_to_optimize=experiment_configuration.metric_to_optimize,
                                    cutoff_to_optimize=experiment_configuration.cutoff_to_optimize,
                                    output_folder_path=output_folder_path,
                                    output_file_name_root=output_file_name_root,
                                    resume_from_saved=experiment_configuration.resume_from_saved,
                                    save_model=experiment_configuration.save_model,
                                    evaluate_on_test=experiment_configuration.evaluate_on_test,
                                    )

        ################################################################################################
        ######
        ######      PAPER EVALUATION (removed validation interactions even if trained only on the training set)
        ######
        evaluate_on_test_removing_validation_interactions(recommender_class=RECOMMENDER_CLASS,
                                                          experiment_configuration=experiment_configuration,
                                                          recommender_input_args=recommender_input_args,
                                                          output_folder_path=output_folder_path,
                                                          output_file_name_root=output_file_name_root,
                                                          )

    except Exception as e:
        print("On recommender {} Exception {}".format(RECOMMENDER_CLASS, str(e)))
        traceback.print_exc()



def run_this_algorithm_experiment(dataset_name,
                                  flag_baselines_tune=False,
                                  flag_article_default=False,
                                  flag_article_shared_checkpoint=False,
                                  flag_article_tune=False,
                                  flag_print_results=False):
    dataset_name, split_type = dataset_name

    result_folder_path = "result_experiments/{}/{}_{}/".format(CONFERENCE_NAME, ALGORITHM_NAME, dataset_name)
    data_folder_path = result_folder_path + "data/"
    baseline_folder_path = result_folder_path + "baselines/"
    this_model_folder_path = result_folder_path + "this_model/"

    dataset = CFDiffDataReader(dataset_name, data_folder_path)

    print('Current dataset is: {}'.format(dataset_name))

    URM_train = dataset.URM_DICT["URM_train"].copy()
    URM_validation = dataset.URM_DICT["URM_validation"].copy()
    URM_test = dataset.URM_DICT["URM_test"].copy()

    URM_train_last_test = URM_train + URM_validation

    # Ensure IMPLICIT data and disjoint test-train split
    assert_implicit_data([URM_train, URM_validation, URM_test])
    assert_disjoint_URMs(URM_train, URM_validation, URM_test)
    check_warm_users_overlaps(URM_train, URM_validation, URM_test)

    # If directory does not exist, create
    if not os.path.exists(result_folder_path):
        os.makedirs(result_folder_path)

    save_data_statistics(URM_train, URM_validation, URM_test,
                         dataset_name,
                         data_folder_path + "data_statistics_")

    plot_popularity_bias([URM_train + URM_validation, URM_test],
                         ["Training data", "Test data"],
                         data_folder_path + "popularity_plot")

    save_popularity_statistics([URM_train + URM_validation, URM_test],
                               ["Training data", "Test data"],
                               data_folder_path + "popularity_statistics")

    metric_to_optimize = 'RECALL'
    cutoff_to_optimize = 20
    cutoff_list = [5, 10, 20, 30, 40, 50, 100]
    max_total_time = 14 * 24 * 60 * 60  # 14 days
    n_cases = 50
    n_processes = 4

    evaluator_validation = EvaluatorHoldout(URM_validation, cutoff_list=cutoff_list)
    evaluator_validation_earlystopping = EvaluatorHoldout(URM_validation, cutoff_list=[cutoff_to_optimize])
    evaluator_test = EvaluatorHoldout(URM_test, cutoff_list=cutoff_list)

    experiment_configuration = ExperimentConfiguration(
        URM_train=URM_train,
        #URM_train_last_test=URM_train_last_test,
        ICM_DICT=dataset.ICM_DICT,
        UCM_DICT=dataset.UCM_DICT,
        n_cases=n_cases,
        n_random_starts=int(n_cases / 3),
        resume_from_saved=True,
        save_model="best",
        evaluate_on_test="best",
        evaluator_validation=evaluator_validation,
        KNN_similarity_to_report_list=KNN_similarity_to_report_list,
        evaluator_test=evaluator_test,
        max_total_time=max_total_time,
        evaluator_validation_earlystopping=evaluator_validation_earlystopping,
        metric_to_optimize=metric_to_optimize,
        cutoff_to_optimize=cutoff_to_optimize,
        n_processes=n_processes,
    )

    use_gpu = True

    ################################################################################################
    ######
    ######      REPRODUCED ALGORITHM
    ######

    if flag_article_default:
        _run_algorithm_fixed_hyperparameters(experiment_configuration,
                                             dataset_name,
                                             dataset.GUIDANCE_DICT_TRAIN,
                                             dataset.GUIDANCE_DICT_LAST_TEST,
                                             this_model_folder_path,
                                             use_gpu)

    ################################################################################################
    ######
    ######      ARTICLE ALGORITHM TUNE
    ######

    if flag_article_tune:
        pass

    ################################################################################################
    ######
    ######      ARTICLE MODEL CHECKPOINT
    ######

    if flag_article_shared_checkpoint:
        _article_checkpoint_evaluation(RECOMMENDER_CLASS, dataset_name, experiment_configuration,
                                       this_model_folder_path, test_shared_model_checkpoint, use_gpu)

    ################################################################################################
    ######
    ######      BASELINE ALGORITHMS
    ######

    if flag_baselines_tune:
        _baseline_tune(experiment_configuration, baseline_folder_path)

    ################################################################################################
    ######
    ######      PRINT RESULTS
    ######

    if flag_print_results:
        results_key = "result_on_test_no_validation_best_df"
        cutoff_list_res = [10, 20]
        paper_results = get_paper_results(dataset_name)

        reproduced_algorithm_list, base_algorithm_list = copy_reproduced_metadata_in_baseline_folder(
            [RECOMMENDER_CLASS],
            this_model_folder_path,
            baseline_folder_path,
            paper_results=paper_results if split_type == "original" else None,
            baselines_to_print=OPTIMIZED_BASELINES,
            results_key=results_key,
        )

        result_loader = ResultFolderLoader(baseline_folder_path,
                                           base_algorithm_list=base_algorithm_list,
                                           other_algorithm_list=reproduced_algorithm_list,
                                           KNN_similarity_list=KNN_similarity_to_report_list,
                                           ICM_names_list=dataset.ICM_DICT.keys(),
                                           UCM_names_list=dataset.UCM_DICT.keys(),
                                           )

        result_loader.generate_latex_results(
            result_folder_path + "{}_{}_{}_{}_latex_results.txt".format(ALGORITHM_NAME, dataset_name, split_type,
                                                                        "article_metrics"),
            metrics_list=['RECALL', 'NDCG'],
            cutoffs_list=cutoff_list_res,
            table_title=None,
            highlight_best=True,
            results_key=results_key,
            group_by_key=["CF Diff original earlystopping"],
            exclude_by_key=["shared checkpoint", "GraphFilterCF W"],
            show_avg_improvements=False
        )

        result_loader.generate_latex_results(
            result_folder_path + "{}_{}_{}_{}_latex_results.txt".format(ALGORITHM_NAME, dataset_name, split_type,
                                                                        "beyond_accuracy_metrics"),
            metrics_list=["NOVELTY", "DIVERSITY_MEAN_INTER_LIST", "COVERAGE_ITEM", "DIVERSITY_GINI", "SHANNON_ENTROPY"],
            cutoffs_list=cutoff_list,
            table_title=None,
            highlight_best=True,
            results_key=results_key,
            group_by_key=["CF Diff original earlystopping"],
            exclude_by_key=["shared checkpoint", "GraphFilterCF W"],
            show_avg_improvements=False
)

        result_loader.generate_latex_time_statistics(
            result_folder_path + "{}_{}_{}_{}_latex_results.txt".format(ALGORITHM_NAME, dataset_name, split_type,
                                                                        "time"),
            n_evaluation_users=np.sum(np.ediff1d(URM_test.indptr) >= 1),
            group_by_key=["CF Diff original earlystopping"],
            table_title=None)



def get_paper_results(dataset_name):
    paper_results = pd.DataFrame(index=[10, 20], columns=['RECALL', 'NDCG'])
    if dataset_name == 'ML-1M':
        paper_results.loc[10, 'RECALL'] = 0.1077
        paper_results.loc[10, 'NDCG'] = 0.0912

        paper_results.loc[20, 'RECALL'] = 0.1843
        paper_results.loc[20, 'NDCG'] = 0.1176

    elif dataset_name == 'anime':
        paper_results.loc[10, 'RECALL'] = 0.2191
        paper_results.loc[10, 'NDCG'] = 0.5152

        paper_results.loc[20, 'RECALL'] = 0.3155
        paper_results.loc[20, 'NDCG'] = 0.4748

    elif dataset_name == 'yelp2018':
        paper_results.loc[10, 'RECALL'] = 0.0585
        paper_results.loc[10, 'NDCG'] = 0.0368

        paper_results.loc[20, 'RECALL'] = 0.0962
        paper_results.loc[20, 'NDCG'] = 0.0480

    else:
        paper_results = None
    return paper_results



if __name__ == '__main__':
    RECOMMENDER_CLASS = CF_Diff_RecommenderWrapper
    ALGORITHM_NAME = "CFDiff"
    CONFERENCE_NAME = "SIGIR24"

    parser = argparse.ArgumentParser()

    parser.add_argument('-b', '--baseline_tune',
                        help="Baseline hyperparameter search", type=bool, default=False)
    parser.add_argument('-a', '--article_default',
                        help="Train the reproduced model with article hyperparameters", type=bool, default=False)
    parser.add_argument('-c', '--article_shared_checkpoint',
                        help="Load the shared model checkpoint and test it", type=bool, default=False)
    parser.add_argument('-t', '--article_tune',
                        help="Reproduced model hyperparameters search", type=bool, default=False)
    parser.add_argument('-p', '--print_results',
                        help="Print results", type=bool, default=False)
    parser.add_argument('-s', '--seed',
                        help="Seed", type=int, default=1)

    input_flags = parser.parse_args()
    print(input_flags)
    SEED = input_flags.seed

    torch.multiprocessing.set_start_method("spawn")

    # Reporting only the cosine similarity is enough
    KNN_similarity_to_report_list = ["cosine"]  # , "dice", "jaccard", "asymmetric", "tversky"]

    dataset_list = [("ML-1M", "original"),
                    ("anime", "original"),
                    ("yelp2018", "original"),
                    ]

    for dataset_name in dataset_list:
        print("Running dataset: {} {}".format(*dataset_name))
        run_this_algorithm_experiment(dataset_name,
                                      flag_baselines_tune=input_flags.baseline_tune,
                                      flag_article_default=input_flags.article_default,
                                      flag_article_shared_checkpoint=input_flags.article_shared_checkpoint,
                                      flag_article_tune=input_flags.article_tune,
                                      flag_print_results=input_flags.print_results,
                                      )
