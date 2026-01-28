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
from skopt.space import Categorical, Integer, Real

from DiffusionRecommenders.GiffCF_our_interface.GiffCFDataReader import GiffCFDataReader
from DiffusionRecommenders.GiffCF_our_interface.GiffCF_RecommenderWrapper import GiffCF_RecommenderWrapper
from DiffusionRecommenders.GiffCF_our_interface.inference import test_shared_model_checkpoint
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchSingleCase import SearchSingleCase
from HyperparameterTuning.hyperparameter_space_library import ExperimentConfiguration
from Utils.ResultFolderLoader import ResultFolderLoader
from Utils.assertions_on_data_for_experiments import assert_implicit_data
from Utils.plot_popularity import plot_popularity_bias, save_popularity_statistics
from data_statistics import save_data_statistics, assert_disjoint_URMs, check_warm_users_overlaps
from diffusion_evaluation_utils import evaluate_on_test_removing_validation_interactions, \
    _article_checkpoint_evaluation, get_best_hyperparams_and_file_name
from optimize_all_baselines import _baseline_tune, copy_reproduced_metadata_in_baseline_folder, OPTIMIZED_BASELINES
from randomness import set_seeds_tensorflow



def _run_algorithm_fixed_hyperparameters(experiment_configuration,
                                         dataset_name,
                                         output_folder_path,
                                         use_gpu):
    try:
        if dataset_name == 'amazon-book_clean':
            hyperparameters = {
                "epochs": 1000,  # from config/amazon.toml
                "embedding_dim": 200,  # from config/amazon.toml
                "activation": 'swish',  # default
                "initializer": 'glorot_uniform',  # default
                "dropout": 0.5,  # default
                "norm_ord": 1,  # default
                "steps": 3,  # from config/amazon.toml
                "t": None,  # default
                "alpha": 1.5,  # from config/amazon.toml
                "ideal_weight": 0.0,  # from config/amazon.toml
                "ideal_cutoff": 200,  # default
                "noise_decay": 1.0,  # from config/amazon.toml
                "noise_scale": 0.0,  # from config/amazon.toml

                "sgd_mode": 'adam',  # default
                "learning_rate": 1e-3,  # from config/amazon.toml
                "weight_decay": 0.0,  # default
                # "sgd_mode2": 'adam',  # default
                # "learning_rate2": 1e-3,  # from config/amazon.toml
                # "weight_decay2": 0.0,  # default
                "batch_size": 100,  # from config/amazon.toml
                "test_batch_size": 100,  # NEEDED SINCE "Cannot use GPU when output.shape[1] * nnz(a) > 2^31"
                "time_embed_dim": 20,  # default
                "mixer_hidden_dim": 2,  # default
            }

            early_stopping = 50
            val_freq = 10
        elif dataset_name == 'ml-1m_clean':
            hyperparameters = {
                "epochs": 1000,  # from config/movielens.toml
                "embedding_dim": 200,  # from config/movielens.toml
                "activation": 'swish',  # default
                "initializer": 'glorot_uniform',  # default
                "dropout": 0.5,  # default
                "norm_ord": 1,  # default
                "steps": 3,  # from config/movielens.toml
                "t": None,  # default
                "alpha": 1.5,  # from config/movielens.toml
                "ideal_weight": 0.0,  # from config/movielens.toml
                "ideal_cutoff": 200,  # default
                "noise_decay": 0.5,  # from config/movielens.toml
                "noise_scale": 0.0,  # from config/movielens.toml

                "sgd_mode": 'adam',  # default
                "learning_rate": 1e-3,  # from config/movielens.toml
                "weight_decay": 0.0,  # default
                # "sgd_mode2": 'adam',  # default
                # "learning_rate2": 1e-3,  # from config/movielens.toml
                # "weight_decay2": 0.0,  # default
                "batch_size": 100,  # from config/movielens.toml
                "time_embed_dim": 20,  # default
                "mixer_hidden_dim": 2,  # default
            }

            early_stopping = 200
            val_freq = 10
        elif dataset_name == 'yelp_clean':
            hyperparameters = {
                "epochs": 1000,  # from config/yelp.toml
                "embedding_dim": 200,  # from config/yelp.toml
                "activation": 'swish',  # default
                "initializer": 'glorot_uniform',  # default
                "dropout": 0.5,  # default
                "norm_ord": 1,  # default
                "steps": 3,  # from config/yelp.toml
                "t": None,  # default
                "alpha": 1.5,  # from config/yelp.toml
                "ideal_weight": 0.2,  # from config/yelp.toml
                "ideal_cutoff": 200,  # default
                "noise_decay": 0.5,  # from config/yelp.toml
                "noise_scale": 0.0,  # from config/yelp.toml

                "sgd_mode": 'adam',  # default
                "learning_rate": 1e-3,  # from config/yelp.toml
                "weight_decay": 0.0,  # default
                # "sgd_mode2": 'adam',  # default
                # "learning_rate2": 1e-3,  # from config/yelp.toml
                # "weight_decay2": 0.0,  # default
                "batch_size": 100,  # from config/yelp.toml
                "time_embed_dim": 20,  # default
                "mixer_hidden_dim": 2,  # default
            }

            early_stopping = 50
            val_freq = 5
        else:
            raise Exception("dataset {} not supported.".format(dataset_name))

        assert early_stopping % val_freq == 0
        patience = int(early_stopping / val_freq)

        hyperparameters_dictionary = hyperparameters.copy()
        set_seeds_tensorflow(SEED)
        earlystopping_hyperparameters = {"validation_every_n": val_freq,
                                         "stop_on_validation": True,
                                         "lower_validations_allowed": patience,  # 20 epochs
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
            CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train],
            CONSTRUCTOR_KEYWORD_ARGS={"use_gpu": use_gpu, "verbose": True},
            FIT_KEYWORD_ARGS={"temp_file_folder": output_folder_path},
            EARLYSTOPPING_KEYWORD_ARGS=earlystopping_hyperparameters)

        # A copy of the SearchInputRecommenderArgs is needed to specify that the "last" instance will be trained
        # on the union of training and validation data. If earlystopping is used, the "last" instance will be trained for the
        # selected number of epochs. The "last" model will be evaluated on the test data and the results saved in a zip file.
        recommender_input_args_last_test = recommender_input_args.copy()
        recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[0] = experiment_configuration.URM_train_last_test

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



def _run_algorithm_tune(experiment_configuration,
                        output_folder_path,
                        use_gpu):
    try:
        set_seeds_tensorflow(SEED)

        # Specify the minimum number of epochs and the earlystopping hyperparameters
        earlystopping_hyperparameters = {"validation_every_n": 5,
                                         "stop_on_validation": True,
                                         "lower_validations_allowed": 20,
                                         "evaluator_object": experiment_configuration.evaluator_validation_earlystopping,
                                         "validation_metric": experiment_configuration.metric_to_optimize,
                                         "epochs_min": 0}

        hyperparameters = {
            "epochs": Categorical([1000]),
            "embedding_dim": Integer(2, 350),
            "activation": Categorical(['swish', 'relu', 'leaky_relu', 'selu']),
            "initializer": Categorical(['glorot_uniform']),
            "dropout": Real(0.0, 0.9),  # 0.5
            "norm_ord": Categorical([1, 2, np.inf]),
            "steps": Integer(1, 100, 'log-uniform'),  # 3
            "t": Categorical([None]),  # it becomes a vector of "steps" integers from 1 to "steps"
            "alpha": Real(0.0, 5.0),
            "ideal_weight": Real(0.0, 1.0),
            "ideal_cutoff": Real(1, experiment_configuration.URM_train.shape[1] - 1),
            "noise_decay": Real(0.01, 1.0, "log-uniform"),
            "noise_scale": Real(1e-9, 1.0, 'log-uniform'),

            "sgd_mode": Categorical(["adam"]),  # 'adam'
            "learning_rate": Real(1e-6, 1e-2, "log-uniform"),
            "weight_decay": Real(1e-6, 1e-3, "log-uniform"),
            # "sgd_mode2": Categorical(["sgd", "adagrad", "adam", "rmsprop"]),
            # "learning_rate2": Real(1e-6, 1e-2, "log-uniform"), #1e-3
            # "weight_decay2": Real(1e-6, 0.0, "log-uniform"), #0.0
            "batch_size": Categorical([64, 128, 256, 512, 1024, 2048]),
            "time_embed_dim": Categorical(np.linspace(2, 40, 20, dtype=int).tolist()),
            "mixer_hidden_dim": Integer(2, 64),
        }

        hyperparameters_range_dictionary = hyperparameters.copy()
        earlystopping_hyperparameters, hyperparameters_range_dictionary, output_file_name_root = get_best_hyperparams_and_file_name(
            earlystopping_hyperparameters, hyperparameters_range_dictionary, output_folder_path,
            RECOMMENDER_CLASS.RECOMMENDER_NAME, SEED, load_best_epochs_only=False, suffix='_hyperopt')

        if len(earlystopping_hyperparameters) > 0:  # early stopping params not empty, optimization not executed yet
            # The SearchBayesianSkopt object will train and optimize the method and evaluate it, saving all data in a zip folder
            hyperparameterSearch = SearchBayesianSkopt(RECOMMENDER_CLASS,
                                                       evaluator_validation=experiment_configuration.evaluator_validation,
                                                       evaluator_test=experiment_configuration.evaluator_test)
            params = {"hyperparameter_search_space": hyperparameters_range_dictionary,
                      "n_cases": experiment_configuration.n_cases,
                      "n_random_starts": experiment_configuration.n_random_starts,
                      "max_total_time": experiment_configuration.max_total_time,
                      }
        else:  # If there is a completed optimization, pick best hyperparams
            # The SearchSingleCase object will train the method and evaluate it, saving all data in a zip folder
            hyperparameterSearch = SearchSingleCase(RECOMMENDER_CLASS,
                                                    evaluator_validation=experiment_configuration.evaluator_validation,
                                                    evaluator_test=experiment_configuration.evaluator_test)
            params = {"fit_hyperparameters_values": hyperparameters_range_dictionary}

        # This data structure contains the attributes needed to create an instance of the recommender, additional
        # attributes needed by the fit function but that are not hyperparameters to tune and earlystopping hyperparameters
        recommender_input_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train],
            CONSTRUCTOR_KEYWORD_ARGS={"use_gpu": use_gpu, "verbose": True},
            FIT_KEYWORD_ARGS={"temp_file_folder": output_folder_path},
            EARLYSTOPPING_KEYWORD_ARGS=earlystopping_hyperparameters)

        # A copy of the SearchInputRecommenderArgs is needed to specify that the "last" instance will be trained
        # on the union of training and validation data. If earlystopping is used, the "last" instance will be trained for the
        # selected number of epochs. The "last" model will be evaluated on the test data and the results saved in a zip file.
        recommender_input_args_last_test = recommender_input_args.copy()
        recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[0] = experiment_configuration.URM_train_last_test

        hyperparameterSearch.search(recommender_input_args,
                                    # recommender_input_args_last_test=recommender_input_args_last_test,
                                    resume_from_saved=experiment_configuration.resume_from_saved,
                                    save_model=experiment_configuration.save_model,
                                    evaluate_on_test=experiment_configuration.evaluate_on_test,
                                    output_folder_path=output_folder_path,
                                    output_file_name_root=output_file_name_root,
                                    metric_to_optimize=experiment_configuration.metric_to_optimize,
                                    cutoff_to_optimize=experiment_configuration.cutoff_to_optimize,
                                    **params)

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



def _run_algorithm_max_memory_hyperparameters(experiment_configuration, this_model_folder_path, use_gpu):
    hyperparameters_test = {
        "epochs": 1000,
        "embedding_dim": 350,
        "activation": 'swish',
        "initializer": 'glorot_uniform',
        "dropout": 0.5,
        "norm_ord": 1,
        "steps": 100,
        "t": None,
        "alpha": 1.5,
        "ideal_weight": 0.0,
        "ideal_cutoff": 0.15,
        "noise_decay": 1.0,
        "noise_scale": 0.0,
        "sgd_mode": 'adam',
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        # "sgd_mode2": 'adam',
        # "learning_rate2": 1e-3,
        # "weight_decay2": 0.0,
        "batch_size": 2048,
        "test_batch_size": 500,
        "time_embed_dim": 40,
        "mixer_hidden_dim": 64,
    }

    set_seeds_tensorflow(SEED)
    earlystopping_hyperparameters = {"validation_every_n": 5,
                                     "stop_on_validation": True,
                                     "lower_validations_allowed": 20,  # 20 epochs
                                     "evaluator_object": experiment_configuration.evaluator_validation_earlystopping,
                                     "validation_metric": experiment_configuration.metric_to_optimize,
                                     "epochs_min": 0}
    hyperparameterSearch = SearchSingleCase(RECOMMENDER_CLASS,
                                            evaluator_validation=experiment_configuration.evaluator_validation,
                                            evaluator_test=experiment_configuration.evaluator_test)
    recommender_input_args = SearchInputRecommenderArgs(
        CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train],
        CONSTRUCTOR_KEYWORD_ARGS={"use_gpu": use_gpu, "verbose": True},
        FIT_KEYWORD_ARGS={"temp_file_folder": this_model_folder_path},
        EARLYSTOPPING_KEYWORD_ARGS=earlystopping_hyperparameters)
    recommender_input_args_last_test = recommender_input_args.copy()
    recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[0] = experiment_configuration.URM_train_last_test

    output_file_name_root = RECOMMENDER_CLASS.RECOMMENDER_NAME + "_TEST"
    hyperparameterSearch.search(recommender_input_args,
                                # recommender_input_args_last_test=recommender_input_args_last_test,
                                fit_hyperparameters_values=hyperparameters_test,
                                metric_to_optimize=experiment_configuration.metric_to_optimize,
                                cutoff_to_optimize=experiment_configuration.cutoff_to_optimize,
                                output_folder_path=this_model_folder_path,
                                output_file_name_root=output_file_name_root,
                                resume_from_saved=experiment_configuration.resume_from_saved,
                                save_model=experiment_configuration.save_model,
                                evaluate_on_test=experiment_configuration.evaluate_on_test,
                                )
    evaluate_on_test_removing_validation_interactions(recommender_class=RECOMMENDER_CLASS,
                                                      experiment_configuration=experiment_configuration,
                                                      recommender_input_args=recommender_input_args,
                                                      output_folder_path=this_model_folder_path,
                                                      output_file_name_root=output_file_name_root,
                                                      )



def run_this_algorithm_experiment(dataset_name,
                                  flag_baselines_tune=False,
                                  flag_article_default=False,
                                  flag_article_shared_checkpoint=False,
                                  flag_article_tune=False,
                                  flag_article_test_ram=False,
                                  flag_print_results=False):
    dataset_name, split_type = dataset_name

    result_folder_path = "result_experiments/{}/{}_{}/".format(CONFERENCE_NAME, ALGORITHM_NAME, dataset_name)
    data_folder_path = result_folder_path + "data/"
    baseline_folder_path = result_folder_path + "baselines/"
    this_model_folder_path = result_folder_path + "this_model/"

    dataset = GiffCFDataReader(dataset_name, data_folder_path)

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

    metric_to_optimize = 'PRECISION_RECALL_MIN_DEN'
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
        # URM_train_last_test=URM_train_last_test,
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
    ######      TEST MAX MEMORY USED
    ######

    if flag_article_test_ram:
        _run_algorithm_max_memory_hyperparameters(experiment_configuration,
                                                  this_model_folder_path,
                                                  use_gpu)

    ################################################################################################
    ######
    ######      REPRODUCED ALGORITHM
    ######

    if flag_article_default:
        _run_algorithm_fixed_hyperparameters(experiment_configuration,
                                             dataset_name,
                                             this_model_folder_path,
                                             use_gpu)

    ################################################################################################
    ######
    ######      ARTICLE ALGORITHM TUNE
    ######

    if flag_article_tune:
        _run_algorithm_tune(experiment_configuration,
                            this_model_folder_path,
                            use_gpu)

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
        group_by_key, paper_results = get_paper_results(dataset_name)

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
            metrics_list=['PRECISION_RECALL_MIN_DEN', 'NDCG', 'MRR'],
            cutoffs_list=cutoff_list_res,
            table_title=None,
            highlight_best=True,
            results_key=results_key,
            exclude_by_key=[ALGORITHM_NAME + " shared checkpoint", "GraphFilterCF W"],
            group_by_key=group_by_key,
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
            group_by_key=group_by_key,
            exclude_by_key=[ALGORITHM_NAME + " shared checkpoint", "GraphFilterCF W"],
            show_avg_improvements=False
        )

        result_loader.generate_latex_time_statistics(
            result_folder_path + "{}_{}_{}_{}_latex_results.txt".format(ALGORITHM_NAME, dataset_name, split_type,
                                                                        "time"),
            n_evaluation_users=np.sum(np.ediff1d(URM_test.indptr) >= 1),
            group_by_key=group_by_key,
            table_title=None)



def get_paper_results(dataset_name):
    paper_results = pd.DataFrame(index=[10, 20], columns=['PRECISION_RECALL_MIN_DEN', 'NDCG', 'MRR'])
    group_by_key = [ALGORITHM_NAME + " original earlystopping"]
    if dataset_name == 'ml-1m_clean':
        paper_results.loc[10, 'PRECISION_RECALL_MIN_DEN'] = 0.1251
        paper_results.loc[10, 'NDCG'] = 0.0962
        paper_results.loc[10, 'MRR'] = 0.1577

        paper_results.loc[20, 'PRECISION_RECALL_MIN_DEN'] = 0.1947
        paper_results.loc[20, 'NDCG'] = 0.1221
        paper_results.loc[20, 'MRR'] = 0.1704

        group_by_key.append(ALGORITHM_NAME + " hyperopt")

    elif dataset_name == 'amazon-book_clean':
        paper_results.loc[10, 'PRECISION_RECALL_MIN_DEN'] = 0.1121
        paper_results.loc[10, 'NDCG'] = 0.0733
        paper_results.loc[10, 'MRR'] = 0.0795

        paper_results.loc[20, 'PRECISION_RECALL_MIN_DEN'] = 0.1528
        paper_results.loc[20, 'NDCG'] = 0.0858
        paper_results.loc[20, 'MRR'] = 0.0842

    elif dataset_name == 'yelp_clean':
        paper_results.loc[10, 'PRECISION_RECALL_MIN_DEN'] = 0.0648
        paper_results.loc[10, 'NDCG'] = 0.0397
        paper_results.loc[10, 'MRR'] = 0.0476

        paper_results.loc[20, 'PRECISION_RECALL_MIN_DEN'] = 0.1063
        paper_results.loc[20, 'NDCG'] = 0.0523
        paper_results.loc[20, 'MRR'] = 0.0527

    else:
        paper_results = None
    return group_by_key, paper_results



if __name__ == '__main__':
    RECOMMENDER_CLASS = GiffCF_RecommenderWrapper
    ALGORITHM_NAME = "GiffCF"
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
    parser.add_argument('-r', '--flag_article_test_ram',
                        help="Test RAM", type=bool, default=False)
    parser.add_argument('-p', '--print_results',
                        help="Print results", type=bool, default=False)
    parser.add_argument('-s', '--seed',
                        help="Seed", type=int, default=98765)

    input_flags = parser.parse_args()
    print(input_flags)
    SEED = input_flags.seed

    torch.multiprocessing.set_start_method("spawn")

    # Reporting only the cosine similarity is enough
    KNN_similarity_to_report_list = ["cosine"]  # , "dice", "jaccard", "asymmetric", "tversky"]

    dataset_list = [("ml-1m_clean", "original"),
                    ("yelp_clean", "original"),
                    ("amazon-book_clean", "original"),
                    ]

    for dataset_name in dataset_list:
        print("Running dataset: {} {}".format(*dataset_name))
        run_this_algorithm_experiment(dataset_name,
                                      flag_baselines_tune=input_flags.baseline_tune,
                                      flag_article_default=input_flags.article_default,
                                      flag_article_shared_checkpoint=input_flags.article_shared_checkpoint,
                                      flag_article_tune=input_flags.article_tune,
                                      flag_print_results=input_flags.print_results,
                                      flag_article_test_ram=input_flags.flag_article_test_ram,
                                      )
