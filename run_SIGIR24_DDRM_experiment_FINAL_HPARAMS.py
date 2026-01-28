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

from DiffusionRecommenders.DDRM_our_interface.DDRMDataReader import DDRMDataReader
from DiffusionRecommenders.DDRM_our_interface.DDRM_RecommenderWrapper import DDRM_RecommenderWrapper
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
                                         backbone_models_states_train,
                                         backbone_models_states_last_test,
                                         output_folder_path,
                                         use_gpu):
    try:
        hyperparameters_dflt = {
            'weight_decay': 1e-4,  # default
            'batch_size': 2048,  # default

            # Diffusion
            'mean_type': 'x0',  # default
            'noise_schedule': 'linear-var',  # default
            'sampling_noise': False,  # default
            'time_emb_size': 10,  # default
            'history_num_per_term': 10,  # default
            'beta_fixed': True,  # default

            # model
            'norm': False,  # default
            'dropout': 0.5,  # default
            'recdims': 64,  # default
            'if_dropout': 0,  # default
            'keep_prob': 0.6,  # default
            'dropout_DNN': 0.5,  # default
            'A_n_fold': 100,  # default
            'A_split': False,  # default

            # BPR
            'drop_rate': 0.2,  # default
            'exponent': 1,  # default
            'num_gradual': 30000,  # default
        }

        for backbone_model in BACKBONE_MODELS:
            # DDRM hyperparameters values available only for ml-1m_noisy
            if dataset_name in ['ml-1m_noisy']:
                if backbone_model in ["LightGCN"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 512,

                        # Diffusion
                        'noise_scale': 1e-2,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 50,
                        'sampling_steps': int(1.25 * 50),

                        # model
                        'rec_model_class': "LightGCN",
                        'dims': "[200,1100]",
                        'n_layers': 2,
                        'act': 'relu',

                        # BPR
                        'alpha': 0.1,
                        'beta': 0,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["MF"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 512,

                        # Diffusion
                        'noise_scale': 1e-4,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 20,
                        'sampling_steps': 25,

                        # model
                        'rec_model_class': "MF",
                        'dims': "[200,1200]",
                        'n_layers': 3,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.4,
                        'beta': 1.0,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["SGL"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 256,

                        # Diffusion
                        'noise_scale': 1e-4,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 30,
                        'sampling_steps': 37,

                        # model
                        'rec_model_class': "SGL",
                        'dims': "[300,1000]",
                        'n_layers': 5,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.2,
                        'beta': 0.3,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                else:
                    raise Exception("Backbone model {} not supported.".format(backbone_model))
            elif dataset_name in ['yelp_noisy']:
                if backbone_model in ["LightGCN"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 512,

                        # Diffusion
                        'noise_scale': 1e-4,
                        'noise_min': 1e-4,
                        'noise_max': 1e-2,
                        'steps': 30,
                        'sampling_steps': int(1.25 * 30),

                        # model
                        'rec_model_class': "LightGCN",
                        'dims': "[200,1000]",
                        'n_layers': 3,
                        'act': 'relu',

                        # BPR
                        'alpha': 0.3,
                        'beta': 0.8,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["MF"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 512,

                        # Diffusion
                        'noise_scale': 1e-3,
                        'noise_min': 1e-4,
                        'noise_max': 1e-2,
                        'steps': 50,
                        'sampling_steps': 1 * 50,

                        # model
                        'rec_model_class': "MF",
                        'dims': "[200,1000]",
                        'n_layers': 3,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.2,
                        'beta': 0.95,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["SGL"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 256,

                        # Diffusion
                        'noise_scale': 1e-4,
                        'noise_min': 1e-3,
                        'noise_max': 1e-2,
                        'steps': 50,
                        'sampling_steps': 50,

                        # model
                        'rec_model_class': "SGL",
                        'dims': "[200,1000]",
                        'n_layers': 2,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.3,
                        'beta': 0.05,
                    }
            elif dataset_name in ['amazon-book_noisy']:
                if backbone_model in ["LightGCN"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 128,

                        # Diffusion
                        'noise_scale': 1e-2,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 50,
                        'sampling_steps': int(1.25 * 50),

                        # model
                        'rec_model_class': "LightGCN",
                        'dims': "[200,1000]",
                        'n_layers': 2,
                        'act': 'relu',

                        # BPR
                        'alpha': 0.5,
                        'beta': 0,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["MF"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 128,

                        # Diffusion
                        'noise_scale': 1e-3,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 3,
                        'sampling_steps': 1 * 3,

                        # model
                        'rec_model_class': "MF",
                        'dims': "[200,600]",
                        'n_layers': 0,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.2,
                        'beta': 0.9,
                    }

                    hyperparameters.update(hyperparameters_dflt.copy())
                elif backbone_model in ["SGL"]:
                    hyperparameters = {
                        'epochs': 1000,
                        'learning_rate': 1e-5,
                        'diff_learning_rate': 1e-3,
                        'test_batch_size': 128,

                        # Diffusion
                        'noise_scale': 1e-4,
                        'noise_min': 1e-4,
                        'noise_max': 1e-3,
                        'steps': 3,
                        'sampling_steps': 1 * 3,

                        # model
                        'rec_model_class': "SGL",
                        'dims': "[300,1000]",
                        'n_layers': 2,
                        'act': 'sigmoid',

                        # BPR
                        'alpha': 0.6,
                        'beta': 0.5,
                    }
            else:
                raise Exception("Dataset {} not supported.".format(dataset_name))

            hyperparameters_dictionary = hyperparameters.copy()
            set_seeds_torch(SEED, use_gpu)
            hyperparameters_dictionary['seed'] = SEED
            DDRM_RecommenderWrapper.RECOMMENDER_NAME = "DDRM-" + backbone_model + "_RecommenderWrapper"
            earlystopping_hyperparameters = {"validation_every_n": 5,
                                             "stop_on_validation": True,
                                             "lower_validations_allowed": 5,  # 30 epochs
                                             "evaluator_object": experiment_configuration.evaluator_validation_earlystopping,
                                             "validation_metric": experiment_configuration.metric_to_optimize,
                                             "epochs_min": 30 + 30,} # 30 epochs_min (no evaluation) + 30 epochs of early-stopping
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
                CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train, backbone_models_states_train[backbone_model]],
                CONSTRUCTOR_KEYWORD_ARGS={"use_gpu": use_gpu, "verbose": True, "use_cython_sampler": True},
                FIT_KEYWORD_ARGS={"temp_file_folder": output_folder_path},
                EARLYSTOPPING_KEYWORD_ARGS=earlystopping_hyperparameters)

            # A copy of the SearchInputRecommenderArgs is needed to specify that the "last" instance will be trained
            # on the union of training and validation data. If earlystopping is used, the "last" instance will be trained for the
            # selected number of epochs. The "last" model will be evaluated on the test data and the results saved in a zip file.
            recommender_input_args_last_test = recommender_input_args.copy()
            recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[0] = experiment_configuration.URM_train_last_test
            recommender_input_args_last_test.CONSTRUCTOR_POSITIONAL_ARGS[1] = backbone_models_states_last_test[backbone_model]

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
        print("On recommender {} Exception {}".format(DDRM_RecommenderWrapper, str(e)))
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

    dataset = DDRMDataReader(dataset_name, data_folder_path)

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
    cutoff_to_optimize = 10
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
                                             dataset.BACKBONE_MODEL_STATE_TRAIN,
                                             dataset.BACKBONE_MODEL_STATE_LAST_TEST,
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
        pass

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
        paper_results_dict = get_paper_results(dataset_name)

        reproduced_algorithm_list, base_algorithm_list = copy_reproduced_metadata_in_baseline_folder(
            [DDRM_RecommenderWrapper],
            this_model_folder_path,
            baseline_folder_path,
            paper_results=paper_results_dict if split_type == "original" else None,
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
            group_by_key=[ALGORITHM_NAME + "-" + backbone + " original earlystopping" for backbone in BACKBONE_MODELS],
            exclude_by_key=[ALGORITHM_NAME + "-" + backbone + " shared checkpoint" for backbone in BACKBONE_MODELS] +
            ["GraphFilterCF W"],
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
            group_by_key=[ALGORITHM_NAME + "-" + backbone + " original earlystopping" for backbone in BACKBONE_MODELS],
            exclude_by_key=[ALGORITHM_NAME + "-" + backbone + " shared checkpoint" for backbone in BACKBONE_MODELS] +
            ["GraphFilterCF W"],
            show_avg_improvements=False
        )

        result_loader.generate_latex_time_statistics(
            result_folder_path + "{}_{}_{}_{}_latex_results.txt".format(ALGORITHM_NAME, dataset_name, split_type,
                                                                        "time"),
            n_evaluation_users=np.sum(np.ediff1d(URM_test.indptr) >= 1),
            group_by_key=[ALGORITHM_NAME + "-" + backbone + " original earlystopping" for backbone in BACKBONE_MODELS],
            table_title=None)



def get_paper_results(dataset_name):
    paper_results_dict = {}
    for backbone_model in BACKBONE_MODELS:
        paper_results = pd.DataFrame(index=[10, 20], columns=['RECALL', 'NDCG'])

        if backbone_model in ["LightGCN"]:
            if dataset_name == 'ml-1m_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0667
                paper_results.loc[10, 'NDCG'] = 0.0508

                paper_results.loc[20, 'RECALL'] = 0.1221
                paper_results.loc[20, 'NDCG'] = 0.0710

            elif dataset_name == 'amazon-book_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0468
                paper_results.loc[10, 'NDCG'] = 0.0273

                paper_results.loc[20, 'RECALL'] = 0.0742
                paper_results.loc[20, 'NDCG'] = 0.0355

            elif dataset_name == 'yelp_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0516
                paper_results.loc[10, 'NDCG'] = 0.0305

                paper_results.loc[20, 'RECALL'] = 0.0870
                paper_results.loc[20, 'NDCG'] = 0.0412

            else:
                paper_results = None

        elif backbone_model in ["MF"]:
            if dataset_name == 'ml-1m_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0477
                paper_results.loc[10, 'NDCG'] = 0.0450

                paper_results.loc[20, 'RECALL'] = 0.0916
                paper_results.loc[20, 'NDCG'] = 0.0601

            elif dataset_name == 'amazon-book_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0249
                paper_results.loc[10, 'NDCG'] = 0.0148

                paper_results.loc[20, 'RECALL'] = 0.0406
                paper_results.loc[20, 'NDCG'] = 0.0196

            elif dataset_name == 'yelp_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0358
                paper_results.loc[10, 'NDCG'] = 0.0217

                paper_results.loc[20, 'RECALL'] = 0.0582
                paper_results.loc[20, 'NDCG'] = 0.0285

            else:
                paper_results = None

        elif backbone_model in ["SGL"]:
            if dataset_name == 'ml-1m_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0698
                paper_results.loc[10, 'NDCG'] = 0.0488

                paper_results.loc[20, 'RECALL'] = 0.1261
                paper_results.loc[20, 'NDCG'] = 0.0739

            elif dataset_name == 'amazon-book_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0535
                paper_results.loc[10, 'NDCG'] = 0.0313

                paper_results.loc[20, 'RECALL'] = 0.0813
                paper_results.loc[20, 'NDCG'] = 0.0396

            elif dataset_name == 'yelp_noisy':
                paper_results.loc[10, 'RECALL'] = 0.0517
                paper_results.loc[10, 'NDCG'] = 0.0312

                paper_results.loc[20, 'RECALL'] = 0.0860
                paper_results.loc[20, 'NDCG'] = 0.0415

            else:
                paper_results = None

        else:
            paper_results = None

        key = "DDRM-" + backbone_model + "_RecommenderWrapper"
        paper_results_dict[key] = paper_results.copy()
    return paper_results_dict



if __name__ == '__main__':
    RECOMMENDER_CLASS = DDRM_RecommenderWrapper
    ALGORITHM_NAME = "DDRM"
    CONFERENCE_NAME = "SIGIR24_FINAL_HPARAMS"
    BACKBONE_MODELS = ["LightGCN", "MF", "SGL"]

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
                        help="Seed", type=int, default=42)

    input_flags = parser.parse_args()
    print(input_flags)
    SEED = input_flags.seed

    torch.multiprocessing.set_start_method("spawn")

    # Reporting only the cosine similarity is enough
    KNN_similarity_to_report_list = ["cosine"]  # , "dice", "jaccard", "asymmetric", "tversky"]

    dataset_list = [("ml-1m_noisy", "original"),
                    ("yelp_noisy", "original"),  # Overlaps # Hyperparameters and embeddings not available
                    ("amazon-book_noisy", "original"),  # Hyperparameters and embeddings not available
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
