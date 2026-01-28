#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 19/06/2020

@author: Maurizio Ferrari Dacrema
"""

from argparse import ArgumentParser

import torch

from Recommenders.Recommender_import_list import *
from Data_manager import *
from HyperparameterTuning.hyperparameter_space_library import ExperimentConfiguration

import os
from Data_manager.DataSplitter_Holdout import DataSplitter_Holdout
from Utils.RecommenderInstanceIterator import RecommenderConfigurationTupleIterator
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.functions_for_parallel_model import _unpack_tuple_and_search
import multiprocessing, traceback
from functools import partial



def read_data_split_and_search(dataset_class):
    """
    This function provides a simple example on how to tune parameters of a given algorithm

    The BayesianSearch object will save:
        - A .txt file with all the cases explored and the recommendation quality
        - A _best_model file which contains the trained model and can be loaded with recommender.load_model()
        - A _best_parameter file which contains a dictionary with all the fit parameters, it can be passed to recommender.fit(**_best_parameter)
        - A _best_result_validation file which contains a dictionary with the results of the best solution on the validation
        - A _best_result_test file which contains a dictionary with the results, on the test set, of the best solution chosen using the validation set
    """


    dataset_reader = dataset_class
    output_folder_path = "result_experiments/SKOPT_test/"
    model_folder_path = output_folder_path + "models/"

    dataSplitter = DataSplitter_Holdout(dataset_reader, user_wise = False, split_interaction_quota_list=[80, 10, 10])
    dataSplitter.load_data(save_folder_path=output_folder_path + "data/")

    URM_train, URM_validation, URM_test = dataSplitter.get_holdout_split()
    URM_train_last_test = URM_train + URM_validation


    # If directory does not exist, create
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)


    recommender_class_list = [
        Random,
        TopPop,
        P3alphaRecommender,
        RP3betaRecommender,
        ItemKNNCFRecommender,
        UserKNNCFRecommender,
        # MatrixFactorization_BPR_Cython,
        # MatrixFactorization_FunkSVD_Cython,
        # PureSVDRecommender,
        # SLIM_BPR_Cython,
        # SLIMElasticNetRecommender
        ItemKNNCBFRecommender,
        ItemKNN_CFCBF_Hybrid_Recommender,
        UserKNNCBFRecommender,
        UserKNN_CFCBF_Hybrid_Recommender
    ]

    KNN_similarity_to_report_list = ['cosine', 'dice', 'jaccard', 'asymmetric', 'tversky', 'euclidean']
    metric_to_optimize = 'NDCG'
    cutoff_to_optimize = 10
    cutoff_list = [5, 10, 20, 30, 40, 50, 100]
    max_total_time = 10*60 # 10 minutes
    n_cases = 50
    n_processes = 5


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
        resume_from_saved=True,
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

    configuration_iterator = RecommenderConfigurationTupleIterator(recommender_class_list=recommender_class_list,
                                                                   KNN_similarity_list=KNN_similarity_to_report_list,
                                                                   ICM_name_list=experiment_configuration.ICM_DICT.keys(),
                                                                   UCM_name_list=experiment_configuration.UCM_DICT.keys(),
                                                                   )


    _unpack_tuple_and_search_partial = partial(_unpack_tuple_and_search,
                                               n_cases=n_cases,
                                               resume_from_saved=experiment_configuration.resume_from_saved,
                                               max_total_time=experiment_configuration.max_total_time,
                                               metric_to_optimize=experiment_configuration.metric_to_optimize,
                                               cutoff_list=cutoff_list,
                                               cutoff_to_optimize=cutoff_to_optimize)


    if n_processes is None:
        for dataset_model_tuple in configuration_iterator:
            try:
                _unpack_tuple_and_search_partial(dataset_model_tuple)
            except Exception as e:
                print("On dataset {} Exception {}".format(dataset_model_tuple[0], str(e)))
                traceback.print_exc()

    else:
        pool = multiprocessing.Pool(processes=n_processes, maxtasksperchild=1)
        result_list = pool.map(_unpack_tuple_and_search_partial, configuration_iterator, chunksize=1)

        pool.close()
        pool.join()




if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument('-b', '--baseline_tune',        help='Baseline hyperparameter search', type=bool, default=True)
    parser.add_argument('-p', '--print_results',        help='Print results', type=bool, default=True)

    input_flags = parser.parse_args()
    print(input_flags)

    torch.multiprocessing.set_start_method("spawn")

    KNN_similarity_to_report_list = ['cosine', 'dice', 'jaccard', 'asymmetric', 'tversky', 'euclidean']

    dataset_list = [
        # 10^4
        FilmTrustReader,
        FrappeReader,
        LastFMHetrec2011Reader,

        # 10^5
        Movielens100KReader,
        MovielensHetrec2011Reader,
        CiteULike_aReader,
        TafengReader,
        CiteULike_tReader,
        BrightkiteReader,
        DeliciousHetrec2011Reader,
        AmazonMusicalInstrumentsReader,
        CiaoReader,
        EpinionsReader,
        AmazonMusicReader,

        # 10^6
        JesterJokesReader,
        Movielens1MReader,
        PinterestReader,
        TVAudienceReader,
        ContentWiseImpressionsReader,
        YelpReader,
        AmazonMoviesTVReader,
        AmazonAutomotiveReader,
        BookCrossingReader,
        AmazonElectronicsReader,
        GowallaReader,

        # 10^7
        Movielens10MReader,
        Movielens20MReader,
        TheMoviesDatasetReader,
        Movielens25MReader,
        AmazonBooksReader,

        # 10^8
        NetflixPrizeReader,
    ]

    for dataset_class in dataset_list:
        read_data_split_and_search(dataset_class)
