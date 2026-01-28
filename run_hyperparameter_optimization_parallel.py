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

import HyperparameterTuning.functions_for_parallel_dataset as functions_for_parallel_dataset
import HyperparameterTuning.functions_for_parallel_model as functions_for_parallel_model
import mkl

if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument('-b', '--baseline_tune',        help='Baseline hyperparameter search', type=bool, default=True)
    parser.add_argument('-p', '--print_results',        help='Print results', type=bool, default=True)

    input_flags = parser.parse_args()
    print(input_flags)

    torch.multiprocessing.set_start_method("spawn")

    KNN_similarity_to_report_list = ['cosine', 'dice', 'jaccard', 'asymmetric', 'tversky', 'euclidean']

    mkl.set_num_threads(4)
    # mkl.get_max_threads()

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

    recommender_class_list = [
        # Random,
        # TopPop,
        # GlobalEffects,
        # SLIMElasticNetRecommender,
        # UserKNNCFRecommender,
        # MatrixFactorization_BPR_Cython,
        # IALSRecommender,
        # MatrixFactorization_SVDpp_Cython,
        # MatrixFactorization_AsySVD_Cython,
        # EASE_R_Recommender,
        # ItemKNNCFRecommender,
        # P3alphaRecommender,
        # SLIM_BPR_Cython,
        # RP3betaRecommender,
        # PureSVDRecommender,
        # NMFRecommender,
        # MatrixFactorization_WARP_Cython,
        # GraphFilterCFRecommender,
        # GraphFilterCF_W_Recommender,
        # UserKNNCBFRecommender,
        # ItemKNNCBFRecommender,
        # UserKNN_CFCBF_Hybrid_Recommender,
        # ItemKNN_CFCBF_Hybrid_Recommender,
        # LightFMCFRecommender,
        # LightFMUserHybridRecommender,
        # LightFMItemHybridRecommender,
        # NegHOSLIMRecommender,
        # NegHOSLIMElasticNetRecommender,
        # MultVAERecommender,
        MultVAERecommender_PyTorch,
        # LightGCNRecommender,
        # ItemRankRecommender,
        # ItemRankSVDRecommender
        # INMORecommender
        ]


    metric_to_optimize = 'NDCG'
    cutoff_to_optimize = 10
    cutoff_list = [5, 10, 20, 30, 40, 50, 100]
    max_total_time = 14*24*60*60  # 14 days
    n_cases = 50
    n_processes = None


    k_cores = [0]
    preprocessing = ["original"]
    split_type = ["random_holdout_80_10_10"]

    functions_for_parallel_dataset.read_data_split_and_search(dataset_list,
                                                              recommender_class_list,
                                                              KNN_similarity_to_report_list=KNN_similarity_to_report_list,
                                                              flag_baselines_tune=input_flags.baseline_tune,
                                                              metric_to_optimize=metric_to_optimize,
                                                              cutoff_to_optimize=cutoff_to_optimize,
                                                              cutoff_list=cutoff_list,
                                                              n_cases=n_cases,
                                                              max_total_time=max_total_time,
                                                              n_processes=n_processes,
                                                              resume_from_saved=True,
                                                              split_type = split_type,
                                                              k_cores = k_cores,
                                                              preprocessing = preprocessing,
                                                              )


