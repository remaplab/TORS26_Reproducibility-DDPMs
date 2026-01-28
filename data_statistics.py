#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 18/12/2022

@author: Maurizio Ferrari Dacrema
"""
import numpy as np
import pandas as pd
import scipy.sparse as sps

from data_cleaning import clean_from_overlaps



def save_data_statistics(URM_train, URM_validation, URM_test, dataset_name, output_file_path):
    URM_all = URM_train + URM_validation + URM_test
    for name, URM in {"train": URM_train, "val": URM_validation, "test": URM_test, "all": URM_all}.items():
        n_users, n_items = URM.shape

        statistics_df = pd.DataFrame(index=[dataset_name])
        statistics_df.loc[dataset_name, "Interactions"] = URM.nnz
        statistics_df.loc[dataset_name, "Items"] = n_items
        statistics_df.loc[dataset_name, "Users"] = n_users
        statistics_df.loc[dataset_name, "Cold Users"] = len(np.arange(0, n_users)[np.ediff1d(sps.csr_matrix(URM).indptr) == 0])
        statistics_df.loc[dataset_name, "Cold Items"] = np.sum(np.ediff1d(sps.csc_matrix(URM).indptr) == 0)
        statistics_df.loc[dataset_name, "Sparsity"] = "{:.3E}".format(1 - URM.nnz / (n_items * n_users))
        if URM.nnz / URM_all.nnz < 1:
            statistics_df.loc[dataset_name, "Percentage Split"] = "{:.3f}".format(URM.nnz / URM_all.nnz)

        statistics_df.to_latex(output_file_path + name, float_format="{:0.0f}".format)



def check_warm_users_overlaps(URM_train, URM_validation, URM_test):
    n_users, n_items = URM_train.shape

    n_interactions_all = np.ediff1d(sps.csr_matrix(URM_train + URM_validation + URM_test).indptr)
    n_interactions_train = np.ediff1d(sps.csr_matrix(URM_train).indptr)
    n_interactions_validation = np.ediff1d(sps.csr_matrix(URM_validation).indptr)
    n_interactions_test = np.ediff1d(sps.csr_matrix(URM_test).indptr)

    assert (n_interactions_all == n_interactions_train + n_interactions_validation + n_interactions_test).all()

    train_perc = n_interactions_train / n_interactions_all
    val_perc = n_interactions_validation / n_interactions_all
    test_perc = n_interactions_test / n_interactions_all

    #n_interactions_test_guess = np.round(n_interactions_all * 0.1).astype('int')
    #n_interactions_tmp = n_interactions_all - n_interactions_test_guess
    #n_interactions_validation_guess = np.ceil(n_interactions_tmp * 1 / 9).astype('int')
    #n_interactions_train_guess = n_interactions_all - n_interactions_test_guess - n_interactions_validation_guess

    #res_train_mean = (n_interactions_train - n_interactions_train_guess).mean()
    #res_train_min = (n_interactions_train - n_interactions_train_guess).min()
    #res_train_max = (n_interactions_train - n_interactions_train_guess).max()
    #res_train_var = (n_interactions_train - n_interactions_train_guess).var()
    #res_validation_mean = (n_interactions_validation - n_interactions_validation_guess).mean()
    #res_validation_min = (n_interactions_validation - n_interactions_validation_guess).min()
    #res_validation_max = (n_interactions_validation - n_interactions_validation_guess).max()
    #res_validation_var = (n_interactions_validation - n_interactions_validation_guess).var()
    #res_test_mean = (n_interactions_test - n_interactions_test_guess).mean()
    #res_test_min = (n_interactions_test - n_interactions_test_guess).min()
    #res_test_max = (n_interactions_test - n_interactions_test_guess).max()
    #res_test_var = (n_interactions_test - n_interactions_test_guess).var()

    warm_user_ids_train = np.arange(0, n_users)[n_interactions_train > 0]
    warm_user_ids_validation = np.arange(0, n_users)[n_interactions_validation > 0]
    warm_user_ids_test = np.arange(0, n_users)[n_interactions_test > 0]

    new_warm_users_validation = set(warm_user_ids_validation) - set(warm_user_ids_train)
    new_warm_users_test = set(warm_user_ids_test) - set(warm_user_ids_train)
    new_warm_users_last_test = set(warm_user_ids_test) - set(warm_user_ids_train) - set(warm_user_ids_validation)

    new_cold_users_validation = set(warm_user_ids_train) - set(warm_user_ids_validation)
    new_cold_users_test = set(warm_user_ids_train) - set(warm_user_ids_test)
    new_cold_users_last_test = set(warm_user_ids_train) - set(warm_user_ids_validation) - set(warm_user_ids_test)

    print("train % by user: mean ", train_perc.mean(), ", var ", train_perc.var(), ", min ", train_perc.min(), ", max ", train_perc.max(),
          "\nval % by user: mean ", val_perc.mean(), ", var ", val_perc.var(), ", min ", val_perc.min(), ", max ", val_perc.max(),
          "\ntest % by user: mean ", test_perc.mean(), ", var ", test_perc.var(), ", min ", test_perc.min(), ", max ", test_perc.max())
    print("Warm Users Train: ", len(warm_user_ids_train))
    print("Warm Users Validation: ", len(warm_user_ids_validation))
    print("Warm Users Test: ", len(warm_user_ids_test))
    print("New Warm Users in Validation: ", len(new_warm_users_validation))
    print("New Warm Users in Test w.r.t Train: ", len(new_warm_users_test))
    print("New Warm Users in Test w.r.t. Train + Validation: ", len(new_warm_users_last_test))
    print("New Cold Users in Validation: ", len(new_cold_users_validation))
    print("New Cold Users in Test w.r.t Train: ", len(new_cold_users_test))
    print("New Cold Users in Test w.r.t. Train + Validation: ", len(new_cold_users_last_test))



def assert_disjoint_URMs(URM_train, URM_validation, URM_test):
    """
    Checks whether the URM in the list have an empty intersection, therefore there is no data point contained in more than one
    URM at a time
    :param URM_list:
    :return:
    """
    overlap_train_val = check_disjoint_matrices([URM_train, URM_validation])
    overlap_train_test = check_disjoint_matrices([URM_train, URM_test])
    overlap_val_test = check_disjoint_matrices([URM_validation, URM_test])
    overlap_all = check_disjoint_matrices([URM_train, URM_validation, URM_test])

    assert overlap_train_val == 0 and overlap_train_test == 0 and overlap_val_test == 0 and overlap_all == 0, (
        "\n\t".join(["assert_disjoint_matrices: "
                     "URM_train and URM_val have {} data points in common".format(overlap_train_val),
                     "URM_train and URM_test have {} data points in common".format(overlap_train_test),
                     "URM_val and URM_test have {} data points in common".format(overlap_val_test),
                     "{} total overlaps.".format(overlap_all)]))

    print("Assertion assert_disjoint_matrices: Passed")



def check_disjoint_matrices(URM_list):
    """
    Checks whether the URM in the list have an empty intersection, therefore there is no data point contained in more than one
    URM at a time
    :param URM_list:
    :return:
    """

    URM_implicit_global = None

    cumulative_nnz = 0

    for URM in URM_list:

        cumulative_nnz += URM.nnz
        URM_implicit = URM.copy()
        URM_implicit.data = np.ones_like(URM_implicit.data)

        if URM_implicit_global is None:
            URM_implicit_global = URM_implicit

        else:
            URM_implicit_global += URM_implicit

    return cumulative_nnz - URM_implicit_global.nnz
