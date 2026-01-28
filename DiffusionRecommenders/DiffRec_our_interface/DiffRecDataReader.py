#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 15/04/2023

@author: Maurizio Ferrari Dacrema
"""
import os

import numpy as np
import scipy.sparse as sps
import torch
from torch.utils.data import Dataset

from Recommenders.DataIO import DataIO
from data_cleaning import clean_from_overlaps
from data_statistics import check_disjoint_matrices



class DiffRecDataReader(object):
    URM_DICT = {}
    ICM_DICT = {}
    UCM_DICT = {}



    def __init__(self, dataset_name, pre_splitted_path):
        super(DiffRecDataReader, self).__init__()

        pre_splitted_path += "data_split/"
        pre_splitted_filename = "splitted_data"

        original_data_path = os.path.join(os.path.dirname(__file__), "..", "DiffRec_github/datasets/",
                                          dataset_name)

        # If directory does not exist, create
        if not os.path.exists(pre_splitted_path):
            os.makedirs(pre_splitted_path)

        dataIO = DataIO(pre_splitted_path)

        try:
            print("{}: Attempting to load saved data from {}".format(dataset_name,
                                                                     pre_splitted_path + pre_splitted_filename))
            for attrib_name, attrib_object in dataIO.load_data(pre_splitted_filename).items():
                self.__setattr__(attrib_name, attrib_object)

        except FileNotFoundError:
            print("{}: Pre-splitted data not found, building new one".format(dataset_name))
            print("{}: loading data".format(dataset_name))

            URM_train, URM_validation, URM_test, train_time_info, item_emb = self._load_data_file(
                original_data_path)

            self.ICM_DICT = {}
            self.UCM_DICT = {}

            self.URM_DICT = {
                "URM_train": URM_train,
                "URM_test": URM_test,
                "URM_validation": URM_validation,
            }

            self.TIME_INFO = {
                "time_info_train": train_time_info,
                "time_info_train_last_test": None
            }

            self.ITEM_EMBEDDINGS = {
                "item_emb_train": item_emb,
                "item_emb_train_last_test": None
            }

            # You likely will not need to modify this part
            data_dict_to_save = {
                "ICM_DICT": self.ICM_DICT,
                "UCM_DICT": self.UCM_DICT,
                "URM_DICT": self.URM_DICT,
                "TIME_INFO": self.TIME_INFO,
                "ITEM_EMBEDDINGS": self.ITEM_EMBEDDINGS
            }

            dataIO.save_data(pre_splitted_filename, data_dict_to_save=data_dict_to_save)

            print("{}: loading complete".format(dataset_name))



    def _load_data_file(self, data_path):

        train_list_time_dep = np.load(data_path + "/train_list.npy", allow_pickle=True)
        valid_list_time_dep = np.load(data_path + "/valid_list.npy", allow_pickle=True)
        test_list_time_dep = np.load(data_path + "/test_list.npy", allow_pickle=True)

        n_user, n_item = train_list_time_dep.max(axis=0) + 1

        train_data = sps.csr_matrix((np.ones_like(train_list_time_dep[:, 0]),
                                     (train_list_time_dep[:, 0], train_list_time_dep[:, 1])), dtype='float64',
                                    shape=(n_user, n_item))

        valid_y_data = sps.csr_matrix((np.ones_like(valid_list_time_dep[:, 0]),
                                       (valid_list_time_dep[:, 0], valid_list_time_dep[:, 1])), dtype='float64',
                                      shape=(n_user, n_item))  # valid_groundtruth

        test_y_data = sps.csr_matrix((np.ones_like(test_list_time_dep[:, 0]),
                                      (test_list_time_dep[:, 0], test_list_time_dep[:, 1])), dtype='float64',
                                     shape=(n_user, n_item))  # test_groundtruth

        overlaps = check_disjoint_matrices([train_data, valid_y_data, test_y_data])
        if overlaps:
            print("Overlaps found in {}!".format(data_path))
            print("Removing overlapping items...")
            train_data, valid_y_data, test_y_data = clean_from_overlaps(train_data, valid_y_data, test_y_data)

        item_emb = np.load(data_path + '/item_emb.npy', allow_pickle=True)

        return train_data, valid_y_data, test_y_data, train_list_time_dep, item_emb



class SparseDataDiffusion(Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        item = torch.sparse_csr_tensor(self.data[index].indptr,
                                       self.data[index].indices,
                                       self.data[index].data,
                                       size=self.data[index].shape,
                                       dtype=torch.float32, requires_grad=False).to_dense()
        return item

    def __len__(self):
        return self.data.shape[0]
