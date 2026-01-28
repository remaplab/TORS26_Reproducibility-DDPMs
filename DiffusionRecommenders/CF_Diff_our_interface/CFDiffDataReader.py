#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 08/11/18

@author: Maurizio Ferrari Dacrema
"""
import os

import numpy as np
import scipy.sparse as sp
import torch

from Recommenders.DataIO import DataIO
from data_cleaning import clean_from_overlaps
from data_statistics import check_disjoint_matrices



class CFDiffDataReader(object):

    URM_DICT = {}
    ICM_DICT = {}
    GUIDANCE_DICT_TRAIN = {}
    GUIDANCE_DICT_LAST_TEST = {}

    def __init__(self, dataset_name, pre_splitted_path):

        super(CFDiffDataReader, self).__init__()

        pre_splitted_path += "data_split/"
        pre_splitted_filename = "splitted_data_"

        original_data_path = os.path.join(os.path.dirname(__file__), '..', "CF_Diff_github/datasets/", dataset_name)

        # If directory does not exist, create
        if not os.path.exists(pre_splitted_path):
            os.makedirs(pre_splitted_path)

        dataIO = DataIO(pre_splitted_path)

        try:

            print("{}: Attempting to load saved data from {}".format(dataset_name, pre_splitted_path + pre_splitted_filename))
            for attrib_name, attrib_object in dataIO.load_data(pre_splitted_filename).items():
                self.__setattr__(attrib_name, attrib_object)


        except FileNotFoundError:
            print("{}: Pre-splitted data not found, building new one".format(dataset_name))
            print("{}: loading data".format(dataset_name))

            URM_train, URM_validation, URM_test, guidance_two, guidance_multi = self._load_data_file(original_data_path,
                                                                                                     dataset_name)

            self.ICM_DICT = {}

            self.UCM_DICT = {}

            self.URM_DICT = {
                "URM_train": URM_train,
                "URM_test": URM_test,
                "URM_validation": URM_validation,
            }

            self.GUIDANCE_DICT_TRAIN = {
                "2": guidance_two,
                "3": guidance_multi,
            }

            self.GUIDANCE_DICT_LAST_TEST = {
                "2": None,
                "3": None,
            }

            data_dict_to_save = {
                "ICM_DICT": self.ICM_DICT,
                "UCM_DICT": self.UCM_DICT,
                "URM_DICT": self.URM_DICT,
                "GUIDANCE_DICT_TRAIN": self.GUIDANCE_DICT_TRAIN,
                "GUIDANCE_DICT_LAST_TEST": self.GUIDANCE_DICT_LAST_TEST,
            }

            dataIO.save_data(pre_splitted_filename, data_dict_to_save=data_dict_to_save)

            print("CFDiffDataReader: loading complete")







    def _load_data_file(self, dataset_dir, dataset_name):

        ### DATA LOAD ###
        train_path = os.path.join(dataset_dir, 'train_list_' + dataset_name + '.npy')
        valid_path = os.path.join(dataset_dir, 'valid_list_' + dataset_name + '.npy')
        test_path = os.path.join(dataset_dir, 'test_list_' + dataset_name + '.npy')

        sec_hop_path = os.path.join(dataset_dir, 'two_hop_rates_items_' + dataset_name + '.pt')
        if not os.path.exists(sec_hop_path):
            sec_hop_path = os.path.join(dataset_dir, 'two_hop_inters_' + dataset_name + '.pt')

        multi_hop_path = os.path.join(dataset_dir, 'multi_hop_rates_items_' + dataset_name + '.pt')
        if not os.path.exists(multi_hop_path):
            multi_hop_path = os.path.join(dataset_dir, 'multi_hop_inters_' + dataset_name + '.pt')

        sec_hop = torch.load(sec_hop_path, weights_only=False) if os.path.exists(sec_hop_path) else None
        multi_hop = torch.load(multi_hop_path, weights_only=False) if os.path.exists(multi_hop_path) else None

        train_list = np.load(train_path, allow_pickle=True)
        valid_list = np.load(valid_path, allow_pickle=True)
        test_list = np.load(test_path, allow_pickle=True)

        uid_max = 0
        iid_max = 0
        train_dict = {}

        for uid, iid in train_list:
            if uid not in train_dict:
                train_dict[uid] = []
            train_dict[uid].append(iid)
            if uid > uid_max:
                uid_max = uid
            if iid > iid_max:
                iid_max = iid

        n_user = uid_max + 1
        n_item = iid_max + 1
        #print(f'user num: {n_user}')
        #print(f'item num: {n_item}')

        train_data = sp.csr_matrix((np.ones_like(train_list[:, 0]), (train_list[:, 0], train_list[:, 1])),
                                   dtype='float64', shape=(n_user, n_item))

        valid_y_data = sp.csr_matrix((np.ones_like(valid_list[:, 0]), (valid_list[:, 0], valid_list[:, 1])),
                                     dtype='float64', shape=(n_user, n_item))  # valid_groundtruth

        test_y_data = sp.csr_matrix((np.ones_like(test_list[:, 0]), (test_list[:, 0], test_list[:, 1])),
                                    dtype='float64', shape=(n_user, n_item))  # test_groundtruth

        overlaps = check_disjoint_matrices([train_data, valid_y_data, test_y_data])
        if overlaps:
            print("Overlaps found in {}!".format(dataset_dir))
            print("Removing overlapping items...")
            train_data, valid_y_data, test_y_data = clean_from_overlaps(train_data, valid_y_data, test_y_data)

        multi_hop = sp.csr_matrix(multi_hop) if multi_hop is not None else None
        sec_hop = sp.csr_matrix(sec_hop) if sec_hop is not None else None

        return train_data, valid_y_data, test_y_data, sec_hop, multi_hop
