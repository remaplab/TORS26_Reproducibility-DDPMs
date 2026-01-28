#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 15/04/2023

@author: Maurizio Ferrari Dacrema
"""

import os

import numpy as np
import scipy.sparse as sps

from Recommenders.DataIO import DataIO



class GiffCFDataReader(object):
    URM_DICT = {}
    ICM_DICT = {}
    UCM_DICT = {}



    def __init__(self, dataset_name, pre_splitted_path):
        super(GiffCFDataReader, self).__init__()

        pre_splitted_path += "data_split/"
        pre_splitted_filename = "splitted_data"

        original_data_path = os.path.join(os.path.dirname(__file__), "..", "GiffCF_github/datasets/",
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

            URM_train, URM_validation, URM_test = self._load_data_file(original_data_path)

            self.ICM_DICT = {}
            self.UCM_DICT = {}

            self.URM_DICT = {
                "URM_train": URM_train,
                "URM_test": URM_test,
                "URM_validation": URM_validation,
            }

            # You likely will not need to modify this part
            data_dict_to_save = {
                "ICM_DICT": self.ICM_DICT,
                "UCM_DICT": self.UCM_DICT,
                "URM_DICT": self.URM_DICT,
            }

            dataIO.save_data(pre_splitted_filename, data_dict_to_save=data_dict_to_save)

            print("{}: loading complete".format(dataset_name))



    def _load_data_file(self, filePath):
        train_ids = np.load(os.path.join(filePath, 'train_list.npy'))
        val_ids = np.load(os.path.join(filePath, 'valid_list.npy'))
        test_ids = np.load(os.path.join(filePath, 'test_list.npy'))
        x_train = sps.csr_matrix((np.ones(len(train_ids), np.float32), train_ids.T))
        x_val = sps.csr_matrix((np.ones(len(val_ids), np.float32), val_ids.T), shape=x_train.shape)
        x_test = sps.csr_matrix((np.ones(len(test_ids), np.float32), test_ids.T), shape=x_train.shape)
        #x_train = sp.csr_array((np.ones(len(train_ids), np.float32), train_ids.T))
        #x_val = sp.csr_array((np.ones(len(val_ids), np.float32), val_ids.T), shape=x_train.shape)
        #x_test = sp.csr_array((np.ones(len(test_ids), np.float32), test_ids.T), shape=x_train.shape)

        return x_train, x_val, x_test
