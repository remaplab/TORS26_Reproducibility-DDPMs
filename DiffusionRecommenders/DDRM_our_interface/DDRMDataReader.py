#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 08/11/18

@author: Maurizio Ferrari Dacrema
"""
import os

import numpy as np
import scipy.sparse as sps
import torch

from Recommenders.DataIO import DataIO
from data_cleaning import clean_from_overlaps
from data_statistics import check_disjoint_matrices



class DDRMDataReader(object):
    URM_DICT = {}
    ICM_DICT = {}



    def __init__(self, dataset_name, pre_splitted_path):

        super(DDRMDataReader, self).__init__()

        pre_splitted_path += "data_split/"
        pre_splitted_filename = "splitted_data_"

        original_data_path = os.path.join(os.path.dirname(__file__), '..', "DDRM_github/data/", dataset_name)
        original_model_path = os.path.join(os.path.dirname(__file__), '..', "DDRM_github/DDRM_")

        # If directory does not exist, create
        if not os.path.exists(pre_splitted_path):
            os.makedirs(pre_splitted_path)

        dataIO = DataIO(pre_splitted_path)

        try:

            print("DDRMDataReader: Attempting to load pre-splitted data")

            for attrib_name, attrib_object in dataIO.load_data(pre_splitted_filename).items():
                self.__setattr__(attrib_name, attrib_object)


        except FileNotFoundError:

            print("DDRMDataReader: Pre-splitted data not found, building new one")
            print("DDRMDataReader: loading URM")

            URM_train, URM_validation, URM_test = self._load_data_file(original_data_path)
            LightGCN_model_state, MF_model_state, SGL_model_state = self._load_backbone_models(original_model_path, dataset_name)

            self.ICM_DICT = {}

            self.UCM_DICT = {}

            self.URM_DICT = {
                "URM_train": URM_train,
                "URM_test": URM_test,
                "URM_validation": URM_validation,
            }

            self.BACKBONE_MODEL_STATE_TRAIN = {
                "LightGCN": LightGCN_model_state,
                "SGL": SGL_model_state,
                "MF": MF_model_state
            }

            self.BACKBONE_MODEL_STATE_LAST_TEST = {
                "LightGCN": None,
                "SGL": None,
                "MF": None
            }

            data_dict_to_save = {
                "ICM_DICT": self.ICM_DICT,
                "UCM_DICT": self.UCM_DICT,
                "URM_DICT": self.URM_DICT,
                "BACKBONE_MODEL_STATE_TRAIN": self.BACKBONE_MODEL_STATE_TRAIN,
                "BACKBONE_MODEL_STATE_LAST_TEST": self.BACKBONE_MODEL_STATE_LAST_TEST,
            }

            dataIO.save_data(pre_splitted_filename, data_dict_to_save=data_dict_to_save)

            print("DDRMDataReader: loading complete")



    def _load_data_file(self, data_path):
        data_path_orig = data_path.replace("_noisy", "")
        train_list_time_dep = np.load(data_path_orig + "/train_list.npy", allow_pickle=True)
        valid_list_time_dep = np.load(data_path_orig + "/valid_list.npy", allow_pickle=True)
        test_list_time_dep = np.load(data_path_orig + "/test_list.npy", allow_pickle=True)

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

        return train_data, valid_y_data, test_y_data



    def _load_backbone_models(self, original_model_path, dataset_name):
        data_path_orig = str(dataset_name).replace("_noisy", "")
        from_model_state_to_numpy_dict = lambda x: {key: val.detach().cpu().numpy() for key, val in x.items()}

        path = original_model_path + '{}/pretrain_checkpoint/{}_{}_checkpoint.tar'.format("LightGCN", data_path_orig, "LightGCN")
        LightGCN_model_state = torch.load(path, map_location=torch.device('cpu'), weights_only=True)
        LightGCN_model_state = from_model_state_to_numpy_dict(LightGCN_model_state)

        path = original_model_path + '{}/pretrain_checkpoint/{}_{}_checkpoint'.format("MF", data_path_orig, "MF")
        MF_model_state = torch.load(path, map_location=torch.device('cpu'), weights_only=True)
        MF_model_state = from_model_state_to_numpy_dict(MF_model_state)

        path = original_model_path + '{}/pretrain_checkpoint/{}_{}_checkpoint'.format("SGL", data_path_orig, "SGL")
        SGL_model_state = torch.load(path, map_location=torch.device('cpu'), weights_only=True)
        SGL_model_state = from_model_state_to_numpy_dict(SGL_model_state)

        return LightGCN_model_state, MF_model_state, SGL_model_state
