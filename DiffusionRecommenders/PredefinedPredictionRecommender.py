#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: Maurizio Ferrari Dacrema
"""

import numpy as np
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.Recommender_utils import check_matrix
import scipy.sparse as sps



class PredefinedPredictionRecommender(BaseRecommender):
    """PredefinedListRecommender recommender"""

    RECOMMENDER_NAME = "PredefinedListRecommenderRecommender"



    def __init__(self, URM_train, recommendations_items_list, verbose):
        super(PredefinedPredictionRecommender, self).__init__(URM_train, verbose)
        self.recommendations_items_list = check_matrix(recommendations_items_list, 'npy', dtype=np.int32)



    def fit(self):
        pass



    def recommend(self, user_id_array, cutoff = None, remove_seen_flag=True, items_to_compute = None,
                  remove_top_pop_flag = False, remove_custom_items_flag = False, return_scores = False):

        if cutoff is None:
            cutoff = self.recommendations_items_list.shape[1] - 1

        return self.recommendations_items_list[user_id_array, :cutoff], np.ones((len(user_id_array), self.n_items), dtype=np.int32)



    def __str__(self):
        return "PredefinedListRecommender"



    def load_model(self, folder_path, file_name=None):
        return



    def save_model(self, folder_path, file_name=None):
        return
