#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 28/07/2022

@author: Maurizio Ferrari Dacrema
"""

import numpy as np
import scipy.sparse as sps
from Utils.seconds_to_biggest_unit import seconds_to_biggest_unit

from sklearn.preprocessing import normalize
from Recommenders.DataIO import DataIO
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.BaseSimilarityMatrixRecommender import BaseItemSimilarityMatrixRecommender
from Recommenders.Similarity.Compute_Similarity_Python import Incremental_Similarity_Builder
from Recommenders.BaseMatrixFactorizationRecommender import BaseMatrixFactorizationRecommender, BaseSVDRecommender
from Recommenders.Recommender_utils import similarityMatrixTopK
from sklearn.utils.extmath import randomized_svd
import time, sys
import warnings



class ItemRankRecommender(BaseItemSimilarityMatrixRecommender):
    """ ItemRankRecommender

        @inproceedings{DBLP:conf/ijcai/GoriP07,
          author    = {Marco Gori and
                       Augusto Pucci},
          editor    = {Manuela M. Veloso},
          title     = {ItemRank: {A} Random-Walk Based Scoring Algorithm for Recommender
                       Engines},
          booktitle = {{IJCAI} 2007, Proceedings of the 20th International Joint Conference
                       on Artificial Intelligence, Hyderabad, India, January 6-12, 2007},
          pages     = {2766--2771},
          year      = {2007},
          url       = {http://ijcai.org/Proceedings/07/Papers/444.pdf},
          timestamp = {Tue, 20 Aug 2019 16:17:22 +0200},
          biburl    = {https://dblp.org/rec/conf/ijcai/GoriP07.bib},
          bibsource = {dblp computer science bibliography, https://dblp.org}
        }

        From the RecSys handbook 2022:

        This approach ranks the preferences of a user u for
        unseen items i as the probability of u to visit i in a random walk of a graph in which
        nodes correspond to the items of the system, and edges connects items that have
        been rated by common users. The edge weights are given by the |I|×|I| transition
        probability matrix P for which pij = |Uij |/|Ui | is the estimated conditional
        probability of a user to rate and item j if it has rated an item i.
        As in PageRank, the random walk can, at any step t , either jump using P to an
        adjacent node with fixed probability α, or “teleport” to any node with probability
        (1 − α). Let ru be the u-th row of the rating matrix R, the probability distribution
        of user u to teleport to other nodes is given by vector du = ru/||ru||. Following
        these definitions, the state probability distribution vector of user u at step t+1 can
        be expressed recursively as

        πu(t+1) = α * P * πu(t) + (1−α)du            (48)

        For practical reasons, πu(∞) is usually obtained with a procedure that first
        initializes the distribution as uniform, i.e. πu(0) = 1
        n1, and then iteratively updates
        πu, using (48), until convergence. Once πu(∞) has been computed, the system
        recommends to u the item i for which πui is the highest.



        The model works by conducting the random walk at recommendation time.
        An equivalent formulation can be written so that an item-item similarity is computed at fit time and
        then used.

        p_1 = a P p_0 + (1 - a) d
        p_2 = a^2 P^2 p_0 + a (1 - a) P d + (1 - a) d
        p_3 = a^3 P^3 p_0 + a^2 (1 - a) P^2 d + a (1 - a) P d + (1 - a) d
        At every new step, the previous layer is multiplied by aP

        p_k = a^k P^k p_0 + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d

        Considering that p_0 is initialized as an array with constant value 1/|n_items|:
            - a^k P^k p_0 corresponds to a constant |I|x1 vector (a sort of bias)
            - SUM{i=0}{k-1} a^i P^i corresponds to a |I|x|I| matrix (an item-item similarity matrix)
        This means these two components do not depend on the specific users and can be pre-computed.

        The item-item similarity is dense but it may be possible to apply a topK to remove very low probabilities

    """

    RECOMMENDER_NAME = "ItemRankRecommender"

    def __init__(self, URM_train, verbose = True):
        super(ItemRankRecommender, self).__init__(URM_train, verbose = verbose)



    def _compute_item_score(self, user_id_array, items_to_compute=None):
        """
        URM_train and W_sparse must have the same format, CSR
        :param user_id_array:
        :param items_to_compute:
        :return:
        """

        self._check_format()

        user_profile_array = self.URM_train[user_id_array]
        user_profile_array = normalize(user_profile_array, norm='l1', axis=1)

        if items_to_compute is not None:
            item_scores = - np.ones((len(user_id_array), self.n_items), dtype=np.float32)*np.inf
            item_scores_all = self.p_0_bias + user_profile_array.dot(self.W_sparse).toarray() * (1-self.alpha)
            item_scores[:, items_to_compute] = item_scores_all[:, items_to_compute]
        else:
            item_scores = self.p_0_bias + user_profile_array.dot(self.W_sparse).toarray() * (1-self.alpha)

        return item_scores


    def fit(self, topK = 1000, alpha = 0.97, iterations = 5):

        start_time = time.time()
        self._print("Computing random walk with teleportation...")

        self.alpha = alpha

        P = self.URM_train.T.dot(self.URM_train)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=sps.SparseEfficiencyWarning)
            P.setdiag(0)

        # Normalize P (Correlation Matrix) such that each column sums to 1
        # axis: If 1, independently normalize each sample (row), otherwise (if 0) normalize each feature (column).
        P = normalize(P, norm='l1', axis=0)

        p_0 = np.ones(self.n_items)/self.n_items

        ## k=0
        P_k = sps.identity(self.n_items)
        self.W_sparse = P_k

        # The transition probability is on P and P_k rows so to compute the new P_k P needs to be transposed
        for k in range(1, iterations):
            P_k = P_k.dot(P)
            P_k = similarityMatrixTopK(P_k, k = topK)       # This operation works on columns
            P_k = normalize(P_k, norm='l1', axis=0)
            self.W_sparse += self.alpha**k * P_k

        P_k = P_k.dot(P)
        P_k = similarityMatrixTopK(P_k, k = topK)           # This operation works on columns
        P_k = normalize(P_k, norm='l1', axis=0)

        self.p_0_bias = self.alpha**iterations * P_k.dot(p_0)
        self.W_sparse = similarityMatrixTopK(self.W_sparse, k = topK)     # W_sparse puts the transition probabilities on columns

        new_time_value, new_time_unit = seconds_to_biggest_unit(time.time()-start_time)
        self._print("Computing random walk with teleportation... done in {:.2f} {}".format(new_time_value, new_time_unit))


    def save_model(self, folder_path, file_name = None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {"W_sparse": self.W_sparse,
                             "alpha": self.alpha,
                             "p_0_bias": self.p_0_bias}

        dataIO = DataIO(folder_path = folder_path)
        dataIO.save_data(file_name = file_name, data_dict_to_save = data_dict_to_save)

        self._print("Saving complete")





class ItemRankSVDRecommender(BaseSVDRecommender):
    """ ItemRankSVDRecommender

    This is a variant of ItemRankRecommender which instead of computing the item-item similarity or iteratively performing
    the random walk, is based on the truncated SVD decomposition of the URM. This removes virtually all computationally expensive
    steps of ItemRankRecommender replacing them with powers and summations of the singular values.

    ItemRank:       p_k = a^k P^k p_0 + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d

    p_0 = n_items x 1   If modelling one user at a time
        = n_items x n_users

    URM = U * Sigma * V.T                   Rating data
    P   = URM.T * URM = V * Sigma^2 * V.T
    d   = n_items x n_users = URM.T         (URM was normalized)

    W           = SUM{i=0}{k-1} a^i P^i = V * Sigma_w * V.T
    Sigma_w     = SUM{i=0}{k-1} a^i * Sigma^(2i)

    p_0_bias    = a^k * P^k * p_0 = a^k * V * Sigma^(2k) * V.T * p_0

    prediction  = p_0_bias + (1−α) * W * d
                = p_0_bias + (1−α) * W * V * Sigma * U.T
                = p_0_bias + (1−α) * V * Sigma_w * V.T * V * Sigma * U.T
                = p_0_bias + V * (1−α) * Sigma_w * Sigma * U.T
                This corresponds to an SVD-based model with a different sigma and a "bias".
                Note that the prediction shape is transposed n_items x n_users instead of n_users x n_items

    """

    RECOMMENDER_NAME = "ItemRankSVDRecommender"

    def __init__(self, URM_train, verbose = True):
        super(ItemRankSVDRecommender, self).__init__(URM_train, verbose = verbose)


    def _compute_item_score(self, user_id_array, items_to_compute = None):
        item_scores = super(ItemRankSVDRecommender, self)._compute_item_score(user_id_array, items_to_compute = items_to_compute)
        item_scores += self.p_0_bias
        return item_scores


    def fit(self, alpha = 0.97, iterations = 5, num_factors = 150, random_seed = None):

        start_time = time.time()
        self._print("Computing singular vectors and bias...")

        URM_train = normalize(self.URM_train, norm='l1', axis=1)

        U, Sigma, VT = randomized_svd(URM_train,
                                      n_components = num_factors,
                                      random_state = random_seed)
        V = VT.T
        Sigma /= Sigma.max()      # Normalize to avoid overflows due to powers

        Sigma_w = np.zeros(len(Sigma), dtype=np.float)

        for i in range(0, iterations):
            Sigma_w += alpha**i * Sigma**(2*i)

        self.USER_factors = U
        self.ITEM_factors = V
        self.Sigma = (1-alpha) * Sigma * Sigma_w        # It may be possible to normalize all singular values to avoid high floating point values

        p_0 = np.ones(self.n_items)/self.n_items
        self.p_0_bias = alpha**iterations * V.dot(sps.diags(Sigma**(2*iterations)).dot(self.ITEM_factors.T.dot(p_0)))

        new_time_value, new_time_unit = seconds_to_biggest_unit(time.time()-start_time)
        self._print("Computing singular vectors and bias... done in {:.2f} {}".format(new_time_value, new_time_unit))


    def save_model(self, folder_path, file_name = None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {"USER_factors": self.USER_factors,
                             "ITEM_factors": self.ITEM_factors,
                             "Sigma": self.Sigma,
                             "p_0_bias": self.p_0_bias,
                            }

        dataIO = DataIO(folder_path=folder_path)
        dataIO.save_data(file_name=file_name, data_dict_to_save = data_dict_to_save)

        self._print("Saving complete")



#
# class ItemRankPersonalizedRecommender(BaseItemSimilarityMatrixRecommender):
#     """ ItemRankPersonalizedRecommender
#
#     This is a variant of ItemRankRecommender which starts the random walk from the normalized user profile (d_u)
#     instead that from πu(0), which has constant value 1/|I|. Due to this modification, the model becomes
#     a pure item similarity based model
#
#     ItemRank:       p_k = a^k P^k p_0 + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d
#     Personalized:   p_k = a^k P^k d + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d
#
#                     W = a^k P^k + (1 - a) (SUM{i=0}{k-1} a^i P^i )
#                     prediction =  W * d
#
#     Ideas on how to compute sum of powers of matrices
#     https://francisbach.com/the-sum-of-a-geometric-series-is-all-you-need/
#     https://math.stackexchange.com/questions/867768/geometric-series-of-matrices
#
#     """
#
#     RECOMMENDER_NAME = "ItemRankPersonalizedRecommender"
#
#     def __init__(self, URM_train, verbose = True):
#         super(ItemRankPersonalizedRecommender, self).__init__(URM_train, verbose = verbose)
#
#
#
#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         """
#         URM_train and W_sparse must have the same format, CSR
#         :param user_id_array:
#         :param items_to_compute:
#         :return:
#         """
#
#         self._check_format()
#
#         user_profile_array = self.URM_train[user_id_array]
#         user_profile_array = normalize(user_profile_array, norm='l1', axis=1)
#
#         if items_to_compute is not None:
#             item_scores = - np.ones((len(user_id_array), self.n_items), dtype=np.float32)*np.inf
#             item_scores_all = user_profile_array.dot(self.W_sparse).toarray()
#             item_scores[:, items_to_compute] = item_scores_all[:, items_to_compute]
#         else:
#             item_scores = user_profile_array.dot(self.W_sparse).toarray()
#
#         return item_scores
#
#
#     def fit(self, topK = 1000, alpha = 0.97, iterations = 5):
#
#         start_time = time.time()
#         self._print("Computing random walk with teleportation...")
#
#         P = self.URM_train.T.dot(self.URM_train)
#
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore", category=sps.SparseEfficiencyWarning)
#             P.setdiag(0)
#
#         # Normalize P (Correlation Matrix) such that each column sums to 1
#         # axis: If 1, independently normalize each sample (row), otherwise (if 0) normalize each feature (column).
#         P = normalize(P, norm='l1', axis=0)
#
#         ## k=0
#         P_k = sps.identity(self.n_items)
#         self.W_sparse = P_k
#
#         # The transition probability is on P and P_k rows so to compute the new P_k P needs to be transposed
#         for k in range(1, iterations):
#             P_k = P_k.dot(P)
#             P_k = similarityMatrixTopK(P_k, k = topK)           # This operation works on columns
#             P_k = normalize(P_k, norm='l1', axis=0)
#             self.W_sparse += alpha**k * P_k
#
#         P_k = P_k.dot(P)
#         P_k = similarityMatrixTopK(P_k, k = topK)               # This operation works on columns
#         P_k = normalize(P_k, norm='l1', axis=0)
#
#         self.W_sparse = alpha**iterations * P_k + (1-alpha) * self.W_sparse
#         self.W_sparse = similarityMatrixTopK(self.W_sparse, k = topK)     # W_sparse puts the transition probabilities on columns
#
#         new_time_value, new_time_unit = seconds_to_biggest_unit(time.time()-start_time)
#         self._print("Computing random walk with teleportation... done in {:.2f} {}".format(new_time_value, new_time_unit))
#
#
#




class ItemRankPersonalizedSVDRecommender(BaseSVDRecommender):
    """ ItemRankPersonalizedSVDRecommender

    This is a variant of ItemRankRecommender which instead of computing the item-item similarity or iteratively performing
    the random walk, is based on the truncated SVD decomposition of the URM. This removes virtually all computationally expensive
    steps of ItemRankRecommender replacing them with powers and summations of the singular values.

    This variant also does not start from the uniform probability vector πu(0), but rather from the user profile du

    ItemRank:       p_k = a^k P^k p_0 + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d
    Personalized:   p_k = a^k P^k d + (1 - a) (SUM{i=0}{k-1} a^i P^i ) d


    URM = U * Sigma * V.T                   Rating data
    P   = URM.T * URM = V * Sigma^2 * V.T
    d   = n_items x n_users = URM.T         (URM was normalized)

    W           = a^k P^k + (1 - a) SUM{i=0}{k-1} a^i P^i = V * Sigma_w * V.T
    Sigma_w     = a^k * Sigma^(2k) + (1 - a) SUM{i=0}{k-1} a^i * Sigma^(2i)

    prediction  = W * d
                = V * Sigma_w * V.T * V * Sigma * U.T
                = V * Sigma_w * Sigma * U.T
                This corresponds to an SVD-based model with a different sigma
                Note that the prediction shape is transposed n_items x n_users instead of n_users x n_items

    """


    RECOMMENDER_NAME = "ItemRankPersonalizedSVDRecommender"

    def __init__(self, URM_train, verbose = True):
        super(ItemRankPersonalizedSVDRecommender, self).__init__(URM_train, verbose = verbose)


    def fit(self, alpha = 0.97, iterations = 5, num_factors = 150, random_seed = None):

        start_time = time.time()
        self._print("Computing singular vectors and bias...")

        URM_train = normalize(self.URM_train, norm='l1', axis=1)

        U, Sigma, VT = randomized_svd(URM_train,
                                      n_components = num_factors,
                                      random_state = random_seed)
        V = VT.T
        Sigma /= Sigma.max()        # Normalize to avoid overflows due to powers

        Sigma_w = np.zeros(len(Sigma), dtype=np.float)

        for i in range(0, iterations):
            Sigma_w += alpha**i * Sigma**(2*i)

        Sigma_w = alpha**iterations * Sigma**(2*iterations) + (1-alpha)*Sigma_w

        self.USER_factors = U
        self.ITEM_factors = V
        self.Sigma = Sigma * Sigma_w

        new_time_value, new_time_unit = seconds_to_biggest_unit(time.time()-start_time)
        self._print("Computing singular vectors and bias... done in {:.2f} {}".format(new_time_value, new_time_unit))



class ItemRankInferenceRecommender(BaseRecommender):
    """ ItemRankRecommender
    This version implements ItemRank with the random walk done at inference time as done in the original paper.
    This model does not compute the item-item similarity and requires very little space, but it is slower
    when computing the recommendations
    """

    RECOMMENDER_NAME = "ItemRankInferenceRecommender"

    def __init__(self, URM_train, verbose = True):
        super(ItemRankInferenceRecommender, self).__init__(URM_train, verbose = verbose)


    def _compute_item_score(self, user_id_array, items_to_compute = None):

        item_scores = - np.ones((len(user_id_array), self.n_items), dtype=np.float32)*np.inf

        user_profile_array = self.URM_train[user_id_array]
        user_profile_array = normalize(user_profile_array, norm='l1', axis=1)

        pi_u_batch = np.ones((self.n_items, len(user_id_array)))/self.n_items

        for _ in range(self.iterations):
            # The columns of W_sparse contain the probability distribution for the outgoing edges
            # Note: the matrix product is row-by-column but it is a mistake to transpose W
            pi_u_batch = self.alpha * self.W_sparse.dot(pi_u_batch) + (1 - self.alpha) * user_profile_array.T

        if items_to_compute is not None:
            item_scores[:, items_to_compute] = np.array(pi_u_batch[items_to_compute,:].T)
        else:
            item_scores = np.array(pi_u_batch.T)

        return item_scores



    def fit(self, topK = 1000, alpha = 0.97, iterations = 5):

        self.alpha = alpha
        self.iterations = iterations

        # In the original paper this is the "correlation matrix" C and is normalized by column
        self.W_sparse = self.URM_train.T.dot(self.URM_train)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=sps.SparseEfficiencyWarning)
            self.W_sparse.setdiag(0)

        self.W_sparse = similarityMatrixTopK(self.W_sparse, k = topK)
        self.W_sparse = normalize(self.W_sparse, norm='l1', axis=0)


    def save_model(self, folder_path, file_name = None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {"W_sparse": self.W_sparse,
                             "alpha": self.alpha,
                             "iterations": self.iterations}

        dataIO = DataIO(folder_path=folder_path)
        dataIO.save_data(file_name=file_name, data_dict_to_save = data_dict_to_save)

        self._print("Saving complete")
