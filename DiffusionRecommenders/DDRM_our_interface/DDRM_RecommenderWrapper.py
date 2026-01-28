#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 18/12/18

@author: Maurizio Ferrari Dacrema
"""
import copy
import math
import os

import numpy as np
import torch
from Utils.PyTorch.Cython.DataIterator import BPRIterator as BPRIterator_cython

import DiffusionRecommenders.DDRM_our_interface.diffusion as gd
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.BaseTempFolder import BaseTempFolder
from Recommenders.DataIO import DataIO
from Recommenders.Incremental_Training_Early_Stopping import Incremental_Training_Early_Stopping
from Utils.PyTorch.DataIterator import BPRIterator
from Utils.PyTorch.utils import clone_pytorch_model_to_numpy_dict



class DDRM_RecommenderWrapper(BaseRecommender, Incremental_Training_Early_Stopping, BaseTempFolder):
    RECOMMENDER_NAME = "DDRM_RecommenderWrapper"



    def __init__(self, URM_train, backbone_model_state, use_cython_sampler=True, use_gpu=False, verbose=False):
        super(DDRM_RecommenderWrapper, self).__init__(URM_train, verbose=verbose)

        self.backbone_model_state = backbone_model_state
        self.backbone_model = None

        self._data_iterator_class = BPRIterator_cython if use_cython_sampler else BPRIterator

        if use_gpu:
            assert torch.cuda.is_available(), "GPU is requested but not available"
            self.device = torch.device("cuda:0")
            torch.cuda.empty_cache()
        else:
            self.device = torch.device("cpu:0")



    def _compute_item_score(self, user_id_array, items_to_compute=None):
        self.backbone_model.eval()
        self.user_reverse_model.eval()
        self.item_reverse_model.eval()

        with torch.no_grad():
            #users = list(validDict.keys())
            #users = shuffle_and_get_half_with_seed(users, 42)

            #users_list = []
            #test_rating_list = []
            #valid_rating_list = []
            #test_groundTrue_list = []
            #valid_groundTrue_list = []

            #total_batch = len(users) // u_batch_size + 1
            #for batch_users in utils.minibatch(users, batch_size=u_batch_size):
            #allPos = dataset.getUserPosItems(user_batch_tensor)
            #test_groundTrue = [testDict[u] for u in batch_users]
            #valid_groundTrue = [validDict[u] for u in batch_users]
            #batch_users_gpu = torch.Tensor(batch_users).long()
            #batch_users_gpu = batch_users_gpu.to(world.device)

            num_batches = math.ceil(len(user_id_array) / self.test_batch_size)
            item_scores = - np.ones((len(user_id_array), self.n_items)) * np.inf
            user_indices_array = np.arange(len(user_id_array))

            for batch in range(0, num_batches):
                end = max(1, min(len(user_id_array), (batch + 1) * self.test_batch_size))
                batch_users_ids = user_id_array[batch * self.test_batch_size:end]
                batch_index = user_indices_array[batch * self.test_batch_size:end]
                #users_profiles = self.URM_train[batch_users_ids]

                user_id_tensor = torch.Tensor(batch_users_ids).long()

                pos_items_list = []
                for user in batch_users_ids:
                    pos_items_list.append(self.URM_train[user].nonzero()[1])

                scores = self.backbone_model.getUsersRating(user_id_tensor, pos_items_list, self.user_reverse_model,
                                                                 self.item_reverse_model, self.diffusion).detach().cpu().numpy()

            #    valid_exclude_index = []
            #    valid_exclude_items = []
            #    valid_items = dataset.getUserValidItems(batch_users)  # exclude validation items
            #    for range_i, items in enumerate(allPos):
            #        valid_exclude_index.extend([range_i] * len(items))
            #        valid_exclude_items.extend(items)
            #
            #    test_exclude_index = valid_exclude_index[:]
            #    test_exclude_items = valid_exclude_items[:]
            #
            #    for range_i, items in enumerate(valid_items):
            #        test_exclude_index.extend([range_i] * len(items))
            #        test_exclude_items.extend(items)
            #
            #    # get the exclu the rating of test and valid
            #    test_rating = valid_rating.clone()
            #    valid_rating[valid_exclude_index, valid_exclude_items] = -(1 << 10)
            #    test_rating[test_exclude_index, test_exclude_items] = -(1 << 10)
            #
            #    # _, rating_K = torch.topk(rating, k=max_K, largest=False)
            #    _, test_rating_K = torch.topk(test_rating, k=max_K)
            #    _, valid_rating_K = torch.topk(valid_rating, k=max_K)
            #    test_rating = test_rating_K.cpu().numpy()
            #    valid_rating = valid_rating_K.cpu().numpy()
            #
            #    del test_rating, valid_rating
            #    users_list.append(batch_users)
            #
            #    test_rating_list.extend(test_rating_K.cpu())
            #    valid_rating_list.extend(valid_rating_K.cpu())  # shape: n_batch, user_bs, max_k
            #    test_groundTrue_list.extend(test_groundTrue)
            #    valid_groundTrue_list.extend(valid_groundTrue)
            ## ipdb.set_trace()
            #assert total_batch == len(users_list)
            #test_precision, test_recall, test_NDCG, test_MRR = computeTopNAccuracy(test_groundTrue_list,
            #                                                                       test_rating_list,
            #                                                                       [10, 20, 50, 100])
            #valid_precision, valid_recall, valid_NDCG, valid_MRR = computeTopNAccuracy(valid_groundTrue_list,
            #                                                                           valid_rating_list,
            #                                                                           [10, 20, 50, 100])

                # Put the predictions in the correct items
                if items_to_compute is not None:
                    item_scores[batch_index, items_to_compute] = scores[:, items_to_compute]
                else:
                    item_scores[batch_index, :] = scores

        return item_scores



    def _init_model(self, temp_file_folder):
        """
        This function instantiates the model, it should only rely on attributes and not function parameters
        It should be used both in the fit function and in the load_model function
        :return:
        """
        torch.cuda.empty_cache()

        # Get unique temporary folder
        self.temp_file_folder = self._get_unique_temp_folder(
            input_temp_file_folder=os.path.join(temp_file_folder, '__Temp_{}_{}/'.format(self.RECOMMENDER_NAME,
                                                                                         os.getpid())))
        os.makedirs(self.temp_file_folder, exist_ok=True)

        if self.rec_model_class_name in ["LightGCN"]:
            from DiffusionRecommenders.DDRM_our_interface.DDRM_LightGCN.model import LightGCN, DNN
            from DiffusionRecommenders.DDRM_our_interface.DDRM_LightGCN.utils import BPRLoss
        elif self.rec_model_class_name in ["MF"]:
            from DiffusionRecommenders.DDRM_our_interface.DDRM_MF.model import LightGCN, DNN
            from DiffusionRecommenders.DDRM_our_interface.DDRM_MF.utils import BPRLoss
        elif self.rec_model_class_name in ["SGL"]:
            from DiffusionRecommenders.DDRM_our_interface.DDRM_SGL.model import LightGCN, DNN
            from DiffusionRecommenders.DDRM_our_interface.DDRM_SGL.utils import BPRLoss
        else:
            raise Exception("Unknown backbone model class: %s" % self.rec_model_class_name)

        self.backbone_model = LightGCN(
            self.URM_train.copy(), self.dropout, self.recdim, self.n_layers, self.keep_prob, self.A_split,
            self.sampling_noise, self.steps, self.sampling_steps, self.A_n_fold, self.device, self.temp_file_folder,
            0, None, None
        )
        self.backbone_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self.backbone_model_state.items()},
            strict=True)

        if self.backbone_model is not None:
            for param in self.backbone_model.parameters():
                param.requires_grad = False

        self.backbone_model.to(self.device)

        # define diffusion reverse model
        out_dims = eval(self.dims) + [self.recdim]
        in_dims = out_dims[::-1]
        # w_out_dims = eval(args.w_dims) + [args.recdim]
        # w_in_dims = w_out_dims[::-1]
        # user_reverse_model = register.DIFF_MODELS['transformer'](in_dims, out_dims, w_in_dims, w_out_dims, norm=args.norm)
        # user_reverse_model = user_reverse_model.to(world.device)

        # item_reverse_model = register.DIFF_MODELS['transformer'](in_dims, out_dims, w_in_dims, w_out_dims, norm=args.norm)
        # item_reverse_model = item_reverse_model.to(world.device)

        self.user_reverse_model = DNN(in_dims, out_dims, self.time_emb_size, time_type="cat", act=self.act,
                                      norm=self.norm, dropout=self.dropout_DNN)
        self.item_reverse_model = DNN(in_dims, out_dims, self.time_emb_size, time_type="cat", act=self.act,
                                      norm=self.norm, dropout=self.dropout_DNN)

        self.user_reverse_model = self.user_reverse_model.to(self.device)
        self.item_reverse_model = self.item_reverse_model.to(self.device)

        # define Gaussian Diffusion
        if self.mean_type == 'x0':
            mean_type = gd.ModelMeanType.START_X
        elif self.mean_type == 'eps':
            mean_type = gd.ModelMeanType.EPSILON
        else:
            raise ValueError("Unimplemented mean type %s" % self.mean_type)

        self.diffusion = gd.GaussianDiffusion(mean_type, self.noise_schedule, self.noise_scale, self.noise_min,
                                              self.noise_max, self.steps, self.device, self.history_num_per_term,
                                              self.beta_fixed).to(self.device)

        # define bpr
        self.bpr = BPRLoss(self.backbone_model, self.user_reverse_model, self.item_reverse_model, self.diffusion,
                           self.weight_decay, self.learning_rate, self.diff_learning_rate, self.alpha, self.drop_rate,
                           self.exponent, self.num_gradual, self.beta)



    def fit(self,
            epochs=50,
            weight_decay=1e-4,
            learning_rate=0.001,
            diff_learning_rate=0.001,
            batch_size=2048,

            # Diffusion
            mean_type='x0',
            noise_schedule='linear-var',
            noise_scale=5e-3,
            noise_min=0.005,
            noise_max=0.01,
            steps=2,
            sampling_noise=False,
            sampling_steps=2,
            time_emb_size=10,
            history_num_per_term=10,
            beta_fixed=True,

            # model
            norm=False,
            dropout=0.5,
            rec_model_class="LightGCN",
            dims="[200,600]",
            recdims=64,
            if_dropout=0,
            n_layers=3,
            keep_prob=0.6,
            dropout_DNN=0.5,
            A_n_fold=100,
            A_split=False,
            act='tanh',
            test_batch_size=800,

            # BPR
            alpha=0.1,
            drop_rate=0.2,
            exponent=1,
            num_gradual=30000,
            beta=0.2,

            temp_file_folder="",
            seed=None,

            # These are standard
            **earlystopping_kwargs
            ):

        self.epochs = epochs
        self.mean_type = mean_type
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.sampling_noise = sampling_noise
        self.sampling_steps = sampling_steps
        self.norm = norm
        self.time_emb_size = time_emb_size
        self.history_num_per_term = history_num_per_term
        self.beta_fixed = beta_fixed
        self.test_batch_size = test_batch_size

        self.rec_model_class_name = rec_model_class
        self.dims = dims
        self.recdim = recdims
        self.dropout = if_dropout
        self.n_layers = n_layers
        self.keep_prob = keep_prob
        self.dropout_DNN = dropout_DNN
        self.A_split = A_split
        self.A_n_fold = A_n_fold
        self.act = act

        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.diff_learning_rate = diff_learning_rate
        self.alpha = alpha
        self.drop_rate = drop_rate
        self.exponent = exponent
        self.num_gradual = num_gradual
        self.beta = beta
        self.batch_size = batch_size

        self._data_iterator = self._data_iterator_class(self.URM_train, batch_size=self.batch_size,
                                                        set_n_samples_to_draw=self.URM_train.nnz)
        self._init_model(temp_file_folder)

        #dataset = DiffData(path=self.data_path)
        #self.train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)

        ###############################################################################
        ### This is a standard training with early stopping part, most likely you won't need to change it

        self._prepare_model_for_validation()
        self._update_best_model()

        self._train_with_early_stopping(epochs,
                                        algorithm_name=self.RECOMMENDER_NAME,
                                        **earlystopping_kwargs)

        self._print("Training complete")
        self.item_reverse_model_state = self.item_reverse_model_state_best
        self.item_reverse_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self.item_reverse_model_state_best.items()},
            strict=True)

        self.user_reverse_model_state = self.user_reverse_model_state_best
        self.user_reverse_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self.user_reverse_model_state_best.items()},
            strict=True)

        self.backbone_model_state = self.backbone_model_state_best
        self.backbone_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self.backbone_model_state.items()},
            strict=True)



    def _prepare_model_for_validation(self):
        with torch.no_grad():
            self.item_reverse_model.eval()
            self.user_reverse_model.eval()
            self.backbone_model.eval()
            self.item_reverse_model_state = clone_pytorch_model_to_numpy_dict(self.item_reverse_model)
            self.user_reverse_model_state = clone_pytorch_model_to_numpy_dict(self.user_reverse_model)
            self.backbone_model_state = clone_pytorch_model_to_numpy_dict(self.backbone_model)
            self.item_reverse_model.train()
            self.user_reverse_model.train()
            self.backbone_model.train()



    def _update_best_model(self):
        self.item_reverse_model_state_best = copy.deepcopy(self.item_reverse_model_state)
        self.user_reverse_model_state_best = copy.deepcopy(self.user_reverse_model_state)
        self.backbone_model_state_best = copy.deepcopy(self.backbone_model_state)



    def _run_epoch(self, currentEpoch):
        #best_recall = 0
        #best_epoch = 0
        #recall_list = []
        #cnt = 0
        #iter = 0
        #for param in self.backbone_model.parameters():
        #    param.requires_grad = False
        #for epoch in range(world.TRAIN_epochs):
        self.backbone_model.train()
        self.user_reverse_model.train()
        self.item_reverse_model.train()
        # print(user_reverse_model)
        #bpr_: utils.BPRLoss = bpr
        #self.train_loader.dataset.get_pair_bpr()
        aver_loss = 0.
        idx = 0
        for batch_i, (batch_users, batch_pos, batch_neg) in enumerate(self._data_iterator):  #train_loader:
            batch_users = batch_users.to(self.device)
            batch_pos = batch_pos.to(self.device)
            batch_neg = batch_neg.to(self.device)
            loss = self.bpr.call_bpr(batch_users, batch_pos, batch_neg, None)  #iter)
            aver_loss += loss
            idx += 1
        #aver_loss = aver_loss / idx
        print(f'EPOCH[{currentEpoch}/{self.epochs}] loss:{aver_loss}')



    def save_model(self, folder_path, file_name=None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {
            "epoch": self.epochs,
            "weight_decay": self.weight_decay,
            "learning_rate": self.learning_rate,
            "diff_learning_rate": self.diff_learning_rate,
            "batch_size": self.batch_size,

            # Diffusion
            "mean_type": self.mean_type,
            "noise_schedule": self.noise_schedule,
            "noise_scale": self.noise_scale,
            "noise_min": self.noise_min,
            "noise_max": self.noise_max,
            "steps": self.steps,
            "sampling_noise": self.sampling_noise,
            "sampling_steps": self.sampling_steps,
            "norm": self.norm,
            "time_emb_size": self.time_emb_size,
            "history_num_per_term": self.history_num_per_term,
            "beta_fixed": self.beta_fixed,
            "test_batch_size": self.test_batch_size,

            "rec_model_class_name": self.rec_model_class_name,
            "dims": self.dims,
            "recdim": self.recdim,
            "dropout": self.dropout,
            "n_layers": self.n_layers,
            "if_dropout": self.dropout,
            "dropout_DNN": self.dropout_DNN,

            "keep_prob": self.keep_prob,
            "A_n_fold": self.A_n_fold,
            "A_split": self.A_split,
            "alpha": self.alpha,
            "act": self.act,
            "drop_rate": self.drop_rate,
            "exponent": self.exponent,
            "num_gradual": self.num_gradual,
            "beta": self.beta,

            # Model Hyperparameters
            'item_reverse_model_state': self.item_reverse_model_state,
            'user_reverse_model_state': self.user_reverse_model_state,
            'backbone_model_state': self.backbone_model_state,
        }

        dataIO = DataIO(folder_path=folder_path)
        dataIO.save_data(file_name=file_name, data_dict_to_save=data_dict_to_save)

        self._print("Saving complete")



    def load_model(self, folder_path, file_name=None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Loading model from file '{}'".format(folder_path + file_name))

        # Reload the attributes dictionary
        dataIO = DataIO(folder_path=folder_path)
        data_dict = dataIO.load_data(file_name=file_name)

        for attrib_name in data_dict.keys():
            if not attrib_name.startswith("model_"):
                self.__setattr__(attrib_name, data_dict[attrib_name])

        self._init_model(folder_path)

        self.item_reverse_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in
             data_dict["item_reverse_model_state"].items()}, strict=True)

        self.user_reverse_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in
             data_dict["user_reverse_model_state"].items()}, strict=True)

        self.backbone_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in
             data_dict["backbone_model_state"].items()}, strict=True)

        self._print("Loading complete")
