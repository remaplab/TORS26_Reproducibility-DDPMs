#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 28/04/2024

@author: Maurizio Ferrari Dacrema
"""
import copy
import importlib
import math

import numpy as np
import scipy.sparse as sps
import torch
from tqdm import tqdm

from DiffusionRecommenders.DiffRec_our_interface import latent_gaussian_diffusion as gaussian_diffusion, Autoencoder
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.DataIO import DataIO
from Recommenders.Incremental_Training_Early_Stopping import Incremental_Training_Early_Stopping

DNN = importlib.import_module("DiffusionRecommenders.DiffRec_github.LT-DiffRec.models.DNN")

from Utils.PyTorch.utils import get_optimizer, clone_pytorch_model_to_numpy_dict



class LTDiffRec_RecommenderWrapper(BaseRecommender, Incremental_Training_Early_Stopping):
    RECOMMENDER_NAME = "LT-DiffRec_RecommenderWrapper"



    def __init__(self, URM_train, time_info_train, item_embeddings, verbose=True, use_gpu=False):
        super(LTDiffRec_RecommenderWrapper, self).__init__(URM_train, verbose=verbose)

        self.item_embeddings_AE = torch.from_numpy(item_embeddings)
        self.time_info_train = time_info_train

        if use_gpu:
            assert torch.cuda.is_available(), "GPU is requested but not available"
            self.device = torch.device("cuda:0")
            torch.cuda.empty_cache()
        else:
            self.device = torch.device("cpu:0")

        self.warm_user_ids = np.arange(0, self.n_users)[np.ediff1d(sps.csr_matrix(self.URM_train).indptr) > 0]



    def _compute_item_score(self, user_id_array, items_to_compute=None):
        self._model_DNN.eval()
        self.autoencoder.eval()

        if self.n_cate_AE > 1:
            category_map = self.autoencoder.category_map.to(self.device)

        with torch.no_grad():

            user_batch_tensor = self.URM_train[user_id_array]
            user_batch_tensor = torch.sparse_csr_tensor(user_batch_tensor.indptr,
                                                        user_batch_tensor.indices,
                                                        user_batch_tensor.data,
                                                        size=user_batch_tensor.shape, dtype=torch.float32,
                                                        device=self.device, requires_grad=False).to_dense()

            _, batch_latent, _ = self.autoencoder.Encode(user_batch_tensor)
            predict_batch = self._model_diffusion.p_sample(self._model_DNN,
                                                           batch_latent,
                                                           self.inference_steps,
                                                           self.sampling_noise)
            predict_batch = self.autoencoder.Decode(predict_batch)  # [batch_size, n1_items + n2_items + n3_items]
            #predict_batch = predict_batch.detach().cpu().numpy()

            if self.n_cate_AE > 1:
                category_map_idx = torch.argsort(category_map)
                predict_batch = predict_batch[:, category_map_idx]

            predict_batch = predict_batch.cpu().numpy()

        if items_to_compute is not None:
            item_scores = - np.ones((len(user_id_array), self.n_items)) * np.inf
            item_scores[:, items_to_compute] = predict_batch[:, items_to_compute]
        else:
            item_scores = predict_batch

        return item_scores



    def _init_model(self):
        """
        This function instantiates the model, it should only rely on attributes and not function parameters
        It should be used both in the fit function and in the load_model function
        :return:
        """

        torch.cuda.empty_cache()
        self._reweight_URM_train_by_time()

        ### Build Gaussian Diffusion ###
        if self.mean_type == 'x0':
            mean_type = gaussian_diffusion.ModelMeanType.START_X
        elif self.mean_type == 'eps':
            mean_type = gaussian_diffusion.ModelMeanType.EPSILON
        else:
            raise ValueError("Unimplemented mean type %s" % self.mean_type)

        in_dims_AE = self.in_dims_AE[::-1]
        self.autoencoder = Autoencoder.AutoEncoder(self.item_embeddings_AE, self.n_cate_AE, in_dims_AE,
                                                   self.out_dims_AE, self.device, self.act_func, self.reparam,
                                                   self.dropout_AE, self.cluster_ids).to(self.device)

        self._model_diffusion = gaussian_diffusion.GaussianDiffusion(mean_type,
                                                                     self.noise_schedule,
                                                                     self.noise_scale,
                                                                     self.noise_min,
                                                                     self.noise_max,
                                                                     self.steps,
                                                                     self.device,
                                                                     self.history_num_per_term,
                                                                     self.beta_fixed).to(self.device)

        ### Build MLP ###
        latent_size = in_dims_AE[-1]
        mlp_out_dims = self.dims + [latent_size]
        mlp_in_dims = mlp_out_dims[::-1]
        self._model_DNN = DNN.DNN(mlp_in_dims, mlp_out_dims, self.time_emb_size, time_type=self.time_type,
                                  norm=self.normalize, act_func=self.act_func, dropout=self.dropout).to(self.device)

        # optimizer = optim.AdamW(self._model_DNN.parameters(), lr=self.learning_rate, weight_decay=args.weight_decay)
        # param_num = 0
        # mlp_num = sum([param.nelement() for param in self._model_DNN.parameters()])
        # diff_num = sum([param.nelement() for param in self._model_diffusion.parameters()])  # 0
        # param_num = mlp_num + diff_num
        # print("Number of all parameters:", param_num)



    def fit(self,
            # Optimizer Hyperparameters
            epochs=1000,
            batch_size=400,
            learning_rate=0.0001,
            weight_decay=0.0,

            # Additional Hyperparameters added by us
            # the default value produces the original setting
            sgd_mode='adam-w',

            # Diffusion Hyperparameters
            mean_type='x0',
            noise_schedule='linear-var',
            noise_scale=0.1,
            noise_min=0.0001,
            noise_max=0.02,
            steps=100,
            reweight=True,
            inference_steps=0,
            sampling_noise=False,
            history_num_per_term=10,
            beta_fixed=False,

            normalize=False,
            time_emb_size=10,
            time_type='cat',  # cat or add

            # Model Hyperparameters
            act_func='tanh',
            dropout=0.5,
            dims=[300],

            # Auto Encoder Hyperparams
            act_func_AE='tanh',
            dropout_AE=0.1,
            learning_rate_AE=0.0001,
            weight_decay_AE=0.0,
            n_cate_AE=3,
            in_dims_AE=[300],
            out_dims_AE=[],
            lambda_AE=0.03,
            sgd_mode_AE='adam-w',
            anneal_cap=0.005,
            anneal_steps=500,
            vae_anneal_cap=0.3,
            vae_anneal_steps=200,
            reparam=True,

            # Time Weights
            w_min=0.1,
            w_max=1.0,

            # These are standard
            **earlystopping_kwargs
            ):

        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.sgd_mode = sgd_mode

        self.mean_type = mean_type
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.reweight = reweight
        self.inference_steps = inference_steps
        self.sampling_noise = sampling_noise
        self.history_num_per_term = history_num_per_term
        self.beta_fixed = beta_fixed

        self.normalize = normalize
        self.time_emb_size = time_emb_size
        self.time_type = time_type

        self.act_func = act_func
        self.dropout = dropout
        self.dims = dims

        self.dropout_AE = dropout_AE
        self.act_func_AE = act_func_AE
        self.learning_rate_AE = learning_rate_AE
        self.weight_decay_AE = weight_decay_AE
        self.n_cate_AE = n_cate_AE
        self.in_dims_AE = in_dims_AE
        self.out_dims_AE = out_dims_AE
        self.lambda_AE = lambda_AE
        self.sgd_mode_AE = sgd_mode_AE
        self.anneal_cap = anneal_cap
        self.anneal_steps = anneal_steps
        self.vae_anneal_cap = vae_anneal_cap
        self.vae_anneal_steps = vae_anneal_steps
        self.reparam = reparam

        self.w_min = w_min
        self.w_max = w_max

        self.cluster_ids = None

        self._init_model()

        self._optimizer = get_optimizer(self.sgd_mode.lower(), self._model_DNN, self.learning_rate, self.weight_decay)
        self._optimizer_AE = get_optimizer(self.sgd_mode_AE.lower(), self.autoencoder, self.learning_rate_AE,
                                           self.weight_decay_AE)

        ###############################################################################
        ### This is a standard training with early stopping part, most likely you won't need to change it

        #gc.collect()
        torch.cuda.empty_cache()

        self._prepare_model_for_validation()
        self._update_best_model()

        self._train_with_early_stopping(epochs,
                                        algorithm_name=self.RECOMMENDER_NAME,
                                        **earlystopping_kwargs)

        self._print("Training complete")
        self._model_state = self._model_DNN_state_best
        self._autoencoder_state = self._autoencoder_state_best
        self._model_DNN.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self._model_DNN_state_best.items()},
            strict=True)
        self.autoencoder.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self._autoencoder_state_best.items()},
            strict=True)



    def _prepare_model_for_validation(self):
        with torch.no_grad():
            self._model_DNN.eval()
            self.autoencoder.eval()
            self._model_DNN_state = clone_pytorch_model_to_numpy_dict(self._model_DNN)
            self._autoencoder_state = clone_pytorch_model_to_numpy_dict(self.autoencoder)
            self._model_DNN.train()
            self.autoencoder.train()



    def _update_best_model(self):
        self._model_DNN_state_best = copy.deepcopy(self._model_DNN_state)
        self._autoencoder_state_best = copy.deepcopy(self._autoencoder_state)



    def _run_epoch(self, currentEpoch):

        self._model_DNN.train()
        self.autoencoder.train()

        update_count_vae = 0
        total_loss = 0.0

        num_batches_per_epoch = math.ceil(len(self.warm_user_ids) / self.batch_size)
        shuffled_warm_users = self.warm_user_ids.copy()
        np.random.shuffle(shuffled_warm_users)

        if self.verbose:
            batch_iterator = tqdm(range(0, num_batches_per_epoch))
        else:
            batch_iterator = range(0, num_batches_per_epoch)

        for batch in batch_iterator:
            # Clear previously computed gradients
            self._optimizer.zero_grad()
            self._optimizer_AE.zero_grad()

            # Transferring only the sparse data to reduce the data transfer
            # user_batch_ids = torch.LongTensor(np.random.choice(self.warm_user_ids, size=self.batch_size))
            end = min(len(shuffled_warm_users), (batch + 1) * self.batch_size)
            user_batch_ids = torch.LongTensor(shuffled_warm_users[batch * self.batch_size:end])
            user_batch_tensor = self.URM_train[user_batch_ids]
            user_batch_tensor = torch.sparse_csr_tensor(user_batch_tensor.indptr,
                                                        user_batch_tensor.indices,
                                                        user_batch_tensor.data,
                                                        size=user_batch_tensor.shape, dtype=torch.float32,
                                                        device=self.device, requires_grad=False).to_dense()

            batch_cate, batch_latent, vae_kl = self.autoencoder.Encode(user_batch_tensor)
            losses = self._model_diffusion.training_losses(self._model_DNN, batch_latent, self.reweight)
            elbo = losses["loss"].mean()
            batch_latent_recon = losses["pred_xstart"]
            batch_recon = self.autoencoder.Decode(batch_latent_recon)

            if self.anneal_steps > 0:
                lamda = max((1. - currentEpoch / self.anneal_steps) * self.lambda_AE, self.anneal_cap)
            else:
                lamda = max(self.lambda_AE, self.anneal_cap)

            if self.vae_anneal_steps > 0:
                anneal = min(self.vae_anneal_cap, 1. * update_count_vae / self.vae_anneal_steps)
            else:
                anneal = self.vae_anneal_cap

            vae_loss = Autoencoder.compute_loss(batch_recon, batch_cate) + anneal * vae_kl  # loss from autoencoder

            if self.reweight:
                loss = lamda * elbo + vae_loss
            else:
                loss = elbo + lamda * vae_loss

            update_count_vae += 1

            # Compute gradients given current loss
            loss.backward()
            total_loss += loss

            # Apply gradient using the selected _optimizer
            self._optimizer.step()
            self._optimizer_AE.step()



    def save_model(self, folder_path, file_name=None):
        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {
            # Diffusion Hyperparameters
            'mean_type': self.mean_type,
            'noise_schedule': self.noise_schedule,
            'noise_scale': self.noise_scale,
            'noise_min': self.noise_min,
            'noise_max': self.noise_max,
            'steps': self.steps,
            'reweight': self.reweight,
            'inference_steps': self.inference_steps,
            'sampling_noise': self.sampling_noise,
            'history_num_per_term': self.history_num_per_term,
            'beta_fixed': self.beta_fixed,

            'normalize': self.normalize,
            'time_emb_size': self.time_emb_size,
            'time_type': self.time_type,

            'act_func_AE': self.act_func_AE,
            'dropout_AE': self.dropout_AE,
            'n_cate_AE': self.n_cate_AE,
            'in_dims_AE': self.in_dims_AE,
            'out_dims_AE': self.out_dims_AE,
            'lambda_AE': self.lambda_AE,
            'anneal_cap': self.anneal_cap,
            'anneal_steps': self.anneal_steps,
            'vae_anneal_cap': self.vae_anneal_cap,
            'vae_anneal_steps': self.vae_anneal_steps,
            'reparam': self.reparam,

            # Model Hyperparameters
            'dims': self.dims,
            'dropout': self.dropout,
            'act_func': self.act_func,

            # Time weights Hyperparameters
            'w_min': self.w_min,
            'w_max': self.w_max,

            "_model_DNN_state": self._model_DNN_state,
            "_autoencoder_state": self._autoencoder_state,
            "cluster_ids": self.autoencoder.cluster_ids.numpy(),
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

        self.cluster_ids = torch.from_numpy(self.cluster_ids)
        self._init_model()

        self._model_DNN.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in data_dict["_model_DNN_state"].items()},
            strict=True)
        self.autoencoder.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in data_dict["_autoencoder_state"].items()},
            strict=True)

        self._print("Loading complete")



    def _reweight_URM_train_by_time(self):
        # uid_max = 0
        # iid_max = 0
        train_dict = {}

        # for uid, iid in train_list:
        for uid, iid in self.time_info_train:
            if uid not in train_dict:
                train_dict[uid] = []
            train_dict[uid].append(iid)
        #    if uid > uid_max:
        #        uid_max = uid
        #    if iid > iid_max:
        #        iid_max = iid
        #
        # n_user = uid_max + 1
        # n_item = iid_max + 1
        # print(f'user num: {n_user}')
        # print(f'item num: {n_item}')

        train_weight = []
        train_list = []
        for uid in train_dict:
            int_num = len(train_dict[uid])
            weight = np.linspace(self.w_min, self.w_max, int_num)
            train_weight.extend(weight)
            for iid in train_dict[uid]:
                train_list.append([uid, iid])
        train_list = np.array(train_list)
        URM_train_old = self.URM_train
        self.URM_train = sps.csr_matrix((train_weight, (train_list[:, 0], train_list[:, 1])),
                                        dtype='float64', shape=(self.n_users, self.n_items))

        if self.w_min > 0.0:
            old_nonzero = URM_train_old.nonzero()
            new_nonzero = self.URM_train.nonzero()
            assert (old_nonzero[0] == new_nonzero[0]).all()
            assert (old_nonzero[1] == new_nonzero[1]).all()
