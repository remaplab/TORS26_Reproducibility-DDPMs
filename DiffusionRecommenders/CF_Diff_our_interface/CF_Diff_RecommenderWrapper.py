#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 18/12/18

@author: Maurizio Ferrari Dacrema
"""
import copy
import math

import numpy as np
import scipy.sparse as sps
import torch
from tqdm import tqdm

from DiffusionRecommenders.CF_Diff_github.models import gaussian_diffusion as gd
from DiffusionRecommenders.CF_Diff_our_interface.CAM_AE import CAM_AE
from DiffusionRecommenders.CF_Diff_our_interface.CAM_AE_multihops import CAM_AE_multihops
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.DataIO import DataIO
from Recommenders.Incremental_Training_Early_Stopping import Incremental_Training_Early_Stopping
from Utils.PyTorch.utils import get_optimizer, clone_pytorch_model_to_numpy_dict



class CF_Diff_RecommenderWrapper(BaseRecommender, Incremental_Training_Early_Stopping):
    RECOMMENDER_NAME = "CF_Diff_RecommenderWrapper"



    def __init__(self, URM_train, multi_hop_data, use_gpu=True, verbose=True):
        super(CF_Diff_RecommenderWrapper, self).__init__(URM_train, verbose)

        self.multi_hop_data = multi_hop_data.copy()

        if use_gpu:
            assert torch.cuda.is_available(), "GPU is requested but not available"
            self.device = torch.device("cuda:0")
            torch.cuda.empty_cache()
        else:
            self.device = torch.device("cpu:0")

        self.warm_user_ids = np.arange(0, self.n_users)[np.ediff1d(sps.csr_matrix(self.URM_train).indptr) > 0]



    def _compute_item_score(self, user_id_array, items_to_compute=None):
        if not hasattr(self, 'test_batch_size'):
            self.test_batch_size = 1000

        self.CAM_AE_model.eval()

        num_batches = math.ceil(len(user_id_array) / self.test_batch_size)
        item_scores = - np.ones((len(user_id_array), self.n_items)) * np.inf
        user_indices_array = np.arange(len(user_id_array))

        with torch.no_grad():

            # for bnum, st_idx in enumerate(range(0, self.n_users, self.batch_size)):
            # end_idx = min(st_idx + self.batch_size, self.n_users)

            for batch in range(0, num_batches):
                end = max(1, min(len(user_id_array), (batch + 1) * self.test_batch_size))
                batch_users_ids = user_id_array[batch * self.test_batch_size:end]
                batch_index = user_indices_array[batch * self.test_batch_size:end]

                user_batch_tensor = self.URM_train[batch_users_ids]
                user_batch_tensor = torch.sparse_csr_tensor(user_batch_tensor.indptr,
                                                            user_batch_tensor.indices,
                                                            user_batch_tensor.data,
                                                            size=user_batch_tensor.shape, dtype=torch.float32,
                                                            device=self.device, requires_grad=False).to_dense()

                guidance_batch_tensor = self.multi_hop_data[batch_users_ids]
                guidance_batch_tensor = torch.sparse_csr_tensor(guidance_batch_tensor.indptr,
                                                                guidance_batch_tensor.indices,
                                                                guidance_batch_tensor.data,
                                                                size=guidance_batch_tensor.shape, dtype=torch.float32,
                                                                device=self.device, requires_grad=False).to_dense()

                predict_batch = self.diffusion.p_sample(self.CAM_AE_model,
                                                        user_batch_tensor,
                                                        guidance_batch_tensor,
                                                        self.sampling_steps,
                                                        self.sampling_noise).detach().cpu().numpy()

                if items_to_compute is not None:
                    item_scores[batch_index, items_to_compute] = predict_batch[:, items_to_compute]
                else:
                    item_scores[batch_index, :] = predict_batch

        return item_scores



    def fit(self,
            epochs=1000,
            batch_size=128,
            test_batch_size=1000,
            learning_rate=0.0001,
            weight_decay=0.0,
            # Additional Hyperparameters added by us
            # the default value produces the original setting
            sgd_mode='adam-w',

            # params for diffusion
            mean_type='x0',
            noise_schedule='linear-var',
            noise_scale=0.01,
            noise_min=0.001,
            noise_max=0.01,
            steps=20,
            reweight=True,
            sampling_steps=0,
            sampling_noise=False,
            history_num_per_term=10,
            beta_fixed=True,

            # params for CAM_AE_model
            time_emb_size=10,
            time_type='cat',
            norm=False,
            d_model=16,
            num_heads=4,  # 2 if n_hops = 2
            num_layers=2,
            dropout=0.5,
            k=512,
            n_hops=3,

            # These are standard
            **earlystopping_kwargs
            ):

        self.epochs = epochs
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        #self.learning_rate = learning_rate
        #self.weight_decay = weight_decay

        self.time_emb_size = time_emb_size
        self.time_type = time_type
        self.norm = norm
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

        self.mean_type = mean_type
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.reweight = reweight
        self.sampling_steps = sampling_steps
        self.sampling_noise = sampling_noise
        self.history_num_per_term = history_num_per_term
        self.beta_fixed = beta_fixed
        self.k = k

        self.n_hops = n_hops

        self._init_model()
        self._optimizer = get_optimizer(sgd_mode.lower(), self.CAM_AE_model, learning_rate, weight_decay)

        ###############################################################################
        ### This is a standard training with early stopping part, most likely you won't need to change it

        # Initializing for epoch 0
        self._prepare_model_for_validation()
        self._update_best_model()

        self._train_with_early_stopping(epochs,
                                        algorithm_name=self.RECOMMENDER_NAME,
                                        **earlystopping_kwargs)

        self._print("Training complete")
        self.CAM_AE_model_state = self.CAM_AE_model_state_best
        self.CAM_AE_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in self.CAM_AE_model_state_best.items()},
            strict=True)



    def _init_model(self):
        """
        This function instantiates the model, it should only rely on attributes and not function parameters
        It should be used both in the fit function and in the load_model function
        :return:
        """
        torch.cuda.empty_cache()

        # Build Gaussian Diffusion
        if self.mean_type == 'x0':
            mean_type = gd.ModelMeanType.START_X
        elif self.mean_type == 'eps':
            mean_type = gd.ModelMeanType.EPSILON
        else:
            raise ValueError("Unimplemented mean type %s" % self.mean_type)

        self.diffusion = gd.GaussianDiffusion(mean_type,
                                              self.noise_schedule,
                                              self.noise_scale,
                                              self.noise_min,
                                              self.noise_max,
                                              self.steps,
                                              self.device,
                                              self.history_num_per_term,
                                              self.beta_fixed).to(self.device)

        # Build CAM_AE
        if self.n_hops == 2:
            self.CAM_AE_model = CAM_AE(self.d_model,
                                       self.num_heads,
                                       self.num_layers,
                                       self.n_items,
                                       self.time_emb_size,
                                       self.k,
                                       self.time_type,
                                       self.norm,
                                       self.dropout).to(self.device)
        elif self.n_hops == 3:
            self.CAM_AE_model = CAM_AE_multihops(self.d_model,
                                                 self.num_heads,
                                                 self.num_layers,
                                                 self.n_items,
                                                 self.time_emb_size,
                                                 self.k,
                                                 self.time_type,
                                                 self.norm,
                                                 self.dropout).to(self.device)
        #self.optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        # print("models are ready.")

        #self._model.eval()



    def _prepare_model_for_validation(self):
        with torch.no_grad():
            self.CAM_AE_model.eval()
            self.CAM_AE_model_state = clone_pytorch_model_to_numpy_dict(self.CAM_AE_model)
            self.CAM_AE_model.train()



    def _update_best_model(self):
        self.CAM_AE_model_state_best = copy.deepcopy(self.CAM_AE_model_state)



    def _run_epoch(self, currentEpoch):
        ############self.CAM_AE_model.train()
        ############start_time = time.time()
        ############
        ############batch_count = 0
        ############total_loss = 0.0
        ############
        ############for user_profile_batch, multi_hop_guidance_batch in zip(self.data_iterator, self.data_iterator_multi_hop):
        ############    user_profile_batch = user_profile_batch.to(self.device)
        ############    multi_hop_guidance_batch = multi_hop_guidance_batch.to(self.device)
        ############    batch_count += 1
        ############    self._optimizer.zero_grad()
        ############    losses = self.diffusion.training_losses(self.CAM_AE_model, user_profile_batch, multi_hop_guidance_batch,
        ############                                            self.reweight)
        ############    loss = losses["loss"].mean()
        ############    total_loss += loss
        ############    loss.backward()
        ############    self._optimizer.step()

        self.CAM_AE_model.train()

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

            # Transferring only the sparse data to reduce the data transfer
            #user_batch_ids = torch.LongTensor(np.random.choice(self.warm_user_ids, size=self.batch_size))
            end = min(len(shuffled_warm_users), (batch + 1) * self.batch_size)
            user_batch_ids = torch.LongTensor(shuffled_warm_users[batch * self.batch_size:end])
            user_batch_tensor = self.URM_train[user_batch_ids]
            user_batch_tensor = torch.sparse_csr_tensor(user_batch_tensor.indptr,
                                                        user_batch_tensor.indices,
                                                        user_batch_tensor.data,
                                                        size=user_batch_tensor.shape, dtype=torch.float32,
                                                        device=self.device, requires_grad=False).to_dense()

            guidance_batch_tensor = self.multi_hop_data[user_batch_ids]
            guidance_batch_tensor = torch.sparse_csr_tensor(guidance_batch_tensor.indptr,
                                                            guidance_batch_tensor.indices,
                                                            guidance_batch_tensor.data,
                                                            size=guidance_batch_tensor.shape, dtype=torch.float32,
                                                            device=self.device, requires_grad=False).to_dense()

            losses = self.diffusion.training_losses(self.CAM_AE_model, user_batch_tensor, guidance_batch_tensor,
                                                    self.reweight)
            loss = losses["loss"].mean()

            # Compute gradients given current loss
            loss.backward()
            total_loss += loss.item()

            # Apply gradient using the selected _optimizer
            self._optimizer.step()



    def save_model(self, folder_path, file_name=None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        data_dict_to_save = {
            'time_emb_size': self.time_emb_size,
            'time_type': self.time_type,
            'norm': self.norm,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout,

            'mean_type': self.mean_type,
            'noise_schedule': self.noise_schedule,
            'noise_scale': self.noise_scale,
            'noise_min': self.noise_min,
            'noise_max': self.noise_max,
            'steps': self.steps,
            'reweight': self.reweight,
            'sampling_steps': self.sampling_steps,
            'sampling_noise': self.sampling_noise,
            'history_num_per_term': self.history_num_per_term,
            'beta_fixed': self.beta_fixed,

            'CAM_AE_model_state': self.CAM_AE_model_state,
            'n_hops': self.n_hops,
            'k': self.k,
            'test_batch_size': self.test_batch_size
        }

        # Do not change this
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
            self.__setattr__(attrib_name, data_dict[attrib_name])

        self._init_model()
        self.CAM_AE_model.load_state_dict(
            {key: torch.from_numpy(value).to(self.device) for key, value in data_dict["CAM_AE_model_state"].items()},
            strict=True)

        self._print("Loading complete")
