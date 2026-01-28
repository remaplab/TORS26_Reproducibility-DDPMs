import math
import os.path

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from DiffusionRecommenders.GiffCF_our_interface.giff_cf import GiffCF

try:
    import tensorflow as tf
except ImportError:
    print("Tensorflow is not available")

from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.BaseTempFolder import BaseTempFolder
from Recommenders.DataIO import DataIO
from Recommenders.Incremental_Training_Early_Stopping import Incremental_Training_Early_Stopping



class GiffCF_RecommenderWrapper(BaseRecommender, Incremental_Training_Early_Stopping, BaseTempFolder):
    RECOMMENDER_NAME = "GiffCF_RecommenderWrapper"



    def __init__(self, URM_train, verbose=True, use_gpu=False):
        super(GiffCF_RecommenderWrapper, self).__init__(URM_train, verbose)

        if use_gpu:
            assert len(tf.config.list_physical_devices('GPU')) >= 1, "GPU is requested but not available"
        else:
            tf.config.set_visible_devices([], 'GPU')

        self.warm_user_ids = np.arange(0, self.n_users)[np.ediff1d(sp.csr_matrix(self.URM_train).indptr) > 0]



    def _compute_item_score(self, user_id_array, items_to_compute=None):
        if not hasattr(self, 'test_batch_size'):
            self.test_batch_size = 500

        num_batches_per_epoch = math.ceil(len(user_id_array) / self.test_batch_size)
        item_scores = - np.ones((len(user_id_array), self.n_items)) * np.inf
        user_indices_array = np.arange(len(user_id_array))

        for batch in range(0, num_batches_per_epoch):
            end = max(1, min(len(user_id_array), (batch + 1) * self.test_batch_size))
            batch_users_ids = user_id_array[batch * self.test_batch_size:end]
            batch_index = user_indices_array[batch * self.test_batch_size:end]
            users_profiles = self.URM_train[batch_users_ids]

            users_profiles = users_profiles.tocoo()  # SparseTensor accepts only COO format
            indices = np.mat([users_profiles.row, users_profiles.col]).transpose()
            users_profiles_tensor = tf.SparseTensor(indices, users_profiles.data,
                                                    users_profiles.shape)
            users_profiles_tensor = tf.sparse.reorder(users_profiles_tensor)  # need to be sorted by row
            users_profiles_tensor = tf.sparse.to_dense(users_profiles_tensor)
            users_profiles_mask = users_profiles_tensor > 0

            scores = tf.where(users_profiles_mask, -np.inf, self.model(users_profiles_tensor, training=False)).numpy()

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

        # Always clear the default graph if using tensorflow
        #tf.reset_default_graph()
        #tf.config.optimizer_options.global_jit_level = tf.OptimizerOptions.OFF

        self.set_cache_folders(temp_file_folder)

        self.model = GiffCF(
            interaction=sp.csr_array(self.URM_train.copy()),
            cache_path=self.cache_folder,
            embed_dim=self.embedding_dim,
            activation=self.activation,
            initializer=self.initializer,
            dropout=self.dropout,
            norm_ord=self.norm_ord,
            T=self.steps,
            t=self.t,
            alpha=self.alpha,
            ideal_weight=int(self.ideal_weight),
            ideal_cutoff=self.ideal_cutoff,
            noise_decay=self.noise_decay,
            noise_scale=self.noise_scale,
            n_items=self.n_items,
            time_embed_dim=self.time_embed_dim,
            mixer_hidden_dim=self.mixer_hidden_dim
        )

        self.model(self.URM_train[:1].toarray())  # Build model
        self.model.summary(expand_nested=self.verbose)



    def fit(self,
            epochs=100,

            embedding_dim=200,
            activation='swish',
            initializer='glorot_uniform',
            dropout=0.5,
            norm_ord=1,
            steps=3,
            t=None,
            alpha=1.5,
            ideal_weight=0.0,
            ideal_cutoff=200,
            noise_decay=1.0,
            noise_scale=0.0,

            sgd_mode='adam',
            learning_rate=1e-3,
            weight_decay=0.0,
            #sgd_mode2='adam',
            #learning_rate2=1e-3,
            #weight_decay2=0.0,
            batch_size=100,
            test_batch_size=1000,
            time_embed_dim=20,
            mixer_hidden_dim=2,

            # These are standard
            temp_file_folder=None,
            **earlystopping_kwargs
            ):

        self.embedding_dim = embedding_dim
        self.activation = activation
        self.initializer = initializer
        self.dropout = dropout
        self.norm_ord = norm_ord
        self.steps = steps
        self.t = t
        self.alpha = alpha
        self.ideal_weight = ideal_weight

        if ideal_cutoff < 1:
            ideal_cutoff *= self.n_items
            if ideal_cutoff <= 0:
                ideal_cutoff += 1
        self.ideal_cutoff = ideal_cutoff
        self.noise_decay = noise_decay
        self.noise_scale = noise_scale
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.time_embed_dim = time_embed_dim
        self.mixer_hidden_dim = mixer_hidden_dim

        # Get unique temporary folder
        self._init_model(temp_file_folder)

        optimizer1, optimizer2 = None, None
        if sgd_mode == "adam":
            optimizer1 = tf.keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=weight_decay)
            optimizer2 = tf.keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=weight_decay)

        self.model.compile(optimizers=[optimizer1, optimizer2], learning_rates=[learning_rate, learning_rate],
                           weight_decays=[weight_decay, weight_decay])

        ###############################################################################
        ### This is a standard training with early stopping part, most likely you won't need to change it

        self._update_best_model()

        self._train_with_early_stopping(epochs, algorithm_name=self.RECOMMENDER_NAME, **earlystopping_kwargs)

        self.load_model(self.temp_file_folder, file_name="_best_model")

        self._clean_temp_folder(temp_file_folder=self.temp_file_folder)

        print("{}: Training complete".format(self.RECOMMENDER_NAME))



    def _prepare_model_for_validation(self):
        pass



    def _update_best_model(self):
        self.save_model(self.temp_file_folder, file_name="_best_model")



    def _run_epoch(self, currentEpoch):
        # Reset the metrics at the start of the next epoch
        self.model.loss_tracker.reset_state()

        num_batches_per_epoch = math.ceil(len(self.warm_user_ids) / self.batch_size)
        shuffled_warm_users = self.warm_user_ids.copy()
        np.random.shuffle(shuffled_warm_users)

        if self.verbose:
            batch_iterator = tqdm(range(0, num_batches_per_epoch))
        else:
            batch_iterator = range(0, num_batches_per_epoch)

        #for bnum, st_idx in enumerate(range(0, self.n_users, self.batch_size)):
            #end_idx = min(st_idx + self.batch_size, self.n_users)

        for batch in batch_iterator:
            end = min(len(shuffled_warm_users), (batch + 1) * self.batch_size)
            batch_users_ids = shuffled_warm_users[batch * self.batch_size:end]
            X = self.URM_train[batch_users_ids]

            if sp.isspmatrix(X):
                X = X.toarray()
            X = X.astype('float32')

            self.model.train_step(X)



    def save_model(self, folder_path, file_name=None):

        if file_name is None:
            file_name = self.RECOMMENDER_NAME

        self._print("Saving model in file '{}'".format(folder_path + file_name))

        self.model.save_weights(folder_path + file_name + "_weights", overwrite=True)#.expect_partial()

        data_dict_to_save = {
            "embedding_dim": self.embedding_dim,
            "activation": self.activation,
            "initializer": self.initializer,
            "dropout": self.dropout,
            "norm_ord": self.norm_ord,
            "steps": self.steps,
            "t": self.t,
            "alpha": self.alpha,
            "ideal_weight": self.ideal_weight,
            "ideal_cutoff": self.ideal_cutoff,
            "noise_decay": self.noise_decay,
            "noise_scale": self.noise_scale,
            "time_embed_dim": self.time_embed_dim,
            "mixer_hidden_dim": self.mixer_hidden_dim,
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

        self._init_model(folder_path)
        self.model.load_weights(folder_path + file_name + "_weights")

        self._print("Loading complete")



    def set_cache_folders(self, temp_folder):
        # Get unique temporary folder
        self.temp_file_folder = self._get_unique_temp_folder(
            input_temp_file_folder=os.path.join(temp_folder, '__Temp_{}_{}/'.format(self.RECOMMENDER_NAME,
                                                                                         os.getpid())))
        self.cache_folder = os.path.join(temp_folder, 'cache')
        os.makedirs(self.cache_folder, exist_ok=True)
