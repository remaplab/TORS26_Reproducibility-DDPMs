import os
from itertools import permutations

import numpy as np
from joblib import Parallel, delayed

from DiffusionRecommenders.PredefinedPredictionRecommender import PredefinedPredictionRecommender
from Evaluation.Evaluator import EvaluatorHoldout, get_result_string_df
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from HyperparameterTuning.SearchSingleCase import SearchSingleCase
from Recommenders.DataIO import DataIO



def _evaluate_on_test_removing_validation_interactions(rec_instance,
                                                       experiment_configuration,
                                                       output_folder_path,
                                                       output_file_name_root):
    dataIO = DataIO(output_folder_path)

    if os.path.exists(os.path.join(output_folder_path, output_file_name_root + "_metadata.zip")):
        metadata_dict = dataIO.load_data(output_file_name_root + "_metadata")
    else:
        metadata_dict = {}

    if ("result_on_test_no_validation_best_df" not in metadata_dict.keys() or
            metadata_dict["result_on_test_no_validation_best_df"] is None):
        evaluator_test_no_val = EvaluatorHoldout(
            experiment_configuration.evaluator_test.URM_test,
            cutoff_list=experiment_configuration.evaluator_test.cutoff_list,
            seen_interactions=experiment_configuration.evaluator_validation.URM_test + experiment_configuration.URM_train
        )

        rec_instance.load_model(output_folder_path, output_file_name_root + "_best_model")
        results_df, _ = evaluator_test_no_val.evaluateRecommender(rec_instance)

        metadata_dict["result_on_test_no_validation_best_df"] = results_df
        dataIO.save_data(data_dict_to_save=metadata_dict.copy(), file_name=output_file_name_root + "_metadata")

        print(get_result_string_df(results_df))



def evaluate_on_test_removing_validation_interactions(recommender_class,
                                                      experiment_configuration,
                                                      recommender_input_args,
                                                      output_folder_path,
                                                      output_file_name_root):
    rec_instance = recommender_class(*recommender_input_args.CONSTRUCTOR_POSITIONAL_ARGS,
                                     **recommender_input_args.CONSTRUCTOR_KEYWORD_ARGS)
    _evaluate_on_test_removing_validation_interactions(rec_instance, experiment_configuration, output_folder_path,
                                                       output_file_name_root)



def save_items_list_recommendations(results_file_name, results_folder_path, test_predict_items, valid_predict_items):
    # Save recommendations list prediction
    data_dict_to_save = {"rec_list_pred_val": valid_predict_items, "rec_list_pred_test": test_predict_items}
    dataIO = DataIO(folder_path=results_folder_path)
    dataIO.save_data(file_name=results_file_name, data_dict_to_save=data_dict_to_save)
    return data_dict_to_save



def load_items_list_recommendations(results_folder_path, results_file_name):
    # Save recommendations list prediction
    dataIO = DataIO(folder_path=results_folder_path)
    data_dict = dataIO.load_data(file_name=results_file_name)
    return data_dict



def _article_checkpoint_evaluation(recommender_class, dataset_name, experiment_configuration, result_folder_path,
                                   test_shared_model_checkpoint_fn, use_gpu):
    output_file_name_root = recommender_class.RECOMMENDER_NAME + "_shared_checkpoint"
    if os.path.exists(os.path.join(result_folder_path, output_file_name_root + ".zip")):
        recommendations_dict = load_items_list_recommendations(result_folder_path, output_file_name_root)
    else:
        recommendations_dict = test_shared_model_checkpoint_fn(dataset_name, result_folder_path, output_file_name_root, use_gpu)
    rec_instance = PredefinedPredictionRecommender(experiment_configuration.URM_train,
                                                   recommendations_dict['rec_list_pred_test'],
                                                   verbose=True)
    # Only used to create the _metadata dict
    search = SearchSingleCase(PredefinedPredictionRecommender, experiment_configuration.evaluator_validation,
                              None, verbose=True)

    recommender_input_args = SearchInputRecommenderArgs(
        CONSTRUCTOR_POSITIONAL_ARGS=[experiment_configuration.URM_train, recommendations_dict['rec_list_pred_test']],
        CONSTRUCTOR_KEYWORD_ARGS={"verbose": True},
        FIT_KEYWORD_ARGS={},
        EARLYSTOPPING_KEYWORD_ARGS={}
    )

    search.search(recommender_input_args,
                  fit_hyperparameters_values={},
                  metric_to_optimize=experiment_configuration.metric_to_optimize,
                  cutoff_to_optimize=experiment_configuration.cutoff_to_optimize,
                  output_folder_path=result_folder_path,
                  output_file_name_root=output_file_name_root,
                  resume_from_saved=experiment_configuration.resume_from_saved,
                  save_model=experiment_configuration.save_model,
                  evaluate_on_test=experiment_configuration.evaluate_on_test,
                  )

    _evaluate_on_test_removing_validation_interactions(rec_instance, experiment_configuration, result_folder_path,
                                                       output_file_name_root)


# Probably it is better to load all hyperparameters instead of loading the number of epochs only
def get_best_hyperparams_and_file_name(earlystopping_hyperparameters, hyperparameters_dictionary, output_folder_path,
                                       output_file_name_root, seed, load_best_epochs_only=True,
                                       suffix="_original_earlystopping"):
    output_file_name_root = output_file_name_root + suffix
    output_metadata_file_list = []
    if os.path.exists(output_folder_path):
        output_metadata_file_list = [filename for filename in os.listdir(output_folder_path)
                                     if (filename.startswith(output_file_name_root) and filename.endswith(
                "_metadata.zip"))]
    output_file_name_root = output_file_name_root + "_seed{}".format(seed)
    metadata_file = output_file_name_root + "_metadata.zip"

    if len(output_metadata_file_list) > 0:  # previous runs available
        # if there is not a run with this seed
        if not (True in [metadata_file in file for file in output_metadata_file_list]):
            dataIO = DataIO(output_folder_path)
            metadata_dict = dataIO.load_data(output_metadata_file_list[0])
            earlystopping_hyperparameters = {}
            if load_best_epochs_only:
                hyperparameters_dictionary["epochs"] = metadata_dict["hyperparameters_best"]["epochs"]
            else:
                hyperparameters_dictionary = metadata_dict["hyperparameters_best"]

    return earlystopping_hyperparameters, hyperparameters_dictionary, output_file_name_root



def one_sample_permutation_test(population_1, population_2, n_jobs=-1):
    #assert len(population_1.shape) == len(population_2.shape) == 1
    pvalues = np.zeros((1, population_1.shape[1]))
    n1, n2 = population_1.shape[0], population_2.shape[0]

    for col in range(population_1.shape[1]):
        # Permutation test setup
        observed_mean_diff = np.abs(population_1[:, col].mean() - population_2[:, col].mean())
        population_samples = np.append(population_1[:, col], population_2[:, col])

        # Compute null distribution by shuffling
        def process(permuted_sample):
            return np.abs(np.mean(permuted_sample[:n1]) - permuted_sample[n1:])

        permutations_list = [perm for perm in permutations(population_samples)]
        perm_diffs = Parallel(n_jobs=n_jobs)(delayed(process)(permutations_list[i]) for i in range(len(permutations_list)))

        # Compute p-value
        pvalues[0, col] = np.mean(np.array(perm_diffs) >= observed_mean_diff)
    return pvalues
