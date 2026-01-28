import numpy as np
import pandas as pd

from Data_manager.DataReader_utils import remove_Dataframe_duplicates
import scipy.sparse as sps



def clean_from_overlaps(URM_train, URM_validation, URM_test):
    shape = URM_train.shape
    dataframe_all = pd.DataFrame(columns=["UserID", "ItemID", "Split"], index=[])

    for idx, URM in enumerate([URM_train, URM_validation, URM_test]):
        URM = sps.coo_matrix(URM).copy()
        dataframe = pd.DataFrame(columns=["UserID", "ItemID", "Split"], index=[])
        dataframe["UserID"] = URM.row
        dataframe["ItemID"] = URM.col
        dataframe["Split"] = idx

        dataframe_all = pd.concat((dataframe_all, dataframe), ignore_index=True)

    cleaned_dataframe = remove_Dataframe_duplicates(dataframe_all, keep_highest_value_in_col="Split")

    URM_train = cleaned_dataframe[cleaned_dataframe["Split"] == 0]
    URM_validation = cleaned_dataframe[cleaned_dataframe["Split"] == 1]
    URM_test = cleaned_dataframe[cleaned_dataframe["Split"] == 2]

    URM_train = sps.coo_matrix((np.ones((URM_train.shape[0],)), (URM_train["UserID"], URM_train["ItemID"])), shape=shape)
    URM_validation = sps.coo_matrix((np.ones((URM_validation.shape[0],)), (URM_validation["UserID"], URM_validation["ItemID"])), shape=shape)
    URM_test = sps.coo_matrix((np.ones((URM_test.shape[0],)), (URM_test["UserID"], URM_test["ItemID"])), shape=shape)

    URM_train = URM_train.tocsr()
    URM_validation = URM_validation.tocsr()
    URM_test = URM_test.tocsr()

    return URM_train, URM_validation, URM_test