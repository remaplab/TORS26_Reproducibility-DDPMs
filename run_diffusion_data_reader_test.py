from DiffusionRecommenders.CF_Diff_our_interface.CFDiffDataReader import CFDiffDataReader
from DiffusionRecommenders.DDRM_our_interface.DDRMDataReader import DDRMDataReader
from DiffusionRecommenders.DiffRec_our_interface.DiffRecDataReader import DiffRecDataReader
from DiffusionRecommenders.GiffCF_our_interface.GiffCFDataReader import GiffCFDataReader

import numpy as np
from scipy.sparse import csr_matrix, issparse



def assert_equal_URMs(data_reader_1, data_reader_2, is_equal=True):
    assert_equal_sparse_matrix(data_reader_1.URM_DICT["URM_train"], data_reader_2.URM_DICT["URM_train"])
    assert_equal_sparse_matrix(data_reader_1.URM_DICT["URM_validation"], data_reader_2.URM_DICT["URM_validation"])
    assert_equal_sparse_matrix(data_reader_1.URM_DICT["URM_test"], data_reader_2.URM_DICT["URM_test"])

    is_diff_train = data_reader_1.URM_DICT["URM_train"] != data_reader_2.URM_DICT["URM_train"]
    is_diff_test = data_reader_1.URM_DICT["URM_test"] != data_reader_2.URM_DICT["URM_test"]
    is_diff_validation = data_reader_1.URM_DICT["URM_validation"] != data_reader_2.URM_DICT["URM_validation"]

    if type(is_diff_train) == bool:
        assert is_diff_train == is_diff_test == is_diff_validation != (is_equal)
        return

    assert (is_diff_train.nnz == 0) == is_equal
    assert (is_diff_test.nnz == 0) == is_equal
    assert (is_diff_validation.nnz == 0) == is_equal



def assert_equal_sparse_matrix(A, B, tol=0.0):
    """
    Return True if two sparse matrices are equal within a tolerance.

    Parameters
    ----------
    A, B : scipy.sparse.csr_matrix (or any sparse; will be converted to CSR)
    tol : float
        0.0 checks exact equality. >0 allows small numeric differences.

    Notes
    -----
    - Removes explicitly stored zeros before comparing.
    - Works even if one matrix has an entry and the other has an implicit zero.
    - For tol == 0.0, this is an exact structural and numeric equality check.
    """
    if not issparse(A) or not issparse(B):
        raise TypeError("A and B must be SciPy sparse matrices")

    A = A.tocsr(copy=True)
    B = B.tocsr(copy=True)

    if A.shape != B.shape:
        return False

    # Ignore explicitly stored zeros
    A.eliminate_zeros()
    B.eliminate_zeros()

    if tol == 0.0:
        # Exact equality: no nonzero differences anywhere
        return (A != B).nnz == 0

    # Numeric tolerance: check the magnitude of all differences
    D = A - B
    if D.nnz == 0:
        return True
    return np.max(np.abs(D.data)) <= tol




if __name__ == '__main__':
    # check movielens clean
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "ml-1m_clean")
    diff_rec_reader = DiffRecDataReader("ml-1m_clean", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "CFDiff", "ML-1M")
    cf_diff_reader = CFDiffDataReader("ML-1M", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "GiffCF", "ml-1m_clean")
    giff_cf_reader = GiffCFDataReader("ml-1m_clean", data_folder_path)
    assert_equal_URMs(diff_rec_reader, cf_diff_reader)
    assert_equal_URMs(diff_rec_reader, giff_cf_reader)

    # check yelp clean
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "yelp_clean")
    diff_rec_reader = DiffRecDataReader("yelp_clean", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "GiffCF", "yelp_clean")
    giff_cf_reader = GiffCFDataReader("yelp_clean", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "CFDiff", "yelp2018")
    cf_diff_reader = CFDiffDataReader("yelp2018", data_folder_path)
    assert_equal_URMs(diff_rec_reader, cf_diff_reader, False)
    assert_equal_URMs(diff_rec_reader, giff_cf_reader)

    # check amazon clean
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "amazon-book_clean")
    diff_rec_reader = DiffRecDataReader("amazon-book_clean", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "GiffCF", "amazon-book_clean")
    giff_cf_reader = GiffCFDataReader("amazon-book_clean", data_folder_path)
    assert_equal_URMs(diff_rec_reader, giff_cf_reader)

    # check movielens noisy
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "ml-1m_noisy")
    diff_rec_reader = DiffRecDataReader("ml-1m_noisy", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "DDRM", "ml-1m_noisy")
    ddrm_reader = DDRMDataReader("ml-1m_noisy", data_folder_path)
    assert_equal_URMs(diff_rec_reader, ddrm_reader)

    # check yelp noisy
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "yelp_noisy")
    diff_rec_reader = DiffRecDataReader("yelp_noisy", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "DDRM", "yelp_noisy")
    ddrm_reader = DDRMDataReader("yelp_noisy", data_folder_path)
    assert_equal_URMs(diff_rec_reader, ddrm_reader)

    # check amazon noisy
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR23", "DiffRec", "amazon-book_noisy")
    diff_rec_reader = DiffRecDataReader("amazon-book_noisy", data_folder_path)
    data_folder_path = "result_experiments/{}/{}_{}/data/".format("SIGIR24", "DDRM", "amazon-book_noisy")
    ddrm_reader = DDRMDataReader("amazon-book_noisy", data_folder_path)
    assert_equal_URMs(diff_rec_reader, ddrm_reader)

    print("Everything passed")