import os
import random

import numpy as np



def set_seeds_torch(seed, use_gpu):
    import torch
    torch.manual_seed(seed)  # cpu
    np.random.seed(seed)  # numpy
    random.seed(seed)  # random and transforms
    if use_gpu:
        torch.cuda.manual_seed(seed)  # gpu
        torch.backends.cudnn.deterministic = True  # cudnn



def set_seeds_tensorflow(seed):
    import tensorflow as tf
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
