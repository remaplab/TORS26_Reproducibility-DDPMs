import numpy as np
import torch
from torch import optim

from DiffusionRecommenders.DDRM_our_interface.DDRM_MF.model import PairWiseModel

try:
    from cppimport import imp_from_filepath
    from os.path import join, dirname
    path = join(dirname(__file__), "sources/sampling.cpp")
    sampling = imp_from_filepath(path)
    sampling.seed(world.seed)
    sample_ext = True
except:
    print("Cpp extension not loaded")
    sample_ext = False


class BPRLoss:
    def __init__(self,
                 recmodel : PairWiseModel,
                 user_reverse_model,
                 item_reverse_model,
                 diffusion_model,
                 #config : dict
                 decay,
                 lr,
                 diff_lr,
                 alpha,
                 drop_rate,
                 exponent,
                 num_gradual,
                 beta
                 ):
        self.model = recmodel
        #self.config = config
        self.user_reverse_model = user_reverse_model
        self.item_reverse_model = item_reverse_model
        self.diffusion_model = diffusion_model
        self.weight_decay = decay
        self.lr = lr
        self.diff_lr = diff_lr
        self.alpha = alpha
        self.drop_rate = drop_rate
        self.exponent = exponent
        self.num_gradual = num_gradual
        self.beta = beta
        self.opt = optim.Adam(recmodel.parameters(), lr=self.lr)
        self.opt_user_dnn = optim.Adam(user_reverse_model.parameters(), lr=self.diff_lr)
        self.opt_item_dnn = optim.Adam(item_reverse_model.parameters(), lr=self.diff_lr)

    def drop_rate_schedule(self, iteration):
        drop_rate = np.linspace(0, self.drop_rate ** self.exponent, self.num_gradual)
        if iteration < self.num_gradual:
            return drop_rate[iteration]
        else:
            return self.drop_rate
    
    def call_bpr(self, users, pos, neg, iter):
        loss, re_loss, pos_score = self.model.bpr_loss(users, pos, neg, self.user_reverse_model, self.item_reverse_model, self.diffusion_model)
        #reg_loss = reg_loss * self.weight_decay  # reg_loss = 0 in MF
        #loss = loss + reg_loss
        
        # denoise data
        pos_score_ = torch.sigmoid(pos_score).detach()
        weight = torch.pow(pos_score_, self.beta)

        loss = (1 - self.alpha) * loss + self.alpha * re_loss
        loss = loss * weight

        loss = loss.mean()

        #print("Loss:", loss.item(), "Reconstruction Loss:", re_loss.mean().item(), "Weight Mean:", weight.mean().item())

        self.opt.zero_grad()
        self.opt_user_dnn.zero_grad()
        self.opt_item_dnn.zero_grad()
        loss.backward()
        self.opt_item_dnn.step()
        self.opt_user_dnn.step()
        self.opt.step()
        
        return loss.cpu().item()

# ===================end samplers==========================
# =====================utils====================================

def set_seed(seed):
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)



def shuffle(*arrays, **kwargs):

    require_indices = kwargs.get('indices', False)

    if len(set(len(x) for x in arrays)) != 1:
        raise ValueError('All inputs to shuffle must have '
                         'the same length.')

    shuffle_indices = np.arange(len(arrays[0]))
    np.random.shuffle(shuffle_indices)

    if len(arrays) == 1:
        result = arrays[0][shuffle_indices]
    else:
        result = tuple(x[shuffle_indices] for x in arrays)

    if require_indices:
        return result, shuffle_indices
    else:
        return result


class timer:
    """
    Time context manager for code block
        with timer():
            do something
        timer.get()
    """
    from time import time
    TAPE = [-1]  # global time record
    NAMED_TAPE = {}

    @staticmethod
    def get():
        if len(timer.TAPE) > 1:
            return timer.TAPE.pop()
        else:
            return -1

    @staticmethod
    def dict(select_keys=None):
        hint = "|"
        if select_keys is None:
            for key, value in timer.NAMED_TAPE.items():
                hint = hint + f"{key}:{value:.2f}|"
        else:
            for key in select_keys:
                value = timer.NAMED_TAPE[key]
                hint = hint + f"{key}:{value:.2f}|"
        return hint

    @staticmethod
    def zero(select_keys=None):
        if select_keys is None:
            for key, value in timer.NAMED_TAPE.items():
                timer.NAMED_TAPE[key] = 0
        else:
            for key in select_keys:
                timer.NAMED_TAPE[key] = 0

    def __init__(self, tape=None, **kwargs):
        if kwargs.get('name'):
            timer.NAMED_TAPE[kwargs['name']] = timer.NAMED_TAPE[
                kwargs['name']] if timer.NAMED_TAPE.get(kwargs['name']) else 0.
            self.named = kwargs['name']
            if kwargs.get("group"):
                #TODO: add group function
                pass
        else:
            self.named = False
            self.tape = tape or timer.TAPE

    def __enter__(self):
        self.start = timer.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.named:
            timer.NAMED_TAPE[self.named] += timer.time() - self.start
        else:
            self.tape.append(timer.time() - self.start)
