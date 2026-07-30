import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence



class LinearNorm(nn.Module):

    def __init__(
            self,in_features,
            out_features,
            bias=True,
            w_init_gain="linear"):
        
        super().__init__()

        self.linear=nn.Linear(in_features,out_features,bias)

        nn.init.xavier_uniform_(
            self.linear.weight,
            gain=nn.init.calculate_gain(w_init_gain)
        )

    def forward(self,X):
        return self.linear(X)


