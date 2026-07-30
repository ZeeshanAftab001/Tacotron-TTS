import torch
import torch.nn as nn
import torch.nn.functional as F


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

class ConvNorm(nn.Module):

    def __init__(self, 
                 in_channels,
                 out_channels, 
                 kernel_size=1, 
                 stride=1, 
                 padding=None, 
                 dilation=1, 
                 bias=True, 
                 w_init_gain="linear"):

        super().__init__()

        if padding is None:
            padding = "same"
  
        self.conv = nn.Conv1d(
                    in_channels, out_channels, kernel_size=kernel_size, 
                    stride=stride, padding=padding, dilation=dilation, 
                    bias=bias)

        nn.init.xavier_uniform_(
            self.conv.weight,
            gain=nn.init.calculate_gain(w_init_gain)
        )

    def forward(self,X):
        return self.conv(X)