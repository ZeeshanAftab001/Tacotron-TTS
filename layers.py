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



class PreNet(nn.Module):

    def __init__(self,
                input_dim,
                prenet_depth,
                prenet_dim,
                dropout_p=0.5,
                ):
        super().__init__()

        self.dropout_p=dropout_p

        dims = [input_dim] + [prenet_dim] * prenet_depth # [128] + [256] * 2 -> [128,256,256]

        self.layers=nn.ModuleList()
        for in_dim,out_dim in zip(dims[:-1],dims[1:]): # -> (128,256),(256,256)
            self.layers.append(
                nn.Sequential(
                                LinearNorm(
                                    in_dim,
                                    out_dim,
                                    bias=False,
                                    w_init_gain="relu"
                                ),
                                nn.ReLU()
                            )
                        )

    def forward(self,X):

        for layer in self.layers:
            X=F.dropout(layer(X),p=self.dropout_p,training=True)
            
        return X



class LocationLayer(nn.Module):

    def __init__(self,
                attention_n_filters,
                attention_kernel_size,
                attention_dim,
                ):
        super().__init__()

        self.conv=ConvNorm(
            2,
            attention_n_filters,
            attention_kernel_size,
            padding="same",
            bias=False
        )

        self.attention_proj=LinearNorm(
            attention_n_filters,
            attention_dim,
            bias=False,
            w_init_gain="tanh"
        )


    def forward(self,cumulative_attention_weights ):

        cumulative_attention_weights = self.conv(cumulative_attention_weights).transpose(1,2) 

        cumulative_attention_weights = self.attention_proj(cumulative_attention_weights) # convert 31 to 128

        return cumulative_attention_weights