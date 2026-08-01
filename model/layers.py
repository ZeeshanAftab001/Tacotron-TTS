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


class PostNet(nn.Module):

    """
    To take final generated Mel from LSTM and postprocess to allow for
    any missing details to be added in (learns the residual!)
    """
    def __init__(self, 
                 num_mels, 
                 postnet_num_convs=5, 
                 postnet_n_filters=512, 
                 postnet_kernel_size=5,
                 postnet_dropout_p=0.5):
        
        super(PostNet, self).__init__()

        self.convs = nn.ModuleList()

        self.convs.append(
            nn.Sequential(
                ConvNorm(num_mels, 
                         postnet_n_filters, 
                         kernel_size=postnet_kernel_size, 
                         padding="same",
                         w_init_gain="tanh"), 

                nn.BatchNorm1d(postnet_n_filters),
                nn.Tanh(), 
                nn.Dropout(postnet_dropout_p)
            )
        )

        for _ in range(postnet_num_convs - 2):
            
            self.convs.append(
                nn.Sequential(
                    ConvNorm(postnet_n_filters, 
                             postnet_n_filters, 
                             kernel_size=postnet_kernel_size, 
                             padding="same",
                             w_init_gain="tanh"), 

                    nn.BatchNorm1d(postnet_n_filters),
                    nn.Tanh(), 
                    nn.Dropout(postnet_dropout_p)
                )
            )

        self.convs.append(
            nn.Sequential(
                    ConvNorm(postnet_n_filters, 
                             num_mels, 
                             kernel_size=postnet_kernel_size, 
                             padding="same"), 

                    nn.BatchNorm1d(num_mels),
                    nn.Dropout(postnet_dropout_p)
                )
        )
    
    def forward(self, x):
        
        x = x.transpose(1,2)
        for conv_block in self.convs:
            x = conv_block(x)
        x = x.transpose(1,2)
        return x