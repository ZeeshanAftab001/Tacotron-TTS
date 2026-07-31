import torch.nn as nn
import torch.nn.functional as F
from layers import LinearNorm


class Prenet(nn.Module):
    def __init__(self,
                input_dim,
                prenet_dim,
                p=0.5,
                num_layers=3
                ):
        super().__init__()

        self.p=p

        dims=[input_dim] + [prenet_dim] * num_layers

        self.layers=nn.ModuleList()

        for input_dim,output_dim in zip(dims[:-1],dims[1:]):
            self.layers.append(
                nn.Sequential(
                    LinearNorm(input_dim,output_dim,bias=False,w_init_gain="relu"),
                    nn.ReLU()
                )
            )

    def forward(self,X):

        for layer in self.layers:
            X=F.dropout(layer(X),p=self.p,training=True)
        return X
