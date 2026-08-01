import torch
import torch.nn as nn
from .layers import ConvNorm
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):

    def __init__(self,config):

        super().__init__()

        self.config=config

        self.embedding=nn.Embedding(config.num_chars,
                                    config.character_embed_dim,
                                    padding_idx=config.pad_token_id)
        
        self.convolutions=nn.ModuleList()

        for i in range(config.encoder_n_convolutions):
            
            self.convolutions.append(
                nn.Sequential(
                    ConvNorm(
                        in_channels=config.encoder_embed_dim if i != 0 else config.character_embed_dim,
                        out_channels=config.encoder_embed_dim, 
                        kernel_size=config.encoder_kernel_size,
                        stride=1,  
                        padding="same", 
                        dilation=1, 
                        w_init_gain="relu"
                    ),

                    nn.BatchNorm1d(config.encoder_embed_dim), 
                    nn.ReLU(), 
                    nn.Dropout(config.encoder_dropout_p)
                )
            )

        self.lstm = nn.LSTM(input_size=config.encoder_embed_dim, 
                            hidden_size=config.encoder_embed_dim//2, # as lstm is bidirectional
                            num_layers=1, 
                            batch_first=True, 
                            bidirectional=True)
            
    
    def forward(self,X,input_lengths=None):

        out=self.embedding(X)
        out=out.transpose(1,2) # to get the output in (batch,character_embed_dim,sequence_length) as convolutions require data in this format

        batch_size,channels,seq_length = out.shape

        if input_lengths is None : 
            input_lengths = torch.full((batch_size, ), fill_value=seq_length, device=X.device)

        for conv in self.convolutions : 
            out=conv(out)

        out = out.transpose(1,2) # back to the shape of (batch,sequence_length,character_embed_dim) for lstm when batch_first=True

        # Pack Padded Sequence so LSTM doesnt Process Pad Tokens 
        # This requires data to be sorted in longest to shortest
        out = pack_padded_sequence(out, input_lengths.cpu(), batch_first=True)

        out, _ = self.lstm(out)

        # Pad Packed Sequence 
        out, _ = nn.utils.rnn.pad_packed_sequence(
        out, batch_first=True)

        return out


