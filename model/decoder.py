import torch.nn as nn
import torch.nn.functional as F
import torch
from .layers import PreNet, LinearNorm, ConvNorm, PostNet
from .config import config
from .attention import LocalSensitiveAttention

class Decoder(nn.Module):

    def __init__(self,config):

        super().__init__()

        self.config=config

        self.prenet=PreNet(
            config.num_mels,
            config.decoder_prenet_depth,
            config.decoder_prenet_dim,
            dropout_p=config.decoder_prenet_dropout_p
        )

        self.rnn = nn.ModuleList(
            [
                nn.LSTMCell(config.decoder_prenet_dim + config.encoder_embed_dim,config.decoder_embed_dim), # (768,1024)
                nn.LSTMCell(config.decoder_embed_dim + config.encoder_embed_dim,config.decoder_embed_dim) # (1536,1024)
            ]
        )
    
        self.attention = LocalSensitiveAttention(attention_dim=config.attention_dim, 
                                                 decoder_hidden_size=config.decoder_embed_dim,
                                                 encoder_hidden_size=config.encoder_embed_dim, 
                                               attention_n_filters=config.attention_location_n_filters, 
                                                 attention_kernel_size=config.attention_location_kernel_size)

        self.mel_proj = LinearNorm(config.decoder_embed_dim + config.encoder_embed_dim, config.num_mels)
        self.stop_proj = LinearNorm(config.decoder_embed_dim + config.encoder_embed_dim, 1, w_init_gain="sigmoid")


        self.postnet = PostNet(
            num_mels=config.num_mels, 
            postnet_num_convs=config.decoder_postnet_num_convs,
            postnet_n_filters=config.decoder_postnet_n_filters, 
            postnet_kernel_size=config.decoder_postnet_kernel_size,
            postnet_dropout_p=config.decoder_postnet_dropout_p
        )

    def _init_decoder(self, encoder_outputs, encoder_mask=None):

        B, S, E = encoder_outputs.shape
        device = encoder_outputs.device
        self.h = [torch.zeros(B, self.config.decoder_embed_dim, device=device) for _ in range(2)]
        self.c = [torch.zeros(B, self.config.decoder_embed_dim, device=device) for _ in range(2)]

        self.cumulative_attn_weight = torch.zeros(B,S, device=device)
        self.attn_weight = torch.zeros(B,S, device=device)
        self.attn_context = torch.zeros(B, self.config.encoder_embed_dim, device=device)

        self.encoder_outputs = encoder_outputs
        self.encoder_mask = encoder_mask

    def _bos_frame(self, B):
        start_frame_zeros = torch.zeros(B, 1, self.config.num_mels)
        return start_frame_zeros

    def decode(self, mel_step): # mel_step -> [1,256]

        cell_1_input = torch.cat([mel_step, self.attn_context], dim=-1) # cat([256,512]) -> (768)

    
        self.h[0], self.c[0] = self.rnn[0](cell_1_input, (self.h[0], self.c[0])) # -> (768,(1024,1024))

        
        cell_1_hidden = F.dropout(self.h[0], self.config.attention_dropout_p, self.training) # -> (1024)

        attn_weights_cat = torch.cat([self.attn_weight.unsqueeze(1), self.cumulative_attn_weight.unsqueeze(1)], dim=1)

        attention_context, attention_weights = self.attention(
            cell_1_hidden, 
            self.encoder_outputs, 
            attn_weights_cat, 
            mask=self.encoder_mask
        )

        self.attn_weight = attention_weights
        self.cumulative_attn_weight = self.cumulative_attn_weight + attention_weights
        self.attn_context = attention_context

        cell_2_input = torch.cat([cell_1_hidden, self.attn_context], dim=-1) # cat([1024,512]) -> (1536)

        self.h[1], self.c[1] = self.rnn[1](cell_2_input, (self.h[1], self.c[1])) # -> (1536,(1024,1024))

        cell_2_hidden = F.dropout(self.h[1], self.config.decoder_dropout_p, self.training)

        pred = torch.cat([cell_2_hidden, self.attn_context], dim=-1) # cat([1024,512]) -> (1536)

        mel_out = self.mel_proj(pred)
        stop_out = self.stop_proj(pred)

        return mel_out, stop_out, attention_weights

    def forward(self,
                encoder_outputs,
                encoder_mask, 
                mels, 
                decoder_mask):
        
        start_feature_vector = self._bos_frame(mels.shape[0]).to(encoder_outputs.device)
        combined_input=torch.cat([start_feature_vector, mels], dim=1) # For Teacher Forcing.,Combine Correct Target and Last Pred
        
        self._init_decoder(encoder_outputs, encoder_mask)

        mel_outs, stop_tokens, attention_weights = [], [], []

        T_dec = mels.shape[1] # Teacher forcing for T Steps

        mel_proj = self.prenet(combined_input)

        for t in range(T_dec):

            if t == 0:
                self.attention.reset() # cache encoder hidden states for the first time

            step_input = mel_proj[:, t, :] # for t=0 & batch=1 -> (1,151,1024) -> (1,0,1024)

            mel_out, stop_out, attention_weight = self.decode(step_input)

            mel_outs.append(mel_out)
            stop_tokens.append(stop_out)
            attention_weights.append(attention_weight)

        mel_outs = torch.stack(mel_outs, dim=1)
        stop_tokens = torch.stack(stop_tokens, dim=1).squeeze()
        attention_weights = torch.stack(attention_weights, dim=1)
        mel_residual = self.postnet(mel_outs)

        decoder_mask = decoder_mask.unsqueeze(-1).bool()
        mel_outs = mel_outs.masked_fill(decoder_mask, 0.0)
        mel_residual = mel_residual.masked_fill(decoder_mask, 0.0)
        attention_weights = attention_weights.masked_fill(decoder_mask, 0.0)
        stop_tokens = stop_tokens.masked_fill(decoder_mask.squeeze(), 1e3)

        return mel_outs, mel_residual, stop_tokens, attention_weights

    @torch.inference_mode()
    def inference(self, encoder_output, max_decode_steps=1000):

        start_feature_vector = self._bos_frame(B=1).squeeze(0)

        self._init_decoder(encoder_output, encoder_mask=None)

        ### Create lists to store Intermediate Outputs ###
        mel_outs, stop_outs, attention_weights = [], [], []

        _input = start_feature_vector
        self.attention.reset()

        while True:

            _input = self.prenet(_input)

            mel_out, stop_out, attention_weight = self.decode(_input)

            mel_outs.append(mel_out)
            stop_outs.append(stop_out)
            attention_weights.append(attention_weight)

            if torch.sigmoid(stop_out) > 0.5:
                break
            elif len(mel_outs) >= max_decode_steps:
                print("Reached Max Decoder Steps")
                break

            _input = mel_out

        mel_outs = torch.stack(mel_outs, dim=1)
        stop_outs = torch.stack(stop_outs, dim=1).squeeze()
        attention_weights = torch.stack(attention_weights, dim=1)
        mel_residual = self.postnet(mel_outs)

        return mel_outs, mel_residual, stop_outs, attention_weights


