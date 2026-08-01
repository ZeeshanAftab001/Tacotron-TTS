import torch
import torch.nn as nn
from model.layers import LinearNorm,LocationLayer
import torch.nn.functional as F



class LocalSensitiveAttention(nn.Module):

    def __init__(self,
                attention_dim,
                encoder_hidden_dim,
                decoder_hidden_dim,
                attention_n_filters,
                attention_kernel_size
                ):

        super().__init__()

        self.enc_proj=LinearNorm(  # convert encoder hidden state (256) to 128
            encoder_hidden_dim,
            attention_dim,
            bias=False,
            w_init_gain="tanh"
        )
        self.dec_proj=LinearNorm( # convert encoder hidden state (1024) to 128
            decoder_hidden_dim,
            attention_dim,
            bias=True,
            w_init_gain="tanh"
        )

        self.location_features=LocationLayer(
            attention_n_filters,
            attention_kernel_size,
            attention_dim
        )

        self.energy_proj = LinearNorm(attention_dim, 1, bias=False, w_init_gain="tanh") # project energies for a scaler

        self.reset()

    def reset(self):
        self.enc_proj_cache = None

    def _calculate_alignment_energies(self, 
                                      mel_input, 
                                      encoder_output, 
                                      cumulative_attention_weights, 
                                      mask=None):

        '''
        Inputs:
        ├── mel_input: (batch, dec_hidden) → dec_proj → (batch, 1, attn_dim)
        ├── encoder_output: (batch, seq, enc_hidden) → enc_proj → (batch, seq, attn_dim)
        └── cumulative_attention: (batch, 1, seq) → LocationLayer → (batch, seq, attn_dim)
        
        '''

        mel_proj=self.dec_proj(mel_input).unsqueeze(1)

        if self.enc_proj_cache is None : 
            self.enc_proj_cache=self.enc_proj(encoder_output)

        cumulative_attention_weights=self.location_features(cumulative_attention_weights)

        energies=mel_proj + self.enc_proj_cache + cumulative_attention_weights

        energies_proj=self.energy_proj(torch.tanh(energies)).squeeze(-1)

        if mask is not None:
            energies_proj = energies_proj.masked_fill(mask.bool(), -float("inf"))

        return energies_proj

    def forward(self,
                mel_input, 
                encoder_output, 
                cumulative_attention_weights, 
                mask=None):

        energies = self._calculate_alignment_energies(mel_input, 
                                                      encoder_output, 
                                                      cumulative_attention_weights, 
                                                      mask)

        attention_weights = F.softmax(energies, dim=1)

        attention_context = torch.bmm(attention_weights.unsqueeze(1), encoder_output).squeeze(1)

        return attention_context,attention_weights