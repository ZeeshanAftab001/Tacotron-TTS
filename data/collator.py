import torch
from .tokenizer import Tokenizer

def build_padding_mask(lengths):

    B = lengths.size(0)
    T = torch.max(lengths).item()

    mask = torch.zeros(B, T)
    for i in range(B):
        mask[i, lengths[i]:] = 1

    return mask.bool()


class TTSCollator:
    def __init__(self, *args, **kwargs):
        self.tokenizer = Tokenizer()

    def __call__(self, batch):
        transcripts = [self.tokenizer.encode(item[0]) for item in batch]
        mels = [item[1] for item in batch]

        input_lengths = torch.tensor([t.shape[0] for t in transcripts], dtype=torch.long)
        output_lengths = torch.tensor([m.shape[1] for m in mels], dtype=torch.long)

        input_lengths, sorted_idx = input_lengths.sort(descending=True)
        transcripts = [transcripts[i] for i in sorted_idx]
        mels = [mels[i] for i in sorted_idx]
        output_lengths = output_lengths[sorted_idx]

        # padding transcripts
        transcripts_padded = torch.nn.utils.rnn.pad_sequence(
            transcripts, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        # padding mels
        max_target_len = torch.max(output_lengths).item()
        num_mels_bins = mels[0].shape[0]  # 80

        mel_padded = torch.zeros(len(mels), num_mels_bins, max_target_len)  # [batch_size,n_mels,sequence_length]
        gate_padded = torch.zeros((len(mels), max_target_len))

        for i, mel in enumerate(mels):
            t = mel.shape[1]
            mel_padded[i, :, :t] = mel
            gate_padded[i, t - 1 :] = 1

        mel_padded = mel_padded.transpose(1, 2)

        return (
            transcripts_padded,
            input_lengths,
            mel_padded,
            gate_padded,
            build_padding_mask(input_lengths),
            build_padding_mask(output_lengths),
        )