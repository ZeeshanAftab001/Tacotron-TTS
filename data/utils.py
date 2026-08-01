import torch
import torchaudio
import librosa
import matplotlib.pyplot as plt
import soundfile as sf
import numpy as np


def load_wav(path_to_audio,sr=22050):

    audio,original_sr=librosa.load(path_to_audio)
    audio = torch.from_numpy(audio).float()
    if original_sr != sr : 
        audio=torchaudio.functional.resample(audio,orig_freq=original_sr,new_freq=sr)

    return audio


def amp_to_db(x,min_db=-100):

    # db=20 * log10(amp)
    min_amp=10 ** (min_db/20)

    return 20 * torch.log10(torch.clamp(x,min=min_amp))

def db_to_amp(x):

    return 10 ** (x/20)

def normalize(x,min_db=-100,max_abs_val=4):

    x = (x - min_db) / -min_db
    x = 2 * max_abs_val * x - max_abs_val
    x = torch.clip(x, min=-max_abs_val, max=max_abs_val)
    
    return x

def denormalize(x,min_db=-100,max_abs_val=4):
    
    x = torch.clip(x, min=-max_abs_val, max=max_abs_val)
    x = (x + max_abs_val) / (2 * max_abs_val)
    x = x * -min_db + min_db

    return x


class AudioMelProcessing:

    def __init__(
            self,
            n_mels=80,
            n_fft=1024,
            hop_size=256,
            window_size=1024,
            sample_rate=22050,
            min_db=-100,
            max_abs_val=4,
            f_min=0,
            f_max=8000,
            center=False
            ):

        self.n_mels=n_mels
        self.n_fft=n_fft
        self.hop_size=hop_size
        self.window_size=window_size
        self.sample_rate=sample_rate
        self.min_db=min_db
        self.max_abs_val=max_abs_val
        self.f_min=f_min
        self.f_max=f_max
        self.center=center

        self.spec2mel=self._get_spec2mel_proj()
        self.mel2spec=torch.linalg.pinv(self.spec2mel)


    def _get_spec2mel_proj(self):

        filter=librosa.filters.mel(
            sr=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=self.f_min,
            fmax=self.f_max
        )
        return torch.from_numpy(filter)
        

    def audio_2_mel(self,audio,do_normalize=True):

        spectrogram=torch.stft(
            input=audio,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.window_size,
            window=torch.hann_window(self.window_size).to(audio.device), 
            center=self.center,
            pad_mode="reflect",
            return_complex=True,
            normalized=False
            )

        spectrogram=torch.abs(spectrogram)

        mel = torch.matmul(self.spec2mel.to(spectrogram.device), spectrogram)

        mel=amp_to_db(mel,self.min_db)

        if do_normalize:

            mel=normalize(mel,min_db=self.min_db,max_abs_val=self.max_abs_val)

        return mel
    
    def mel_2_audio(self,mel,do_denorm=True,graffin_lim_iters=60):

        if do_denorm:
            mel=denormalize(mel,min_db=self.min_db,max_abs_val=self.max_abs_val)

        mel=db_to_amp(mel)
        spectrogram = torch.matmul(self.mel2spec.to(mel.device), mel).cpu().numpy()
        audio=librosa.griffinlim(
            S=spectrogram,
            n_iter=graffin_lim_iters,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.window_size,
            window="hann"
            )

        audio *= 32767 / max(0.01, np.max(np.abs(audio)))
        
        audio = audio.astype(np.int16)

        return audio
        

if __name__ == "__main__":

    amp=AudioMelProcessing()
    path_to_audio=r"C:\Users\Zeeshan\Desktop\urdu_tacotron_dataset_tool (2)\urdu_tacotron_dataset_tool\sentence_packs\wavs\000001.wav"
    audio=load_wav(path_to_audio)
    mel=amp.audio_2_mel(audio)
    plt.imshow(mel)
    plt.show()
    audio=amp.mel_2_audio(mel)
    sf.write("audio.wav",audio,22050)