import torch
from torch.utils.data import Dataset
from data.utils import load_wav,AudioMelProcessing
import pandas as pd

class TTSDataSet(Dataset):

    def __init__(self,
                path_to_metadata=r"C:\Users\Zeeshan\Desktop\Tacotron-TTS\data\csv\train.csv",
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

        self.df=pd.read_csv(path_to_metadata)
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

        self.amp=AudioMelProcessing(
                                    self.n_mels,
                                    self.n_fft,
                                    self.hop_size,
                                    self.window_size,
                                    self.sample_rate,
                                    self.min_db,
                                    self.max_abs_val,
                                    self.f_min,
                                    self.f_max,
                                    self.center)
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):

        file_path=self.df["file_path"][index]
        normalized_transcript=self.df["normalized_transcript"][index]
        audio=load_wav(file_path,sr=self.sample_rate)

        mel=self.amp.audio_2_mel(audio=audio,do_normalize=True)

        return normalized_transcript,mel.squeeze(0)


if __name__ == "__main__":

    dataset=TTSDataSet(path_to_metadata=r"C:\Users\Zeeshan\Desktop\Tacotron-TTS\data\train.csv")
    print(len(dataset))
    print(dataset[0])