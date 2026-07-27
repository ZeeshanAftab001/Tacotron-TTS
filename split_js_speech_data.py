import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from pathlib import Path 
import os


def split_speech_dataset(path_to_data,path_to_save="data/",random_state=42,test_size=0.01,sort=True):

    path_to_meta_data=os.path.join(path_to_data,"metadata.csv")

    meta_data=pd.read_csv(path_to_meta_data,sep="|",header=None)

    meta_data.columns=["file_path","transcript","normalized_transcript"]

   
    meta_data=meta_data[~ meta_data["normalized_transcript"].isnull()].reset_index(drop=True)

    full_path_function=lambda x : str(Path(path_to_data) / "wavs" / f"{x}.wav")
    meta_data["file_path"]=meta_data["file_path"].apply(full_path_function)

    file_path_check=lambda x:Path(x).exists()
    exists=meta_data["file_path"].apply(file_path_check)
    if not exists.all():
        missing_files = meta_data.loc[~exists, "file_path"].tolist()
        raise FileNotFoundError(f"Missing files: {missing_files[:5]}... (showing first 5)")

    meta_data=meta_data[["file_path","normalized_transcript"]]

    calculate_duration_function=lambda x : librosa.get_duration(path=x)
    meta_data["duration"]=meta_data["file_path"].apply(calculate_duration_function)

    train_df,test_df=train_test_split(meta_data,test_size=test_size,random_state=random_state)

    if sort:
        train_df=train_df.sort_values(by=["duration"],ascending=False)

    os.makedirs(path_to_save,exist_ok=True)
    train_df.to_csv(os.path.join(path_to_save,"train.csv"),index=False)
    test_df.to_csv(os.path.join(path_to_save,"test.csv"),index=False)

    print(f"Train and Test csv files are saved at {path_to_save}")


if __name__ == "__main__":
    path_to_data="C:/Users/Zeeshan/Desktop/LJSpeech-1.1"
    split_speech_dataset(path_to_data)