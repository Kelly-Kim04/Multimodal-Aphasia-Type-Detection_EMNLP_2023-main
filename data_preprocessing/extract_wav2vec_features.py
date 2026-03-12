import argparse 
from pathlib import Path 
import numpy as np 
import pandas as pd 
import torch 
import torchaudio 
from tqdm import tqdm 

"""
Purpose: Data and feature preprocessing utilities (audio/video/text).
Terms: steps = max segments per sample; embedding = pooled feature vector; segment = time-bounded clip used for feature extraction.
"""

try :
    import soundfile as sf 
    SOUND_FILE_AVAILABLE =True 
except Exception :
    sf =None 
    SOUND_FILE_AVAILABLE =False 
from transformers import Wav2Vec2Processor ,Wav2Vec2Model 

"""
Wav2Vec2 feature extraction.
Purpose: generate per-segment wav2vec2 embeddings aligned to the dataset order.
Key terms: steps = max number of segments per sample; embedding = pooled hidden state vector.
"""

AUDIO_SAMPLE_RATE =16000 


def parse_cha_segments (cha_path :Path ):
    text =cha_path .read_text (encoding ="utf-8",errors ="ignore")
    segments =[]
    for line in text .splitlines ():
        if not line .startswith ("*PAR:"):
            continue 
        m =None 
        if "\x15"in line :
            try :
                import re 
                m =re .search (r"\x15(\d+)_(\d+)\x15",line )
            except Exception :
                m =None 
        if m :
            start_ms =int (m .group (1 ))
            end_ms =int (m .group (2 ))
            if end_ms >start_ms :
                segments .append ((start_ms /1000.0 ,end_ms /1000.0 ))
    return segments 


def load_audio_segment (wav_path :Path ,start_sec :float ,end_sec :float ):
    try :
        waveform ,sr =torchaudio .load (str (wav_path ))
    except Exception as e :
        if not SOUND_FILE_AVAILABLE :
            raise ImportError (
            'torchaudio load failed and soundfile is not available. '
            'Install soundfile (pip install soundfile) or torchcodec.'
            )from e 
        data ,sr =sf .read (str (wav_path ))
        if data .ndim >1 :
            data =data .mean (axis =1 )
        waveform =torch .tensor (data ,dtype =torch .float32 ).unsqueeze (0 )

    if sr !=AUDIO_SAMPLE_RATE :
        waveform =torchaudio .functional .resample (waveform ,sr ,AUDIO_SAMPLE_RATE )
    if waveform .ndim >1 :
        waveform =waveform .mean (dim =0 ,keepdim =True )
    start =int (max (start_sec ,0.0 )*AUDIO_SAMPLE_RATE )
    end =int (max (end_sec ,start_sec )*AUDIO_SAMPLE_RATE )
    segment =waveform [:,start :end ]
    if segment .numel ()==0 :
        segment =waveform [:,:AUDIO_SAMPLE_RATE *5 ]
    return segment .squeeze (0 )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--dataset-dir",type =Path ,default =Path ("./dataset"))
    parser .add_argument ("--steps",type =int ,default =52 )
    parser .add_argument ("--model",type =str ,default ="facebook/wav2vec2-base-960h")
    parser .add_argument ("--device",type =str ,default ="cpu")
    parser .add_argument ("--out-npy",type =Path ,default =Path ("./dataset/wav2vec2_chunk52_feat.npy"))
    parser .add_argument ("--data-json",type =Path ,default =None )
    args =parser .parse_args ()

    cha_dir =args .dataset_dir /"cha"
    wav_dir =args .dataset_dir /"wav"

    cha_files =sorted (cha_dir .glob ("*.cha"))
    if not cha_files :
        raise FileNotFoundError (f"No .cha files found in {cha_dir }")

    if args .data_json :
        if not args .data_json .exists ():
            raise FileNotFoundError (f"data-json not found: {args .data_json }")
        data_obj =pd .read_json (args .data_json )
        if isinstance (data_obj ,pd .DataFrame ):
            user_map =data_obj .get ("user_name",pd .Series (dtype =object )).to_dict ()
            chunk_map =data_obj .get ("chunk_id",pd .Series (dtype =object )).to_dict ()
            data_id_map =data_obj .get ("data_id",pd .Series (dtype =object )).to_dict ()
        else :
            user_map =data_obj ["user_name"]
            chunk_map =data_obj .get ("chunk_id",{})
            data_id_map =data_obj .get ("data_id",user_map )

        def get_map_val (map_obj ,key ):
            if key in map_obj :
                return map_obj [key ]
            try :
                ikey =int (key )
                if ikey in map_obj :
                    return map_obj [ikey ]
            except Exception :
                pass 
            skey =str (key )
            if skey in map_obj :
                return map_obj [skey ]
            raise KeyError (key )

        indices =sorted ((int (k )for k in data_id_map .keys ()))
        cha_map ={p .stem :p for p in cha_files }
        ordered_cha_files =[]
        for idx in indices :
            key =str (idx )
            user =get_map_val (user_map ,key )
            try :
                chunk =int (get_map_val (chunk_map ,key ))
            except KeyError :
                chunk =0 
            stem =f"{user }-{chunk +1 }"
            cha_path =cha_map .get (stem )
            if cha_path is None :
                raise FileNotFoundError (f"Missing .cha file for stem {stem }")
            ordered_cha_files .append (cha_path )
        cha_files =ordered_cha_files 

    processor =Wav2Vec2Processor .from_pretrained (args .model )
    model =Wav2Vec2Model .from_pretrained (args .model ).to (args .device )
    model .eval ()

    feats =[]
    for cha_path in tqdm (cha_files ,desc ="Extracting wav2vec features"):
        stem =cha_path .stem 
        wav_path =wav_dir /f"{stem }.wav"
        if not wav_path .exists ():
            continue 

        segments =parse_cha_segments (cha_path )
        if not segments :
            segments =[(0.0 ,5.0 )]

        seg_vecs =[]
        for start_sec ,end_sec in segments [:args .steps ]:
            audio =load_audio_segment (wav_path ,start_sec ,end_sec )
            inputs =processor (audio ,sampling_rate =AUDIO_SAMPLE_RATE ,return_tensors ="pt")
            input_values =inputs .input_values .to (args .device )
            with torch .no_grad ():
                out =model (input_values )
                hidden =out .last_hidden_state .squeeze (0 )
                pooled =hidden .mean (dim =0 )
            seg_vecs .append (pooled .cpu ().numpy ())

        if len (seg_vecs )<args .steps :
            pad =np .zeros ((args .steps -len (seg_vecs ),seg_vecs [0 ].shape [0 ]),dtype =np .float32 )
            seg_vecs =np .vstack ([np .stack (seg_vecs ,axis =0 ),pad ])
        else :
            seg_vecs =np .stack (seg_vecs [:args .steps ],axis =0 )

        feats .append (seg_vecs .astype (np .float32 ))

    if not feats :
        raise RuntimeError ("No wav2vec features extracted.")

    out =np .stack (feats ,axis =0 )
    args .out_npy .parent .mkdir (parents =True ,exist_ok =True )
    np .save (args .out_npy ,out )
    print (f"Saved wav2vec features: {args .out_npy } shape={out .shape }")


if __name__ =="__main__":
    main ()
