import argparse 
import re 
from pathlib import Path 

import cv2 
import numpy as np 
import opensmile 
import pandas as pd 
from tqdm import tqdm 



"""
Purpose: Data and feature preprocessing utilities (audio/video/text).
Terms: steps = max segments per sample; embedding = pooled feature vector; segment = time-bounded clip used for feature extraction.
"""

"""
Raw-data preprocessing for multimodal model inputs.
Purpose: parse transcript files, extract audio features, extract video pose features, and build aligned dataset arrays.
Key terms: alignment = matching modalities to the same sample; chunk size = target token length;
steps = temporal feature length for audio/video arrays.
"""

AUDIO_COLS =[
"F0semitoneFrom27.5Hz_sma3nz_amean",
"F1amplitudeLogRelF0_sma3nz_amean",
"F1bandwidth_sma3nz_amean",
"F1frequency_sma3nz_amean",
"F2amplitudeLogRelF0_sma3nz_amean",
"F2bandwidth_sma3nz_amean",
"F2frequency_sma3nz_amean",
"F3amplitudeLogRelF0_sma3nz_amean",
"F3bandwidth_sma3nz_amean",
"F3frequency_sma3nz_amean",
"HNRdBACF_sma3nz_amean",
"alphaRatioV_sma3nz_amean",
"hammarbergIndexV_sma3nz_amean",
"jitterLocal_sma3nz_amean",
"logRelF0-H1-A3_sma3nz_amean",
"logRelF0-H1-H2_sma3nz_amean",
"loudness_sma3_amean",
"mfcc1_sma3_amean",
"mfcc2_sma3_amean",
"mfcc3_sma3_amean",
"mfcc4_sma3_amean",
"shimmerLocaldB_sma3nz_amean",
"slopeV0-500_sma3nz_amean",
"slopeV500-1500_sma3nz_amean",
"spectralFlux_sma3_amean",
]


def resolve_mediapipe_holistic ():
    try :
        import mediapipe as mp 
        if hasattr (mp ,"solutions")and hasattr (mp .solutions ,"holistic"):
            return mp .solutions .holistic 
    except Exception :
        pass 


    try :
        from mediapipe .python .solutions import holistic as mp_holistic 
        return mp_holistic 
    except Exception :
        return None 


def clean_text (s :str )->str :
    s =re .sub (r"\x15\d+_\d+\x15"," ",s )
    s =s .replace ("*PAR:"," ")
    s =s .replace ("_"," ")
    s =re .sub (r"\[[^\]]*\]"," ",s )
    s =re .sub (r"&[-+][^\s]+"," ",s )
    s =re .sub (r"[+]{1,2}[^\s]+"," ",s )
    s =re .sub (r"[^A-Za-z0-9\s'.-]"," ",s )
    s =re .sub (r"\s+"," ",s ).strip ().lower ()
    return s 


def parse_cha (cha_path :Path ):
    text =cha_path .read_text (encoding ="utf-8",errors ="ignore")
    lines =text .splitlines ()

    participant_line =""
    for line in lines :
        if line .startswith ("@ID:")and "|PAR|"in line :
            participant_line =line 
            break 
    parts =participant_line .split ("|")
    sex =parts [4 ].strip ().lower ()if len (parts )>4 else "unknown"
    ptype =parts [5 ].strip ()if len (parts )>5 else "Unknown"
    ptype =ptype if ptype else "Unknown"

    utterances =[]
    segments =[]
    for line in lines :
        if not line .startswith ("*PAR:"):
            continue 
        cleaned =clean_text (line )
        if cleaned :
            utterances .append (cleaned )

        m =re .search (r"\x15(\d+)_(\d+)\x15",line )
        if m :
            start_ms =int (m .group (1 ))
            end_ms =int (m .group (2 ))
            if end_ms >start_ms :
                segments .append ((start_ms /1000.0 ,end_ms /1000.0 ))

    return {
    "sex":sex ,
    "type":ptype ,
    "asr_body_pre":" ".join (utterances ).strip (),
    "segments":segments ,
    }


def pad_or_truncate (arr :np .ndarray ,steps :int ,feat_dim :int ):
    out =np .zeros ((steps ,feat_dim ),dtype =np .float32 )
    if arr .size ==0 :
        return out 
    arr =np .nan_to_num (arr .astype (np .float32 ),nan =0.0 ,posinf =0.0 ,neginf =0.0 )
    out [:min (steps ,arr .shape [0 ]),:]=arr [:steps ,:]
    return out 


def extract_audio_features (wav_path :Path ,segments ,steps :int ,smile ):
    feats =[]
    if not segments :
        segments =[(0.0 ,5.0 )]

    for start_sec ,end_sec in segments [:steps ]:
        try :
            seg_df =smile .process_file (str (wav_path ),start =start_sec ,end =end_sec )
        except Exception :
            seg_df =smile .process_file (str (wav_path ))

        seg_vec =seg_df [AUDIO_COLS ].iloc [0 ].to_numpy (dtype =np .float32 )
        feats .append (seg_vec )

    arr =np .vstack (feats )if feats else np .empty ((0 ,len (AUDIO_COLS )),dtype =np .float32 )
    return pad_or_truncate (arr ,steps =steps ,feat_dim =len (AUDIO_COLS ))


def extract_video_features (video_path :Path ,segments ,steps :int ):

    landmark_ids =list (range (23 ))
    feat_dim =len (landmark_ids )*3 

    cap =cv2 .VideoCapture (str (video_path ))
    if not cap .isOpened ():
        return np .zeros ((steps ,feat_dim ),dtype =np .float32 )

    if not segments :
        frame_count =int (cap .get (cv2 .CAP_PROP_FRAME_COUNT ))
        fps =cap .get (cv2 .CAP_PROP_FPS )or 25.0 
        duration =frame_count /max (fps ,1e-6 )
        samples =np .linspace (0.0 ,max (duration ,1.0 ),num =min (steps ,10 ),endpoint =False )
        segments =[(float (t ),float (t )+0.04 )for t in samples ]

    feats =[]
    mp_holistic =resolve_mediapipe_holistic ()
    if mp_holistic is None :
        cap .release ()
        print ("[WARN] mediapipe holistic API not available. Using zero pose features.")
        return np .zeros ((steps ,feat_dim ),dtype =np .float32 )

    with mp_holistic .Holistic (static_image_mode =True ,min_detection_confidence =0.5 ,model_complexity =1 )as holistic :
        for start_sec ,end_sec in segments [:steps ]:
            mid_sec =(start_sec +end_sec )/2.0 
            cap .set (cv2 .CAP_PROP_POS_MSEC ,max (mid_sec ,0.0 )*1000.0 )
            ok ,frame =cap .read ()
            if not ok :
                feats .append (np .zeros (feat_dim ,dtype =np .float32 ))
                continue 

            rgb =cv2 .cvtColor (frame ,cv2 .COLOR_BGR2RGB )
            result =holistic .process (rgb )
            if result .pose_landmarks :
                vec =[]
                for idx in landmark_ids :
                    lm =result .pose_landmarks .landmark [idx ]
                    vec .extend ([lm .x ,lm .y ,lm .z ])
                feats .append (np .asarray (vec ,dtype =np .float32 ))
            else :
                feats .append (np .zeros (feat_dim ,dtype =np .float32 ))

    cap .release ()
    arr =np .vstack (feats )if feats else np .empty ((0 ,feat_dim ),dtype =np .float32 )
    return pad_or_truncate (arr ,steps =steps ,feat_dim =feat_dim )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--dataset-dir",type =Path ,default =Path ("./dataset"))
    parser .add_argument ("--chunk-size",type =int ,default =50 )
    parser .add_argument ("--steps",type =int ,default =52 ,help ="chunk_size + 2")
    args =parser .parse_args ()

    cha_dir =args .dataset_dir /"cha"
    wav_dir =args .dataset_dir /"wav"
    video_dir =args .dataset_dir /"video"
    out_json =args .dataset_dir /f"dataset_chunk{args .chunk_size }.json"
    out_aud =args .dataset_dir /f"opensmile_chunk{args .steps }_feat.npy"
    out_vid =args .dataset_dir /f"pose_chunk{args .steps }_feat.npy"

    cha_files =sorted (cha_dir .glob ("*.cha"))
    if not cha_files :
        raise FileNotFoundError (f"No .cha files found in {cha_dir }")

    smile =opensmile .Smile (
    feature_set =opensmile .FeatureSet .eGeMAPSv02 ,
    feature_level =opensmile .FeatureLevel .Functionals ,
    )

    rows =[]
    aud_feats =[]
    vid_feats =[]

    for data_id ,cha_path in enumerate (tqdm (cha_files ,desc ="Preparing samples")):
        stem =cha_path .stem 
        wav_path =wav_dir /f"{stem }.wav"
        video_path =video_dir /f"{stem }.mp4"
        if not wav_path .exists ()or not video_path .exists ():
            continue 

        parsed =parse_cha (cha_path )
        ptype =parsed ["type"]
        status ="Control"if ptype .lower ()=="control"else "Aphasia"
        user_name =stem .split ("-")[0 ]

        rows .append (
        {
        "user_name":user_name ,
        "status":status ,
        "chunk_id":0 ,
        "type":ptype ,
        "sex":parsed ["sex"],
        "asr_body_pre":parsed ["asr_body_pre"],
        "data_id":data_id ,
        }
        )

        aud_feats .append (extract_audio_features (wav_path ,parsed ["segments"],steps =args .steps ,smile =smile ))
        vid_feats .append (extract_video_features (video_path ,parsed ["segments"],steps =args .steps ))

    if not rows :
        raise RuntimeError ("No valid samples found. Check cha/wav/video filename alignment.")

    df =pd .DataFrame (rows ).reset_index (drop =True )


    unique_types =[t for t in sorted (df ["type"].dropna ().unique ())if str (t ).lower ()!="control"]
    label_map ={"Control":0 }
    label_map .update ({t :i +1 for i ,t in enumerate (unique_types )})

    df ["type_label"]=df ["type"].map (lambda t :label_map .get (t ,0 ))
    df ["ct_label"]=df ["type_label"]
    df ["wab_label"]=df ["type_label"]
    df ["flu_label"]=df ["type_label"]
    df ["com_label"]=df ["type_label"]

    df .to_json (out_json )
    np .save (out_aud ,np .stack (aud_feats ,axis =0 ).astype (np .float32 ))
    np .save (out_vid ,np .stack (vid_feats ,axis =0 ).astype (np .float32 ))
    (args .dataset_dir /"type_label_map.json").write_text (pd .Series (label_map ).to_json (),encoding ="utf-8")

    print (f"Saved dataset JSON: {out_json }")
    print (f"Saved audio features: {out_aud }")
    print (f"Saved video features: {out_vid }")
    print (f"Saved label map: {args .dataset_dir /'type_label_map.json'}")
    print (f"num_samples={len (df )}, num_labels={df ['type_label'].nunique ()}")


if __name__ =="__main__":
    main ()
