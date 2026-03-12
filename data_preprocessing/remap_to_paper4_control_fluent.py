import argparse 
import json 
from pathlib import Path 

import numpy as np 
import pandas as pd 


"""
Purpose: Data and feature preprocessing utilities (audio/video/text).
Terms: steps = max segments per sample; embedding = pooled feature vector; segment = time-bounded clip used for feature extraction.
"""

"""
Label remapping utility for a two-class subset.
Purpose: keep only Control and Fluent conditions from paper4-style labels and write aligned dataset plus feature arrays.
Key terms: Control = paper4 class 0; Fluent = paper4 class 1; keep mask = rows retained after filtering.
"""

TWO_CLASS_MAP ={
"control":0 ,
"anomic":1 ,
"conduction":1 ,
}

TWO_CLASS_NAME ={
0 :"Control",
1 :"Fluent",
}


def normalize_type (t :str )->str :
    t =str (t ).strip ().lower ()
    t =t .replace ("trans.","").replace ("transcortical","").strip ()
    t =" ".join (t .split ())
    return t 


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--dataset-json",type =Path ,default =Path ("./dataset/dataset_chunk50.json"))
    parser .add_argument ("--audio-npy",type =Path ,default =Path ("./dataset/opensmile_chunk52_feat.npy"))
    parser .add_argument ("--video-npy",type =Path ,default =Path ("./dataset/pose_chunk52_feat.npy"))
    parser .add_argument ("--out-dataset-json",type =Path ,default =Path ("./dataset/dataset_chunk50_paper4_cf.json"))
    parser .add_argument ("--out-audio-npy",type =Path ,default =Path ("./dataset/opensmile_chunk52_paper4_cf_feat.npy"))
    parser .add_argument ("--out-video-npy",type =Path ,default =Path ("./dataset/pose_chunk52_paper4_cf_feat.npy"))
    parser .add_argument ("--out-map-json",type =Path ,default =Path ("./dataset/paper4_cf_label_map.json"))
    args =parser .parse_args ()

    df =pd .read_json (args .dataset_json ).reset_index (drop =True )
    a =np .load (args .audio_npy )
    v =np .load (args .video_npy )
    if len (df )!=a .shape [0 ]or len (df )!=v .shape [0 ]:
        raise ValueError (f"Row/feature mismatch: df={len (df )}, audio={a .shape [0 ]}, video={v .shape [0 ]}")

    df ["type_norm"]=df ["type"].map (normalize_type )
    df ["paper4_cf_label"]=df ["type_norm"].map (TWO_CLASS_MAP )

    keep_mask =df ["paper4_cf_label"].notna ().to_numpy ()
    dropped =df .loc [~keep_mask ,"type"].value_counts ().to_dict ()

    df_keep =df .loc [keep_mask ].copy ().reset_index (drop =True )
    a_keep =a [keep_mask ]
    v_keep =v [keep_mask ]

    df_keep ["paper4_cf_label"]=df_keep ["paper4_cf_label"].astype (int )
    df_keep ["paper4_cf_name"]=df_keep ["paper4_cf_label"].map (TWO_CLASS_NAME )
    df_keep ["data_id"]=np .arange (len (df_keep ),dtype =int )

    args .out_dataset_json .parent .mkdir (parents =True ,exist_ok =True )
    df_keep .to_json (args .out_dataset_json )
    np .save (args .out_audio_npy ,a_keep .astype (np .float32 ))
    np .save (args .out_video_npy ,v_keep .astype (np .float32 ))
    args .out_map_json .write_text (json .dumps (TWO_CLASS_NAME ,indent =2 ),encoding ="utf-8")

    print (f"Saved: {args .out_dataset_json }")
    print (f"Saved: {args .out_audio_npy }")
    print (f"Saved: {args .out_video_npy }")
    print (f"Saved: {args .out_map_json }")
    print ("Class counts:",df_keep ["paper4_cf_name"].value_counts ().to_dict ())
    if dropped :
        print ("Dropped types (outside Control/Fluent):",dropped )


if __name__ =="__main__":
    main ()
