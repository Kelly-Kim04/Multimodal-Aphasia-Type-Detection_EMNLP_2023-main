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
Label remapping utility for four-class experiments.
Purpose: map original aphasia subtype labels into paper-style four classes and filter unsupported labels.
Key terms: mapping = deterministic label conversion; keep mask = rows retained after mapping.
"""

PAPER4_MAP ={
"control":0 ,
"anomic":1 ,
"conduction":1 ,
"wernicke":2 ,
"sensory":2 ,
"broca":3 ,
"motor":3 ,
}

PAPER4_NAME ={
0 :"Control",
1 :"Fluent",
2 :"Non-Comprehension",
3 :"Non-Fluent",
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
    parser .add_argument ("--out-dataset-json",type =Path ,default =Path ("./dataset/dataset_chunk50_paper4.json"))
    parser .add_argument ("--out-audio-npy",type =Path ,default =Path ("./dataset/opensmile_chunk52_paper4_feat.npy"))
    parser .add_argument ("--out-video-npy",type =Path ,default =Path ("./dataset/pose_chunk52_paper4_feat.npy"))
    args =parser .parse_args ()

    df =pd .read_json (args .dataset_json ).reset_index (drop =True )
    a =np .load (args .audio_npy )
    v =np .load (args .video_npy )
    if len (df )!=a .shape [0 ]or len (df )!=v .shape [0 ]:
        raise ValueError (f"Row/feature mismatch: df={len (df )}, audio={a .shape [0 ]}, video={v .shape [0 ]}")

    df ["type_norm"]=df ["type"].map (normalize_type )
    df ["paper4_label"]=df ["type_norm"].map (PAPER4_MAP )

    keep_mask =df ["paper4_label"].notna ().to_numpy ()
    dropped =df .loc [~keep_mask ,"type"].value_counts ().to_dict ()

    df_keep =df .loc [keep_mask ].copy ().reset_index (drop =True )
    a_keep =a [keep_mask ]
    v_keep =v [keep_mask ]

    df_keep ["paper4_label"]=df_keep ["paper4_label"].astype (int )
    df_keep ["paper4_name"]=df_keep ["paper4_label"].map (PAPER4_NAME )
    df_keep ["type_label"]=df_keep ["paper4_label"]
    df_keep ["ct_label"]=df_keep ["paper4_label"]
    df_keep ["wab_label"]=df_keep ["paper4_label"]
    df_keep ["flu_label"]=df_keep ["paper4_label"]
    df_keep ["com_label"]=df_keep ["paper4_label"]
    df_keep ["data_id"]=np .arange (len (df_keep ),dtype =int )

    args .out_dataset_json .parent .mkdir (parents =True ,exist_ok =True )
    df_keep .to_json (args .out_dataset_json )
    np .save (args .out_audio_npy ,a_keep .astype (np .float32 ))
    np .save (args .out_video_npy ,v_keep .astype (np .float32 ))

    out_map =args .out_dataset_json .parent /"paper4_label_map.json"
    out_map .write_text (json .dumps (PAPER4_NAME ,indent =2 ),encoding ="utf-8")

    print (f"Saved: {args .out_dataset_json }")
    print (f"Saved: {args .out_audio_npy }")
    print (f"Saved: {args .out_video_npy }")
    print (f"Saved: {out_map }")
    print ("Class counts:",df_keep ["paper4_name"].value_counts ().to_dict ())
    if dropped :
        print ("Dropped types (not mappable to paper 4-class):",dropped )


if __name__ =="__main__":
    main ()
