import argparse 
from pathlib import Path 
import numpy as np 

"""
Purpose: Data and feature preprocessing utilities (audio/video/text).
Terms: steps = max segments per sample; embedding = pooled feature vector; segment = time-bounded clip used for feature extraction.
"""

"""
Pose motion feature augmentation.
Purpose: add velocity and acceleration to pose features to better capture gesture dynamics.
Key terms: velocity = first difference over time; acceleration = second difference.
"""


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--pose-npy",type =Path ,default =Path ("./dataset/pose_chunk52_feat.npy"))
    parser .add_argument ("--out-npy",type =Path ,default =Path ("./dataset/pose_chunk52_motion_feat.npy"))
    parser .add_argument ("--mode",choices =["concat","motion"],default ="concat")
    args =parser .parse_args ()

    pose =np .load (args .pose_npy )
    if pose .ndim !=3 :
        raise ValueError (f"Expected pose array [N, T, D], got {pose .shape }")

    velocity =np .diff (pose ,axis =1 ,prepend =pose [:,:1 ,:])
    accel =np .diff (velocity ,axis =1 ,prepend =velocity [:,:1 ,:])

    if args .mode =="motion":
        out =np .concatenate ([velocity ,accel ],axis =-1 )
    else :
        out =np .concatenate ([pose ,velocity ,accel ],axis =-1 )

    args .out_npy .parent .mkdir (parents =True ,exist_ok =True )
    np .save (args .out_npy ,out .astype (np .float32 ))
    print (f"Saved motion-augmented pose features: {args .out_npy } shape={out .shape }")


if __name__ =="__main__":
    main ()
