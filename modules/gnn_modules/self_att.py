import os 
import pandas as pd 
import numpy as np 
from pprint import pprint 

import torch 
from torch import nn 
import torch .nn .functional as F 
from tqdm import tqdm 



"""
Purpose: Model components (encoders, fusion layers, graph modules, attention).
Terms: encoder = maps raw inputs to embeddings; projection = linear map to target dimension; fusion = combines modalities; graphuse = enable message passing across modalities.
"""

"""
Self-attention helpers for sequence feature weighting.
Purpose: compute attention weights over sequence steps and produce context-aware pooled representations.
Key terms: attention weight = relative importance of a step; context vector = weighted sequence summary.
"""

class Attention (nn .Module ):
    def __init__ (self ,device ,hidden_size ,batch_first =False ):
        super (Attention ,self ).__init__ ()

        self .hidden_size =hidden_size 
        self .batch_first =batch_first 
        self .device =device 
        self .att_weights =nn .Parameter (torch .Tensor (1 ,hidden_size ),requires_grad =True )

        stdv =1.0 /np .sqrt (self .hidden_size )
        for weight in self .att_weights :
            nn .init .uniform_ (weight ,-stdv ,stdv )

    def get_mask (self ):
        pass 

    def forward (self ,inputs ):
        if self .batch_first :
            batch_size ,max_len =inputs .size ()[:2 ]
        else :
            max_len ,batch_size =inputs .size ()[:2 ]


        weights =torch .bmm (torch .tanh (inputs ),
        self .att_weights 
        .permute (1 ,0 )
        .unsqueeze (0 )
        .repeat (batch_size ,1 ,1 )
        )

        attentions =torch .softmax (F .relu (weights .squeeze ()),dim =-1 )


        mask =torch .ones (attentions .size (),requires_grad =True ,device =inputs .device )



        masked =attentions *mask 
        _sums =masked .sum (-1 ).unsqueeze (-1 )

        attentions =masked .div (_sums )

        if attentions .dim ()==1 :
            attentions =attentions .unsqueeze (1 )


        weighted =torch .mul (inputs ,attentions .unsqueeze (-1 ).expand_as (inputs ))




        return weighted ,attentions 
