import pandas as pd 
import numpy as np 
from tqdm import tqdm 
import torch 
from torch import nn 
import itertools 
import os 

"""
Purpose: Model components (encoders, fusion layers, graph modules, attention).
Terms: encoder = maps raw inputs to embeddings; projection = linear map to target dimension; fusion = combines modalities; graphuse = enable message passing across modalities.
"""

"""
Graph construction utilities for the speech-gesture encoder.
Purpose: build per-sample heterogeneous graphs and attach node/edge features for graph message passing.
Key terms: node = modality element in graph; edge = relation between nodes; adjacency = connectivity matrix.
"""

os .environ ['TORCH']=torch .__version__ 
os .environ ['DGLBACKEND']='pytorch'
import dgl 
from sklearn .preprocessing import MinMaxScaler 
import configparser 


class build_graph :

    def __init__ (self ,config ,file_path ):

        chunk_size =config ['chunk_size']
        num_token =config ['num_token']

        self .config =config 
        def historic_feat (feat ):
            next_ =np .append (feat [1 :,:,:],np .expand_dims (feat [0 ,:,:],axis =0 ),axis =0 )
            past_ =np .append (np .expand_dims (feat [-1 ,:,:],axis =0 ),feat [:-1 ,:,:],axis =0 )

            historic =np .concatenate ([feat ,next_ ,past_ ],axis =2 )

            return historic 



        adj_key ='adj'+str (chunk_size )
        adj_path =file_path ['graph'][adj_key ]if (adj_key in file_path ['graph'])else None 
        if (adj_path is not None )and os .path .exists (adj_path ):
            self .u_w =np .load (adj_path )[:,:,:num_token ]
            self .u_w =MinMaxScaler ().fit_transform (self .u_w .reshape (self .u_w .shape [0 ],-1 )).reshape (self .u_w .shape )
        else :

            data_key ='chunk'+str (chunk_size )
            data_path =file_path ['data_path'][data_key ]if (data_key in file_path ['data_path'])else None 
            if data_path is None or not os .path .exists (data_path ):
                raise FileNotFoundError (
                f"Missing both adjacency artifact ({adj_path }) and data json ({data_path }) for graph construction."
                )
            n_samples =len (pd .read_json (data_path ))
            self .u_w =np .ones ((n_samples ,chunk_size ,num_token ),dtype =np .float32 )
            print (f"[WARN] Graph adjacency file not found at {adj_path }. Using dense fallback adjacency {self .u_w .shape }.")




        feat_key_a ='a'+str (chunk_size +2 )
        feat_key_v ='v'+str (chunk_size +2 )
        self .a_feat =np .load (file_path ['feature_path'][feat_key_a ])
        self .v_feat =np .load (file_path ['feature_path'][feat_key_v ])

        self .a_feat =historic_feat (self .a_feat )
        self .v_feat =historic_feat (self .v_feat )



        if self .a_feat .shape [1 ]!=chunk_size :
            self .a_feat =self .a_feat [:,:chunk_size ,:]
        if self .v_feat .shape [1 ]!=chunk_size :
            self .v_feat =self .v_feat [:,:chunk_size ,:]


        k_path =file_path ['feature_path']['k']if ('k'in file_path ['feature_path'])else None 
        if (k_path is not None )and os .path .exists (k_path ):
            self .k_feat =np .load (k_path )[:num_token ,:]
        else :
            self .k_feat =np .zeros ((num_token ,768 ),dtype =np .float32 )


        print (self .u_w .shape ,self .a_feat .shape ,self .v_feat .shape ,self .k_feat .shape )

    def data_load (self ,device ):
        graph_list =[]
        dev =torch .device (device )

        for i ,arr in tqdm (enumerate (self .u_w )):
            src_idx ,dst_idx =np .nonzero (arr )
            u_w_mat =torch .tensor (np .vstack ([src_idx ,dst_idx ]),dtype =torch .long ,device =dev )


            a_feat =torch .tensor (np .nan_to_num (self .a_feat [i ]),dtype =torch .float ,device =dev )
            v_feat =torch .tensor (np .nan_to_num (self .v_feat [i ]),dtype =torch .float ,device =dev )
            k_feat =torch .tensor (np .nan_to_num (self .k_feat ),dtype =torch .float ,device =dev )
            e_feat =torch .tensor (arr [src_idx ,dst_idx ],dtype =torch .float ,device =dev )

            data_dict ={}
            num_nodes_dict ={}
            node_feat_dict ={}
            edge_feat_dict ={}

            if self .config ['rel_type']=='v':
                data_dict [('v','vk','k')]=(u_w_mat [0 ],u_w_mat [1 ])
                data_dict [('k','kv','v')]=(u_w_mat [1 ],u_w_mat [0 ])
                num_nodes_dict ['v']=arr .shape [0 ]
                node_feat_dict ['v']=v_feat 
                edge_feat_dict ['vk']=e_feat 
                edge_feat_dict ['kv']=e_feat 

            elif self .config ['rel_type']=='a':
                data_dict [('a','ak','k')]=(u_w_mat [0 ],u_w_mat [1 ])
                data_dict [('k','ka','a')]=(u_w_mat [1 ],u_w_mat [0 ])
                num_nodes_dict ['a']=arr .shape [0 ]
                node_feat_dict ['a']=a_feat 
                edge_feat_dict ['ak']=e_feat 
                edge_feat_dict ['ka']=e_feat 

            elif self .config ['rel_type']=='va':
                data_dict [('v','vk','k')]=(u_w_mat [0 ],u_w_mat [1 ])
                data_dict [('k','kv','v')]=(u_w_mat [1 ],u_w_mat [0 ])
                num_nodes_dict ['v']=arr .shape [0 ]
                node_feat_dict ['v']=v_feat 
                edge_feat_dict [('v','vk','k')]=e_feat 
                edge_feat_dict [('k','kv','v')]=e_feat 

                data_dict [('a','ak','k')]=(u_w_mat [0 ],u_w_mat [1 ])
                data_dict [('k','ka','a')]=(u_w_mat [1 ],u_w_mat [0 ])
                num_nodes_dict ['a']=arr .shape [0 ]
                node_feat_dict ['a']=a_feat 
                edge_feat_dict [('a','ak','k')]=e_feat 
                edge_feat_dict [('k','ka','a')]=e_feat 


            num_nodes_dict ['k']=arr .shape [1 ]
            node_feat_dict ['k']=k_feat 


            g =dgl .heterograph (data_dict =data_dict ,num_nodes_dict =num_nodes_dict ).to (dev )
            g .ndata ['features']=node_feat_dict 

            if self .config ['edge_weight']:
                g .edata ['weights']=edge_feat_dict 

            graph_list .append (g )

        return graph_list 
