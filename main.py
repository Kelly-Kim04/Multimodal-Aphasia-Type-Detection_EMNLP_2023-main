import os 
import pandas as pd 
import numpy as np 
import random 
from pprint import pprint 
from pathlib import Path 
import argparse 
from datetime import datetime 
import warnings 

"""
Purpose: Training and evaluation pipeline, including data loading, model setup, and metrics.
Terms: split = cross-validation fold; modal = modality selection string; graphuse = enable graph encoder; chunk_size = segments per sample; num_token = max disfluency tokens used for graph features.
"""

"""
Main training and evaluation pipeline.
Purpose: load aligned multimodal inputs, train the classifier, run fold-based evaluation, and save metrics.
Key terms: modality = text/audio/video input stream; graphuse = toggle for graph encoder path;
fold = one split in 5-fold cross-validation; epoch = one full pass over training batches;
train_loss = optimization objective minimized during training.
"""

warnings .filterwarnings ('ignore')
import json 

from sklearn .metrics import classification_report 
from sklearn .model_selection import StratifiedGroupKFold 


import torch 
from torch import nn 
import torch .nn .functional as F 
from torch .utils .data import Dataset ,DataLoader ,TensorDataset 
from torch .optim .lr_scheduler import ExponentialLR ,CosineAnnealingWarmRestarts 
from pytorch_lightning import LightningDataModule ,LightningModule ,Trainer ,seed_everything 
from pytorch_lightning .callbacks .early_stopping import EarlyStopping 
from pytorch_lightning .callbacks import Callback 


from transformers import BertTokenizer ,BertModel ,RobertaTokenizer ,RobertaModel 
from torch .optim import AdamW 


from loss import loss_function ,true_metric_loss 
import configparser 


from modules .mult_modules .transformerEncoder import TransformerEncoder 
from modules .mult_modules .mulT import MULTModel 

from modules .gnn_modules .self_att import Attention 
try :
    from modules .gnn_modules .build_graph import build_graph 
    from modules .gnn_modules .graphconv import SAGEConv ,HeteroGraphConv 
    import dgl 
    DGL_AVAILABLE =True 
    DGL_IMPORT_ERROR =None 
except Exception as _dgl_error :
    build_graph =None 
    SAGEConv =None 
    HeteroGraphConv =None 
    dgl =None 
    DGL_AVAILABLE =False 
    DGL_IMPORT_ERROR =_dgl_error 

os .environ ['TORCH']=torch .__version__ 
os .environ ['DGLBACKEND']='pytorch'

def th_seed_everything (seed :int =2023 ):
    random .seed (seed )
    np .random .seed (seed )
    os .environ ["PYTHONHASHSEED"]=str (seed )
    torch .manual_seed (seed )
    torch .cuda .manual_seed (seed )
    torch .backends .cudnn .deterministic =True 
    torch .backends .cudnn .benchmark =True 

class Arg :
    epochs :int =50 
    max_length :int =50 
    report_cycle :int =30 
    cpu_workers :int =os .cpu_count ()
    test_mode :bool =False 
    optimizer :str ='AdamW'
    lr_scheduler :str ='exp'
    fp16 :bool =False 
    batch_size :int =32 


class EpochHistoryLogger (Callback ):
    """Persist epoch-level metrics so fold learning curves can be plotted later."""

    def __init__ (self ,save_tag :str ,split :int ,out_dir :str ="./_result/history"):
        super ().__init__ ()
        self .save_tag =save_tag 
        self .split =split 
        self .out_dir =Path (out_dir )
        self .rows =[]
        self .run_time =datetime .now ().__format__ ("%m%d_%H%M%S%Z")

    @staticmethod 
    def _to_float (value ):
        if value is None :
            return np .nan 
        if isinstance (value ,torch .Tensor ):
            value =value .detach ().cpu ().item ()
        try :
            return float (value )
        except Exception :
            return np .nan 

    def on_train_epoch_end (self ,trainer ,pl_module ):
        metrics =trainer .callback_metrics 
        optimizer =trainer .optimizers [0 ]if trainer .optimizers else None 
        lr =optimizer .param_groups [0 ]['lr']if optimizer and optimizer .param_groups else np .nan 

        row ={
        "save":self .save_tag ,
        "split":self .split ,
        "epoch":int (trainer .current_epoch ),
        "global_step":int (trainer .global_step ),
        "train_loss":self ._to_float (metrics .get ("train_loss")),
        "lr":self ._to_float (lr ),
        }


        row ["val_loss"]=self ._to_float (metrics .get ("val_loss"))
        self .rows .append (row )

    def on_fit_end (self ,trainer ,pl_module ):
        if not self .rows :
            return 
        self .out_dir .mkdir (parents =True ,exist_ok =True )
        out_path =self .out_dir /f"{self .run_time }_{self .save_tag }_split{self .split }_history.csv"
        pd .DataFrame (self .rows ).to_csv (out_path ,index =False )
        print (f"[INFO] Saved epoch history: {out_path }")


class Model (LightningModule ):
    def __init__ (self ,args ,config ):
        super ().__init__ ()


        self .file_path =configparser .ConfigParser ()
        self .file_path .read ('path.ini')

        self .args =args 
        self .config =config 
        self .seed =self .config ['random_seed']
        self .gpu =self .config ['gpu']
        self .run_device =torch .device (f"cuda:{self .gpu }")if torch .cuda .is_available ()else torch .device ("cpu")
        self .split =self .config ['split']
        self .save =self .config ['save']
        self .batch_size =self .args .batch_size 
        self .data_path_override =self .config .get ('data_path',None )
        self .a_feat_path_override =self .config .get ('a_feat_path',None )
        self .v_feat_path_override =self .config .get ('v_feat_path',None )


        self .chunk_size =self .config ['chunk_size']
        self .embed_type =self .config ['embed_type']

        self .dropout =nn .Dropout (self .config ['dropout'])
        self .loss_type =self .config ['loss']

        self .y_col =self .config ['y_col']
        self .modal =self .config ['modal']
        modal_parts =self .modal .split ('_')
        if len (modal_parts )!=3 :
            raise ValueError (f"--modal must have 3 parts like t_a_v, got: {self .modal }")
        self .use_text =modal_parts [0 ]!='x'
        self .use_audio =modal_parts [1 ]!='x'
        self .use_video =modal_parts [2 ]!='x'



        self .t ,self .a ,self .v ='t','a','v'

        self .att =self .config ['att']
        self .tonly ,self .aonly ,self .vonly =self .att .split ('_')
        self .num_labels =self .config ['num_labels']



        try :
            data_path =self .data_path_override or self .file_path ['data_path']['chunk'+str (self .chunk_size )]
            _df_labels =pd .read_json (data_path )
            inferred_num_labels =int (_df_labels [self .y_col ].max ())+1 
            if inferred_num_labels >self .num_labels :
                print (
                f"[WARN] --num_labels={self .num_labels } is too small for "
                f"{self .y_col } max id {inferred_num_labels -1 }. "
                f"Auto-adjusting num_labels to {inferred_num_labels }."
                )
                self .num_labels =inferred_num_labels 
                self .config ['num_labels']=inferred_num_labels 
        except Exception as e :
            print (f"[WARN] Could not infer num_labels from dataset: {e }")

        self .output_dim =self .num_labels 
        self .txt_col ='asr_body_pre'
        self .token_num =self .config ['num_token']
        if self .embed_type =="bert":
            pretrained ="bert-base-uncased"
            self .tokenizer =BertTokenizer .from_pretrained (pretrained ,do_lower_case =True )
            self .model =BertModel .from_pretrained (pretrained )

        elif self .embed_type =="rb":
            pretrained ='roberta-base'
            self .tokenizer =RobertaTokenizer .from_pretrained (pretrained ,do_lower_case =True )
            self .model =RobertaModel .from_pretrained (pretrained )
        self .pad_token_id =self .tokenizer .pad_token_id if self .tokenizer .pad_token_id is not None else 1 

        self .a_hidden =int (self .file_path ['hidden'][self .a ])
        self .t_hidden =int (self .file_path ['hidden'][self .t ])
        self .v_hidden =int (self .file_path ['hidden'][self .v ])
        self .a_in_proj =None 
        self .v_in_proj =None 

        self .gnn_size =768 
        self .agg_type =self .config ['agg_type']
        self .hetero_type =self .config ['hetero_type']
        self .conv =None 
        if self .config ['graphuse']:
            if not DGL_AVAILABLE :
                raise RuntimeError (
                f"Graph mode requires DGL, but import failed: {DGL_IMPORT_ERROR }"
                )


            if self .config ['rel_type']=='v':
                rel_names ={'vk':(int (self .v_hidden )*3 ,int (self .t_hidden )),
                'kv':(int (self .t_hidden ),int (self .v_hidden )*3 )}
            elif self .config ['rel_type']=='a':
                rel_names ={'ak':(int (self .a_hidden )*3 ,int (self .t_hidden )),
                'ka':(int (self .t_hidden ),int (self .a_hidden )*3 ),
                'vk':(int (self .v_hidden )*3 ,int (self .t_hidden )),
                'kv':(int (self .t_hidden ),int (self .v_hidden )*3 )}
            elif self .config ['rel_type']=='va':
                rel_names ={'ak':(int (self .a_hidden )*3 ,int (self .t_hidden )),
                'ka':(int (self .t_hidden ),int (self .a_hidden )*3 ),
                'vk':(int (self .v_hidden )*3 ,int (self .t_hidden )),
                'kv':(int (self .t_hidden ),int (self .v_hidden )*3 )}
            else :
                raise ValueError (f"Unsupported rel_type: {self .config ['rel_type']}")


            mod_dict ={
            rel :SAGEConv ((src_dim ,dst_dim ),self .gnn_size ,aggregator_type =self .agg_type )
            for rel ,(src_dim ,dst_dim )in rel_names .items ()
            }
            self .conv =HeteroGraphConv (mod_dict ,aggregate =self .hetero_type )

        self .v_lstm =nn .LSTM (input_size =self .v_hidden ,
        hidden_size =self .v_hidden ,
        num_layers =2 ,
        bidirectional =True ,
        batch_first =True )

        self .a_lstm =nn .LSTM (input_size =self .a_hidden ,
        hidden_size =self .a_hidden ,
        num_layers =2 ,
        bidirectional =True ,
        batch_first =True )

        self .v_atten =Attention (self .config ['gpu'],int (self .v_hidden *2 ),batch_first =True )
        self .a_atten =Attention (self .config ['gpu'],int (self .a_hidden *2 ),batch_first =True )
        self .dropout =nn .Dropout (self .config ['dropout'])


        if self .config ['graphuse']:
            self .MULTModel =MULTModel (self .config ,self .file_path ,use_origin =True )
        else :
            self .MULTModel =MULTModel (self .config ,self .file_path ,use_origin =False )

        self .fc1 =nn .Linear (self .t_hidden ,int (self .t_hidden /2 ))
        self .fc2 =nn .Linear (int (self .t_hidden /2 ),self .output_dim )

    def forward (self ,labels ,txt ,aud ,vid ,idx_ ,**kwargs ):

        if not self .use_text :
            txt =torch .full_like (txt ,fill_value =self .pad_token_id )
        if not self .use_audio :
            aud =torch .zeros_like (aud )
        if not self .use_video :
            vid =torch .zeros_like (vid )


        batch_size ,seq_ =txt .shape 
        if self .v_in_proj is None and vid .shape [-1 ]!=self .v_hidden :
            self .v_in_proj =nn .Linear (vid .shape [-1 ],self .v_hidden ).to (vid .device )
        if self .a_in_proj is None and aud .shape [-1 ]!=self .a_hidden :
            self .a_in_proj =nn .Linear (aud .shape [-1 ],self .a_hidden ).to (aud .device )
        if self .v_in_proj is not None :
            vid =self .v_in_proj (vid )
        if self .a_in_proj is not None :
            aud =self .a_in_proj (aud )
        v_h ,_ =self .v_lstm (vid )
        v_h ,v_att_score =self .v_atten (v_h )

        a_h ,_ =self .a_lstm (aud )
        a_h ,a_att_score =self .a_atten (a_h )


        def historic_feat (feat ):
            next_ =torch .cat ([feat [1 :,:,:],feat [0 ,:,:].unsqueeze (0 )],axis =0 )
            past_ =torch .cat ([feat [-1 ,:,:].unsqueeze (0 ),feat [:-1 ,:,:]],axis =0 )

            feat =torch .cat ([feat ,next_ ,past_ ],axis =2 )
            return feat 
        vid_h =historic_feat (v_h )
        aud_h =historic_feat (a_h )



        if self .config ['graphuse']:
            bg =dgl .batch ([self .g_list [idx ]for idx in idx_ ])
            bg .ndata ['features']['a']=a_h .reshape (-1 ,int (self .a_hidden *2 ))
            bg .ndata ['features']['v']=v_h .reshape (-1 ,int (self .v_hidden *2 ))
            bg .ndata ['features']['k']=self .key_embed .repeat (batch_size ,1 ,1 ).reshape (-1 ,self .t_hidden )

            if self .config ['edge_weight']:
                mod_args =bg .edata ['weights']
            else :
                mod_args =None 
            gnn_h =self .conv (g =bg ,inputs =bg .ndata ['features'],mod_args =mod_args )



        if self .config ['update']:
            key_embed =gnn_h ['k'].reshape (batch_size ,-1 ,self .gnn_size )

            with torch .no_grad ():
                new_embedding =self .model .embeddings .word_embeddings .weight .data .clone ()
                new_embedding [self .keyword_token ]=key_embed [0 ]
                self .model .embeddings .word_embeddings .weight .set_ (new_embedding )

        if self .config ['graphuse']:
            if self .config ['rel_type']=='v':
                aud_h =gnn_h ['v'].reshape (batch_size ,-1 ,self .gnn_size )
                vid_h =aud_h 
            elif self .config ['rel_type']=='a':
                vid_h =gnn_h ['a'].reshape (batch_size ,-1 ,self .gnn_size )
                aud_h =vid_h 

            elif self .config ['rel_type']=='va':
                aud_h =gnn_h ['a'].reshape (batch_size ,-1 ,self .gnn_size )
                vid_h =gnn_h ['v'].reshape (batch_size ,-1 ,self .gnn_size )
        txt_h =self .model (input_ids =txt )


        relation_h ,_ ,att_vl =self .MULTModel (txt_h [0 ],aud_h ,vid_h )
        last_h_l =txt_h [1 ]+relation_h 


        logits =self .fc2 (F .relu (self .fc1 (last_h_l )))
        loss =loss_function (logits ,labels ,self .loss_type ,self .num_labels ,1.8 )

        return logits ,loss ,att_vl ,v_att_score 

    def configure_optimizers (self ):
        if self .config ['optimizer']=='adamw':
            optimizer =AdamW (self .parameters (),lr =self .config ['lr'])
        elif self .config ['optimizer']=='adamwp':
            from adamp import AdamP 
            optimizer =AdamP (self .parameters (),lr =self .config ['lr'])
        else :
            raise NotImplementedError ('Only AdamW and AdamP is Supported!')

        if self .config ['lr_scheduler']=='cos':
            scheduler =CosineAnnealingWarmRestarts (optimizer ,T_0 =1 ,T_mult =2 )
        elif self .config ['lr_scheduler']=='exp':
            scheduler =ExponentialLR (optimizer ,gamma =0.2 )
        else :
            raise NotImplementedError ('Only cos and exp lr scheduler is Supported!')


        return {
        'optimizer':optimizer ,
        'scheduler':scheduler ,
        }

    def preprocess_dataframe (self ):

        data_path =self .data_path_override or self .file_path ['data_path']['chunk'+str (self .chunk_size )]
        df =pd .read_json (data_path )

        aud_feat_path =self .a_feat_path_override or self .file_path ['feature_path'][self .a +str (self .chunk_size +2 )]
        vid_feat_path =self .v_feat_path_override or self .file_path ['feature_path'][self .v +str (self .chunk_size +2 )]
        aud_feat =np .load (aud_feat_path )
        vid_feat =np .load (vid_feat_path )


        disfluency_files =sorted (Path ("./dataset").glob ("*disfluency_tk_300.json"))
        if not disfluency_files :
            raise FileNotFoundError ("Could not find dataset/*disfluency_tk_300.json")
        with open (disfluency_files [0 ],'r')as f :
            keywords =json .load (f )

        keywords =keywords [:self .token_num ]
        if self .config ['update']:
            print ("vocab size (before) : ",len (self .tokenizer ))
            self .tokenizer .add_tokens (keywords ,special_tokens =False )
            print ("vocab size (after) : ",len (self .tokenizer ))
            self .model .resize_token_embeddings (len (self .tokenizer ))

        self .keyword_token =torch .tensor (self .tokenizer .encode (' '.join (keywords ))[1 :-1 ])
        self .key_embed =self .model (input_ids =self .keyword_token .unsqueeze (0 ))[0 ]


        print ('tokenizing')
        df [self .txt_col ]=df [self .txt_col ].map (lambda x :self .tokenizer .encode (
        str (x ),
        padding ='max_length',
        max_length =self .args .max_length ,
        truncation =True ,
        ))


        if self .config ['graphuse']:
            print ('build graph')
            self .g_list =build_graph (self .config ,self .file_path ).data_load (self .run_device )



        kf =StratifiedGroupKFold (n_splits =5 ,shuffle =True ,random_state =self .seed )
        for i ,(train_idxs ,test_idxs )in enumerate (kf .split (df ,df ['type_label'],df ['user_name'])):
            if i ==self .split :
                break 
            pprint (f"data Size: {len (train_idxs )}, {len (test_idxs )}")

        df_train =df .iloc [train_idxs ]
        df_test =df .iloc [test_idxs ]


        if self .config ['train_gender']=='female':
            df_train =df_train [df_train .sex =='female']

        elif self .config ['train_gender']=='male':
            df_train =df_train [df_train .sex =='male']

        train_idxs =df_train .index .tolist ()
        pprint (f"data Size: {len (df_train )}, {len (df_test )}")



        self .train_data =TensorDataset (
        torch .tensor (df_train ['data_id'].tolist (),dtype =torch .long ),
        torch .tensor (df_train [self .y_col ].tolist (),dtype =torch .long ),
        torch .tensor (df_train [self .txt_col ].tolist (),dtype =torch .long ),
        torch .tensor (np .nan_to_num (aud_feat [train_idxs ].astype ('float64')),dtype =torch .float ),
        torch .tensor (np .nan_to_num (vid_feat [train_idxs ].astype ('float64')),dtype =torch .float ),
        torch .tensor (train_idxs ,dtype =torch .long )
        )

        self .test_data =TensorDataset (
        torch .tensor (df_test ['data_id'].tolist (),dtype =torch .long ),
        torch .tensor (df_test [self .y_col ].tolist (),dtype =torch .long ),
        torch .tensor (df_test [self .txt_col ].tolist (),dtype =torch .long ),
        torch .tensor (np .nan_to_num (aud_feat [test_idxs ].astype ('float64')),dtype =torch .float ),
        torch .tensor (np .nan_to_num (vid_feat [test_idxs ].astype ('float64')),dtype =torch .float ),
        torch .tensor (test_idxs ,dtype =torch .long )
        )

    def train_dataloader (self ):
        return DataLoader (
        self .train_data ,
        batch_size =self .batch_size ,
        shuffle =True ,
        num_workers =self .args .cpu_workers ,
        )

    def test_dataloader (self ):
        return DataLoader (
        self .test_data ,
        batch_size =self .batch_size ,
        shuffle =False ,
        num_workers =self .args .cpu_workers ,
        )

    def on_test_epoch_start (self ):
        self ._test_losses =[]
        self ._test_y_true =[]
        self ._test_y_pred =[]
        self ._test_data_id =[]
        self ._test_att_save =[]
        self ._test_lstm_att_save =[]

    def training_step (self ,batch ,batch_idx ):
        data_id ,labels ,txt ,aud ,vid ,idx_ =batch 
        logits ,loss ,att_vl ,v_att_score =self (labels ,txt ,aud ,vid ,idx_ )
        self .log ("train_loss",loss )

        return {'loss':loss }

    def test_step (self ,batch ,batch_idx ):
        data_id ,labels ,txt ,aud ,vid ,idx_ =batch 
        logits ,loss ,att_vl ,v_att_score =self (labels ,txt ,aud ,vid ,idx_ )

        att_save =list (att_vl .detach ().cpu ().numpy ())
        lstm_att_save =list (v_att_score .detach ().cpu ().numpy ())

        preds =logits .argmax (dim =-1 )
        y_true =list (labels .cpu ().numpy ())
        y_pred =list (preds .cpu ().numpy ())
        data_id =list (data_id .cpu ().numpy ())
        self ._test_losses .append (loss .detach ().cpu ())
        self ._test_y_true +=y_true 
        self ._test_y_pred +=y_pred 
        self ._test_data_id +=data_id 
        self ._test_att_save +=att_save 
        self ._test_lstm_att_save +=lstm_att_save 

    def on_test_epoch_end (self ):
        if len (self ._test_losses )==0 :
            return 

        loss =float (torch .stack (self ._test_losses ).mean ())

        y_true =np .asanyarray (self ._test_y_true )
        y_pred =np .asanyarray (self ._test_y_pred )
        data_id =np .asanyarray (self ._test_data_id )

        val_score =classification_report (
        y_true ,
        y_pred ,
        labels =list (range (self .num_labels )),
        output_dict =True ,
        zero_division =0 ,
        )
        print (val_score )

        val_df =pd .DataFrame .from_dict (val_score ).T .reset_index ()
        val_df =val_df .rename (columns ={'index':'category'})
        val_df ['save']=self .save 
        val_df ['chunk_size']=self .chunk_size 
        val_df ['test_size']=len (y_pred )
        val_df ['split']=self .split 
        val_df ['y_col']=self .y_col 
        val_df ['modal']=self .modal 
        val_df ['embed']=self .embed_type 
        val_df ['agg_type']=self .agg_type 
        val_df ['hetero_type']=self .agg_type 
        val_df ['config']=str (self .config )

        pred_dict ={
        'save':[self .save ]*len (y_pred ),
        'data_id':data_id ,
        'chunk_size':[self .chunk_size ]*len (y_pred ),
        'test_size':[len (y_pred )]*len (y_pred ),
        'split':[self .split ]*len (y_pred ),
        'y_col':[self .y_col ]*len (y_pred ),
        'modal':[self .modal ]*len (y_pred ),
        'embed':[self .embed_type ]*len (y_pred ),
        'agg_type':[self .agg_type ]*len (y_pred ),
        'hetero_type':[self .hetero_type ]*len (y_pred ),
        'config':[str (self .config )]*len (y_pred ),

        'true':y_true ,
        'pred':y_pred ,
        }


        self .save_path =f"./_result/"
        Path (f"{self .save_path }/pred").mkdir (parents =True ,exist_ok =True )
        self .save_time =datetime .now ().__format__ ("%m%d_%H%M%S%Z")
        pd .DataFrame (val_df ).to_csv (f'{self .save_path }{self .save_time }_{self .save }.csv',index =False )
        pd .DataFrame (pred_dict ).to_csv (f'{self .save_path }pred/{self .save_time }_{self .save }_pred.csv',index =False )


def main (args ,config ):
    print ("Using PyTorch Ver",torch .__version__ )
    print ("Fix Seed:",config ['random_seed'])
    seed_everything (config ['random_seed'])
    th_seed_everything (config ['random_seed'])

    model =Model (args ,config )
    model .preprocess_dataframe ()

    early_stop_callback =EarlyStopping (
    monitor ='train_loss',
    min_delta =0.00 ,
    patience =10 ,
    verbose =True ,
    mode ='min'
    )

    print (":: Start Training ::")
    use_cuda =torch .cuda .is_available ()
    epoch_history_callback =EpochHistoryLogger (
    save_tag =config ['save'],
    split =config ['split'],
    )

    trainer =Trainer (
    logger =False ,
    enable_checkpointing =False ,
    max_epochs =args .epochs ,
    fast_dev_run =args .test_mode ,
    num_sanity_val_steps =None if args .test_mode else 0 ,
    callbacks =[early_stop_callback ,epoch_history_callback ],
    deterministic =False ,

    accelerator ='gpu'if use_cuda else 'cpu',
    devices =[config ['gpu']]if use_cuda else 1 ,
    precision =16 if args .fp16 else 32 
    )

    trainer .fit (model ,train_dataloaders =model .train_dataloader ())
    trainer .test (model ,dataloaders =model .test_dataloader ())

if __name__ =='__main__':

    parser =argparse .ArgumentParser ("main.py",formatter_class =argparse .ArgumentDefaultsHelpFormatter )
    parser .add_argument ("--random_seed",type =int ,default =2023 )
    parser .add_argument ("--dropout",type =float ,default =0.01 ,help ="dropout probablity")
    parser .add_argument ("--lr",type =float ,default =5e-5 ,help ="learning rate")
    parser .add_argument ("--gpu",type =int ,default =0 ,help ="GPU index")
    parser .add_argument ("--optimizer",type =str ,default ='adamw')
    parser .add_argument ("--lr_scheduler",type =str ,default ='exp')
    parser .add_argument ("--loss",type =str ,default ="cross")
    parser .add_argument ("--split",type =int ,default =0 )
    parser .add_argument ("--chunk_size",type =int ,default =50 )
    parser .add_argument ("--y_col",type =str ,default ='type_label')
    parser .add_argument ("--num_labels",type =int ,default =4 )
    parser .add_argument ("--modal",type =str ,default ="t_a_v")
    parser .add_argument ("--att",type =str ,default ="t_a_v")
    parser .add_argument ("--embed_type",type =str ,default ="rb")
    parser .add_argument ("--agg_type",type =str ,default ="bilstm")
    parser .add_argument ("--hetero_type",type =str ,default ="min")
    parser .add_argument ('--update',action ='store_true')
    parser .add_argument ('--no-update',dest ='update',action ='store_false')
    parser .add_argument ('--edge_weight',action ='store_true')
    parser .add_argument ('--no-edge_weight',dest ='edge_weight',action ='store_false')
    parser .add_argument ('--graphuse',action ='store_true')
    parser .add_argument ('--no-graphuse',dest ='graphuse',action ='store_false')
    parser .add_argument ('--rel_type',type =str ,default ='va')
    parser .add_argument ('--train_gender',type =str ,default ='both')
    parser .add_argument ("--num_token",type =int ,default =150 )
    parser .add_argument ("--save",type =str ,default ="rebuttal")
    parser .add_argument ("--data_path",type =str ,default =None )
    parser .add_argument ("--a_feat_path",type =str ,default =None )
    parser .add_argument ("--v_feat_path",type =str ,default =None )

    parser .set_defaults (graphuse =True )
    config =parser .parse_args ()
    print (config )
    args =Arg ()

    main (args ,config .__dict__ )
