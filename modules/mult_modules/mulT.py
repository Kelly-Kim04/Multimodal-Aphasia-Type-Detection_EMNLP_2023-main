import torch 
from torch import nn 
import torch .nn .functional as F 
from .transformerEncoder import TransformerEncoder 




"""
Purpose: Model components (encoders, fusion layers, graph modules, attention).
Terms: encoder = maps raw inputs to embeddings; projection = linear map to target dimension; fusion = combines modalities; graphuse = enable message passing across modalities.
"""

"""
Multimodal fusion module based on cross-modal transformers.
Purpose: project modality features, exchange cross-modal information, and produce fused representations for prediction.
Key terms: cross-modal attention = one modality attends to another; fusion = combined representation.
"""

class MULTModel (nn .Module ):
    def __init__ (self ,config ,file_path ,use_origin =False ):
        """
        Construct a MulT model.
        """
        super (MULTModel ,self ).__init__ ()
        modal_parts =config ['modal'].split ('_')
        if len (modal_parts )!=3 :
            raise ValueError (f"modal must have 3 parts like t_a_v, got: {config ['modal']}")

        self .t ,self .a ,self .v ='t','a','v'
        self .tonly ,self .aonly ,self .vonly =config ['att'].split ('_')

        if use_origin :
            self .orig_d_l ,self .orig_d_a ,self .orig_d_v =[int (file_path ['hidden'][self .t ])]*3 
        else :
            self .orig_d_l =int (file_path ['hidden'][self .t ])
            self .orig_d_a =int (file_path ['hidden'][self .a ])*6 
            self .orig_d_v =int (file_path ['hidden'][self .v ])*6 

        self .d_l ,self .d_a ,self .d_v =50 ,50 ,50 

        self .lonly =True if self .tonly !='x'else False 
        self .aonly =True if self .aonly !='x'else False 
        self .vonly =True if self .vonly !='x'else False 

        self .num_heads =5 
        self .layers =5 
        self .attn_dropout =0.1 
        self .attn_dropout_a =0.0 
        self .attn_dropout_v =0.0 
        self .relu_dropout =0.1 
        self .res_dropout =0.1 
        self .out_dropout =0.0 
        self .embed_dropout =0.1 
        self .attn_mask =False 

        self .partial_mode =self .lonly +self .aonly +self .vonly 
        if self .partial_mode ==0 :
            raise ValueError ("At least one modality must be enabled in --att/--modal.")

        combined_dim =2 *(
        (self .d_l if self .lonly else 0 )
        +(self .d_a if self .aonly else 0 )
        +(self .d_v if self .vonly else 0 )
        )

        output_dim =int (file_path ['hidden'][self .t ])


        self .proj_l =nn .Conv1d (self .orig_d_l ,self .d_l ,kernel_size =1 ,padding =0 ,bias =False )
        self .proj_a =nn .Conv1d (self .orig_d_a ,self .d_a ,kernel_size =1 ,padding =0 ,bias =False )
        self .proj_v =nn .Conv1d (self .orig_d_v ,self .d_v ,kernel_size =1 ,padding =0 ,bias =False )


        if self .lonly :
            self .trans_l_with_a =self .get_network (self_type ='la')
            self .trans_l_with_v =self .get_network (self_type ='lv')
        if self .aonly :
            self .trans_a_with_l =self .get_network (self_type ='al')
            self .trans_a_with_v =self .get_network (self_type ='av')
        if self .vonly :
            self .trans_v_with_l =self .get_network (self_type ='vl')
            self .trans_v_with_a =self .get_network (self_type ='va')



        self .trans_l_mem =self .get_network (self_type ='l_mem',layers =3 )
        self .trans_a_mem =self .get_network (self_type ='a_mem',layers =3 )
        self .trans_v_mem =self .get_network (self_type ='v_mem',layers =3 )


        self .proj1 =nn .Linear (combined_dim ,combined_dim )
        self .proj2 =nn .Linear (combined_dim ,combined_dim )
        self .out_layer =nn .Linear (combined_dim ,output_dim )

    def get_network (self ,self_type ='l',layers =-1 ):
        if self_type in ['l','al','vl']:
            embed_dim ,attn_dropout =self .d_l ,self .attn_dropout 
        elif self_type in ['a','la','va']:
            embed_dim ,attn_dropout =self .d_a ,self .attn_dropout_a 
        elif self_type in ['v','lv','av']:
            embed_dim ,attn_dropout =self .d_v ,self .attn_dropout_v 
        elif self_type =='l_mem':
            embed_dim ,attn_dropout =2 *self .d_l ,self .attn_dropout 
        elif self_type =='a_mem':
            embed_dim ,attn_dropout =2 *self .d_a ,self .attn_dropout 
        elif self_type =='v_mem':
            embed_dim ,attn_dropout =2 *self .d_v ,self .attn_dropout 
        else :
            raise ValueError ("Unknown network type")

        return TransformerEncoder (embed_dim =embed_dim ,
        num_heads =self .num_heads ,
        layers =max (self .layers ,layers ),
        attn_dropout =attn_dropout ,
        relu_dropout =self .relu_dropout ,
        res_dropout =self .res_dropout ,
        embed_dropout =self .embed_dropout ,
        attn_mask =self .attn_mask )

    def forward (self ,x_l ,x_a ,x_v ):
        """
        text, audio, and vision should have dimension [batch_size, seq_len, n_features]
        """
        att_out =None 
        x_l =F .dropout (x_l .transpose (1 ,2 ),p =self .embed_dropout ,training =self .training )
        x_a =x_a .transpose (1 ,2 )
        x_v =x_v .transpose (1 ,2 )


        proj_x_l =x_l if self .orig_d_l ==self .d_l else self .proj_l (x_l )
        proj_x_a =x_a if self .orig_d_a ==self .d_a else self .proj_a (x_a )
        proj_x_v =x_v if self .orig_d_v ==self .d_v else self .proj_v (x_v )
        proj_x_a =proj_x_a .permute (2 ,0 ,1 )
        proj_x_v =proj_x_v .permute (2 ,0 ,1 )
        proj_x_l =proj_x_l .permute (2 ,0 ,1 )

        reps =[]

        if self .lonly :

            h_l_with_al ,att_with_al =self .trans_l_with_a (proj_x_l ,proj_x_a ,proj_x_a )
            h_l_with_vl ,att_with_vl =self .trans_l_with_v (proj_x_l ,proj_x_v ,proj_x_v )
            att_out =att_with_vl 
            h_ls =torch .cat ([h_l_with_al ,h_l_with_vl ],dim =2 )
            h_ls ,att_ls =self .trans_l_mem (h_ls )
            if type (h_ls )==tuple :
                h_ls =h_ls [0 ]
            last_h_l =h_ls [-1 ]
            reps .append (last_h_l )

        if self .aonly :

            h_a_with_ls ,att_with_ls =self .trans_a_with_l (proj_x_a ,proj_x_l ,proj_x_l )
            h_a_with_vs ,att_with_vs =self .trans_a_with_v (proj_x_a ,proj_x_v ,proj_x_v )
            h_as =torch .cat ([h_a_with_ls ,h_a_with_vs ],dim =2 )
            h_as ,att_as =self .trans_a_mem (h_as )
            if type (h_as )==tuple :
                h_as =h_as [0 ]
            last_h_a =h_as [-1 ]
            reps .append (last_h_a )

        if self .vonly :

            h_v_with_ls ,att_with_ls =self .trans_v_with_l (proj_x_v ,proj_x_l ,proj_x_l )
            h_v_with_as ,att_with_as =self .trans_v_with_a (proj_x_v ,proj_x_a ,proj_x_a )
            h_vs =torch .cat ([h_v_with_ls ,h_v_with_as ],dim =2 )
            h_vs ,att_vs =self .trans_v_mem (h_vs )
            if type (h_vs )==tuple :
                h_vs =h_vs [0 ]
            last_h_v =h_vs [-1 ]
            reps .append (last_h_v )


        if len (reps )==1 :
            last_hs =reps [0 ]
        else :
            last_hs =torch .cat (reps ,dim =1 )


        last_hs_proj =self .proj2 (F .dropout (F .relu (self .proj1 (last_hs )),p =self .out_dropout ,training =self .training ))
        last_hs_proj +=last_hs 

        output =self .out_layer (last_hs_proj )


        if att_out is None :
            att_out =torch .zeros (1 ,device =output .device )
        return output ,last_hs_proj ,att_out 



