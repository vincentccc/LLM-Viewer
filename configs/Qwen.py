
def get_num_attention_heads(model_params):
    return getattr(model_params, "num_attention_heads")

def get_hidden_size(model_params):
    return getattr(model_params, "hidden_size")

def get_num_key_value_heads(model_params):
    return getattr(model_params, "num_key_value_heads")

def get_norm_layers(model_params):
    return ["attn_norm", "mlp_norm"]

def get_num_hidden_layers(model_params):
    return getattr(model_params, "num_hidden_layers")

def get_intermediate_size(model_params):
    return getattr(model_params, "intermediate_size")

def get_vocab_size(model_params):
    return getattr(model_params, "vocab_size")

def post_process(model_params,args):
    hiddensize=get_hidden_size(model_params)
    vocab_size=get_vocab_size(model_params)
    layers=[]
    for stage in ["prefill", "decode"]:
        layers.append({
            'name': 'lm_head',
            'stage':stage,
            'OPs':args['batchsize']*hiddensize*vocab_size*1,
            'load_weight':hiddensize*vocab_size *args['w_byte'],
            'load_act':hiddensize*args['a_byte'],
            'store_act':vocab_size*args['a_byte'],
        })
    return layers

def get_linear_layers(model_params, tp_size: int):
    hidden_size=get_hidden_size(model_params)
    intermediate_size=get_intermediate_size(model_params)
    key_value_heads=get_num_key_value_heads(model_params)
    attention_heads=get_num_attention_heads(model_params)
    
    if tp_size > 1:
        assert hidden_size % tp_size == 0
        assert intermediate_size % tp_size == 0
        assert key_value_heads % tp_size == 0
    
    return {
        "q_proj":[hidden_size, hidden_size // tp_size],
        "k_proj":[hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "v_proj":[hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "out_proj":[hidden_size // tp_size, hidden_size],
        "gate_proj":[hidden_size, intermediate_size // tp_size],
        "up_proj":[hidden_size,intermediate_size // tp_size],
        "down_proj":[intermediate_size // tp_size, hidden_size],
    }

def get_vision_linear_layers(model_params, tp_size: int):
    hidden_size=get_hidden_size(model_params.vision_config)
    intermediate_size=get_intermediate_size(model_params.vision_config)
    key_value_heads=get_num_key_value_heads(model_params)
    attention_heads=get_num_attention_heads(model_params)
    
    if tp_size > 1:
        assert hidden_size % tp_size == 0
        assert intermediate_size % tp_size == 0
        assert key_value_heads % tp_size == 0
    
    return {
        "vision_q_proj":[hidden_size, hidden_size // tp_size],
        "vision_k_proj":[hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "vision_v_proj":[hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "vision_out_proj":[hidden_size // tp_size, hidden_size],
        "vision_gate_proj":[hidden_size, intermediate_size // tp_size],
        "vision_up_proj":[hidden_size,intermediate_size // tp_size],
        "vision_down_proj":[intermediate_size // tp_size, hidden_size],
    }

# name, input_names
transformer_layer_graph={
    "input":[],
    "attn_norm": ["input"],
    "q_proj":["attn_norm"],
    "k_proj":["attn_norm"],
    "v_proj":["attn_norm"],
    "qk_matmul":["q_proj","k_proj"],
    "softmax":["qk_matmul"],
    "sv_matmul":["softmax","v_proj"],
    "out_proj":["sv_matmul"],
    "attn_add":["input","out_proj"],
    "mlp_norm":["attn_add"],
    "gate_proj":["mlp_norm"],
    "up_proj":["mlp_norm"],
    "mlp_act":["up_proj","gate_proj"],
    "down_proj":["mlp_act"],
    "mlp_add":["attn_add","down_proj"],
    "output":["mlp_add"]
}

flashattention_transformer_layer_graph={
    "input":[],
    "attn_norm": ["input"],
    "q_proj":["attn_norm"],
    "k_proj":["attn_norm"],
    "v_proj":["attn_norm"],
    "fused_attention":["q_proj","k_proj","v_proj"],
    "out_proj":["fused_attention"],
    "attn_add":["input","out_proj"],
    "mlp_norm":["attn_add"],
    "gate_proj":["mlp_norm"],
    "up_proj":["mlp_norm"],
    "mlp_act":["up_proj","gate_proj"],
    "down_proj":["mlp_act"],
    "mlp_add":["attn_add","down_proj"],
    "output":["mlp_add"]
}

vision_patch_embeding_graph={
    "input": [],
    "conv3d": ["input"],
}

vision_transformer_layer_graph={
    "input": [],
    "attn_norm": ["input"],
    "q_proj":["attn_norm"],
    "k_proj":["attn_norm"],
    "v_proj":["attn_norm"],
    "fused_attention_with_document_mask":["q_proj","k_proj","v_proj"],
    "out_proj":["fused_attention"],
    "attn_add":["input","out_proj"],
    "mlp_norm":["attn_add"],
    "gate_proj":["mlp_norm"],
    "up_proj":["mlp_norm"],
    "mlp_act":["up_proj","gate_proj"],
    "down_proj":["mlp_act"],
    "mlp_add":["attn_add","down_proj"],
    "output":["mlp_add"]
}

vision_merger_graph={
    "input": [],
    "norm": ["input"],
    "merge_reshape":["norm"],
    "linear":["merge_reshape"],
    "gelu":["linear"],
    "down_proj":["gelu"],
    "output":["down_proj"]
}



# vision patch embeding
#gt * gh * gw, c, t, pz, pz
"conv3d" # kernel size = (t, pz, pz) oc= embedding dim 

# vision block layers
#ATTN
# qkv  s, 16,80
# mrope 
# document mask attn window size 64
# MLP
# gate_proj, up_proj, down_proj
# output
 
# vision merger
#merge hidden = 4 * hidden
#reshape 
# RMSNorm
# Linear hd hd
# gelu
# Linear dim hd
#out = (s / 4, 2048)