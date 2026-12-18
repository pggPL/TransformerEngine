<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Public argument inventory

Run `python3 tests/lean/public_arguments.py` from the repository root.
It reads the Python AST without loading PyTorch. The same guard runs before
the correctness suites. Changes to parameter names, order, defaults, binding
or inherited signatures require review. The inventory excludes annotations,
decorators, `self`, `cls` and the autograd context.

- `+` indicates a modeled operand or control. At least one profile uses it
  in an extracted decision, expression, shape, state transition or contract.
  This can be as narrow as an admission check.
- `!` indicates a fixed setting, including omitted arguments left at their
  defaults. The default printed here is the public signature's default.
  A test may hold a different value fixed.
- `?` indicates an external choice, opaque callback or unmodeled path.
  An omitted optional argument does not exercise its nonempty case.

These are reviewed classifications. The guard checks signature drift and
requires a classification for each new argument. See the [proof matrix](CORRECTNESS.md)
for what the tests actually conclude. For example, TP setup in a constructor
does not by itself establish the all-rank arithmetic. Methods shared by
several classes use the union of their profiles. A class name without a
method denotes its constructor.

## Modules

| Public entry | Arguments in Python order |
| --- | --- |
| `Linear` | `+in_features, +out_features, +sequence_parallel=False, +fuse_wgrad_accumulation=False, +tp_group=None, +tp_size=1, ?get_rng_state_tracker=None, ?rng_tracker_name=None, ?init_method=None, +bias=True, +return_bias=False, !params_dtype=None, +parallel_mode=None, !parameters_split=None, ?device=te_device_type(), +ub_overlap_ag=False, +ub_overlap_rs=False, +ub_overlap_rs_dgrad=False, +ub_bulk_dgrad=False, +ub_bulk_wgrad=False, +ub_name=None, +delay_wgrad_compute=False, +symmetric_ar_type=None, +save_original_input=False, ?name=None, +return_input=False` |
| `Linear.forward` | `+inp, +is_first_microbatch=None, +fp8_output=False, +fp8_grad=False` |
| `LayerNorm` | `+normalized_shape=None, +eps=1e-05, +sequence_parallel=None, +params_dtype=None, +zero_centered_gamma=False, +hidden_size=None, +**kwargs` |
| `RMSNorm` | `+normalized_shape=None, +eps=1e-05, +sequence_parallel=None, +params_dtype=None, +zero_centered_gamma=False, +hidden_size=None, +**kwargs` |
| `LayerNormLinear` | `+in_features, +out_features, +eps=1e-05, +sequence_parallel=False, +fuse_wgrad_accumulation=False, +tp_group=None, !tp_size=1, ?get_rng_state_tracker=None, ?init_method=None, +bias=True, +normalization='LayerNorm', +return_bias=False, +params_dtype=None, +parallel_mode=None, +return_layernorm_output=False, +return_layernorm_output_gathered=False, +parameters_split=None, +zero_centered_gamma=False, ?device=te_device_type(), +ub_overlap_ag=False, +ub_overlap_rs=False, +ub_overlap_rs_dgrad=False, +ub_bulk_wgrad=False, +ub_bulk_dgrad=False, +ub_name=None, +delay_wgrad_compute=False, !symmetric_ar_type=None, ?name=None, +return_input=False` |
| `LayerNormLinear.forward` | `+inp, +is_first_microbatch=None, +fp8_output=False, +fp8_grad=False` |
| `LayerNormMLP` | `+hidden_size, +ffn_hidden_size, +eps=1e-05, +sequence_parallel=False, +return_bias=False, ?get_rng_state_tracker=None, +tp_group=None, +tp_size=1, ?init_method=None, +bias=True, +normalization='LayerNorm', +activation='gelu', ?activation_params=None, ?output_layer_init_method=None, +fuse_wgrad_accumulation=False, +params_dtype=None, +return_layernorm_output=False, +return_layernorm_output_gathered=False, ?seq_length=None, ?micro_batch_size=None, +set_parallel_mode=False, +zero_centered_gamma=False, ?device=te_device_type(), +ub_overlap_ag=False, ?name=None, +ub_overlap_rs=False, +ub_overlap_rs_dgrad=False, +ub_bulk_dgrad=False, +ub_bulk_wgrad=False, +delay_wgrad_compute=False, !symmetric_ar_type=None, +checkpoint=False` |
| `LayerNormMLP.forward` | `+inp, +is_first_microbatch=None` |
| `GroupedLinear` | `+num_gemms, +in_features, +out_features, +sequence_parallel=False, +fuse_wgrad_accumulation=False, !tp_group=None, +tp_size=1, ?get_rng_state_tracker=None, ?rng_tracker_name=None, ?init_method=None, +bias=True, +return_bias=False, !params_dtype=None, +parallel_mode=None, ?device=te_device_type(), +ub_overlap_rs=False, +ub_overlap_ag=False, !ub_name=None, +delay_wgrad_compute=False, +save_original_input=False, +single_grouped_weight=False, +single_grouped_bias=False, ?name=None, +use_grouped_tensor=None` |
| `GroupedLinear.forward` | `+inp, +m_splits, +is_first_microbatch=None, +out=None, +dgrad_out=None` |
| `Fp8Padding` | `+num_gemms, +align_size=None` |
| `Fp8Padding.forward` | `+inp, +m_splits` |
| `Fp8Unpadding` | `+num_gemms, +align_size=None` |
| `Fp8Unpadding.forward` | `+inp, +m_splits` |
| `RotaryPositionEmbedding` | `+dim, +rotary_percent=1.0, +seq_len_interpolation_factor=None, +pretrained_max_position_embeddings=None, +rotary_base=10000.0, +interleaved=False` |
| `RotaryPositionEmbedding.forward` | `+max_seq_len, +offset=0` |
| `FusedMLAQUpProjFunction.forward` | `+x, +gamma, +w_q, +cos, +sin, +wgrad_store, +fuse_wgrad_accumulation, +nh, +q_head_dim, +qk_head_dim, +qk_pos_emb_head_dim, +s, +b, +tp_group, +sequence_parallel, !eps, +normalization, +zero_centered_gamma` |
| `FusedMLAQUpProjFunction.backward` | `+dq` |
| `FusedMLAQUpProjRopeQuant.run` | `+x, +w, +cos, +sin, +s, +b` |
| `FusedMLAQUpProjRopeQuant.backward_linear` | `+grad_output, +x_saved, +w_q, !act_dtype, +wgrad_store, +fuse_wgrad_accumulation, +tp_group, +sequence_parallel` |
| `FusedMLAQUpProjRopeQuant.wrap_mxfp8` | `+fp8_row, +scales_row, +fp8_col, +scales_col, +s, +b, +nh, +d` |
| `DotProductAttention` | `+num_attention_heads, +kv_channels, +num_gqa_groups=None, +attention_dropout=0.0, +qkv_format='sbhd', +attn_mask_type='causal', +window_size=None, +bottom_right_diagonal=None, +softcap=0.0, +sequence_parallel=False, +tp_size=1, +get_rng_state_tracker=None, +tp_group=None, +layer_number=None, +attention_type='self', +cp_group=None, +cp_global_ranks=None, +cp_stream=None, +cp_comm_type='p2p', +softmax_scale=None, +softmax_type='vanilla', +return_max_logit=False, ?name=None` |
| `DotProductAttention.forward` | `+query_layer=None, +key_layer=None, +value_layer=None, +attention_mask=None, +qkv_format=None, +cu_seqlens_q=None, +cu_seqlens_kv=None, !cu_seqlens_q_padded=None, !cu_seqlens_kv_padded=None, +max_seqlen_q=None, +max_seqlen_kv=None, +attn_mask_type=None, +window_size=None, +bottom_right_diagonal=None, +softcap=None, +checkpoint_core_attention=False, +core_attention_bias_type='no_bias', +core_attention_bias=None, ?alibi_slopes=None, !fast_zero_fill=True, +inference_params=None, !pad_between_seqs=None, !fp8_output=False, !bf16_backward=False, +num_splits=1, +score_mod=None, ?score_mod_bprop=None, ?score_mod_tensors=None, ?score_mod_bprop_tensors=None, +qkv_layer=None, +kv_layer=None, +qkv_interleave_dim=-3, +thd_attention_policies=None, ?thd_attention_policy_dispatch='auto'` |
| `MultiheadAttention` | `+hidden_size, +num_attention_heads, +kv_channels=None, !attention_dropout=0.1, !layernorm_epsilon=1e-05, ?init_method=None, ?output_layer_init_method=None, +layer_number=None, +attn_mask_type='causal', !window_size=None, !bottom_right_diagonal=None, !softcap=0.0, +tp_group=None, +tp_size=1, +num_gqa_groups=None, +fuse_wgrad_accumulation=False, ?get_rng_state_tracker=None, +sequence_parallel=False, +params_dtype=None, +return_bias=False, +return_layernorm_output=False, +input_layernorm=False, +attention_type='self', +set_parallel_mode=False, +fuse_qkv_params=False, +zero_centered_gamma=False, +qkv_weight_interleaved=True, +rotary_pos_interleaved=False, +ub_overlap_ag=False, +ub_overlap_rs=False, +ub_overlap_rs_dgrad=False, +ub_bulk_dgrad=False, +ub_bulk_wgrad=False, +bias=True, +normalization='LayerNorm', +device=te_device_type(), +qkv_format='sbhd', +name=None, +qk_norm_type=None, !qk_norm_eps=1e-06, +qk_norm_before_rope=False, ?seq_length=None, ?micro_batch_size=None, !softmax_type='vanilla'` |
| `MultiheadAttention.forward` | `+hidden_states, +attention_mask=None, +encoder_output=None, +attn_mask_type=None, !window_size=None, !bottom_right_diagonal=None, +is_first_microbatch=None, +checkpoint_core_attention=False, +inference_params=None, +rotary_pos_emb=None, +core_attention_bias_type='no_bias', !core_attention_bias=None, ?alibi_slopes=None, +cu_seqlens_q=None, +cu_seqlens_kv=None, +cu_seqlens_q_padded=None, +cu_seqlens_kv_padded=None, !max_seqlen_q=None, !max_seqlen_kv=None, !fast_zero_fill=True, +pad_between_seqs=None, +thd_attention_policies=None, ?thd_attention_policy_dispatch='auto', !softcap=None` |
| `GatedDeltaNetAttention` | `+num_attention_heads, +kv_channels, +qkv_format='sbhd', +tp_size=1, +tp_group=None, ?layer_number=None, +scale=None, *, +cp_group=None` |
| `GatedDeltaNetAttention.forward` | `+query_layer, +key_layer, +value_layer, +g=None, +beta=None, *, +qkv_format=None, +cu_seqlens=None, +checkpoint_core_attention=False, +initial_state=None, +output_final_state=False, +use_qk_l2norm_in_kernel=False` |
| `GatedDeltaNet2Attention` | `+num_attention_heads, +kv_channels, +qkv_format='sbhd', +tp_size=1, +tp_group=None, ?layer_number=None, +scale=None` |
| `GatedDeltaNet2Attention.forward` | `+query_layer, +key_layer, +value_layer, +g=None, +beta=None, +w=None, *, +qkv_format=None, +cu_seqlens=None, +checkpoint_core_attention=False, +initial_state=None, +output_final_state=False, +use_qk_l2norm_in_kernel=False, +use_beta_sigmoid_in_kernel=False, +allow_neg_eigval=False, +beta_guard=False` |
| `GatedDeltaProductAttention` | `+num_attention_heads, +kv_channels, +num_householder=1, +qkv_format='sbhd', +tp_size=1, +tp_group=None, ?layer_number=None, +scale=None` |
| `GatedDeltaProductAttention.forward` | `+query_layer, +key_layer, +value_layer, +g=None, +beta=None, *, +qkv_format=None, +cu_seqlens=None, +checkpoint_core_attention=False, +initial_state=None, +output_final_state=False, +use_qk_l2norm_in_kernel=False, +use_beta_sigmoid_in_kernel=False, +allow_neg_eigval=False, +safe_gate=False, +gate_domain='log', +a_log=None, +dt_bias=None` |
| `KimiDeltaAttention` | `+num_attention_heads, +kv_channels, +qkv_format='sbhd', +tp_size=1, +tp_group=None, ?layer_number=None, +scale=None` |
| `KimiDeltaAttention.forward` | `+query_layer, +key_layer, +value_layer, +g=None, +beta=None, *, +qkv_format=None, +cu_seqlens=None, +checkpoint_core_attention=False, +initial_state=None, +output_final_state=False, +use_qk_l2norm_in_kernel=False, +use_beta_sigmoid_in_kernel=False, +allow_neg_eigval=False, +safe_gate=False, +gate_lower_bound=None, +gate_domain='log', +a_log=None, +dt_bias=None` |
| `DSv4Attention` | `+hidden_size, +q_lora_rank, *, +layer_type, +head_dim, +rope_head_dim, +sliding_window, +compression_ratio, +o_groups, +o_lora_rank, +index_n_heads=64, +index_topk=512, +rope_theta=160000.0, +rope=None, +rms_norm_eps=1e-06, +max_seqlen=None, +device='cuda', +params_dtype=torch.float32, +qkv_format='sbhd'` |
| `DSv4Attention.forward` | `+hidden_states, *, +cu_seqlens_q=None, +max_seqlen_q=None, +return_indexer_context=False` |
| `Compressor` | `+hidden_size, +width, +ratio, +overlap, +eps, +device, +params_dtype, *, +weight_width=0` |
| `Compressor.forward` | `+hidden_states, +cu_seqlens, +cu_seqlens_comp, *, +total_comp` |
| `Indexer` | `+hidden_size, +q_lora_rank, +head_dim, +n_heads, +top_k, +ratio, +eps, +device, +params_dtype` |
| `Indexer.forward` | `+hidden_states, +q_residual, +cu, +cu_comp, +token_rope, +compressed_rope, *, +total_comp, +max_seqlen, +return_context=False` |
| `TransformerLayer` | `!hidden_size, !ffn_hidden_size, !num_attention_heads, !num_gqa_groups=None, !layernorm_epsilon=1e-05, +hidden_dropout=0.1, !attention_dropout=0.1, ?init_method=None, ?output_layer_init_method=None, ?layer_number=None, !kv_channels=None, !self_attn_mask_type='causal', !window_size=None, !bottom_right_diagonal=None, !softcap=0.0, !enc_dec_attn_mask_type='no_mask', !enc_dec_bottom_right_diagonal=None, !enc_dec_window_size=None, +tp_group=None, +tp_size=1, !params_dtype=None, ?get_rng_state_tracker=None, +fuse_wgrad_accumulation=False, +seq_length=None, ?micro_batch_size=None, +sequence_parallel=False, +apply_residual_connection_post_layernorm=False, +output_layernorm=False, +parallel_attention_mlp=False, +layer_type='encoder', +drop_path_rate=0.0, +set_parallel_mode=False, +fuse_qkv_params=False, !rotary_pos_interleaved=False, +zero_centered_gamma=False, +qkv_weight_interleaved=True, +ub_tp_comm_overlap=False, +ub_overlap_ag=True, +ub_overlap_rs=True, +ub_overlap_rs_dgrad=False, +ub_bulk_dgrad=True, +ub_bulk_wgrad=True, +bias=True, +activation='gelu', ?activation_params=None, +normalization='LayerNorm', ?device=te_device_type(), !attn_input_format='sbhd', ?name=None, !qk_norm_type=None, !qk_norm_eps=1e-06, !qk_norm_before_rope=False, !softmax_type='vanilla'` |
| `TransformerLayer.forward` | `+hidden_states, +attention_mask=None, +self_attn_mask_type=None, !window_size=None, !bottom_right_diagonal=None, +encoder_output=None, +enc_dec_attn_mask=None, +enc_dec_attn_mask_type=None, !enc_dec_window_size=None, !enc_dec_bottom_right_diagonal=None, +is_first_microbatch=None, +checkpoint_core_attention=False, ?inference_params=None, !rotary_pos_emb=None, !core_attention_bias_type='no_bias', !core_attention_bias=None, ?alibi_slopes=None, !cu_seqlens_q=None, !cu_seqlens_kv=None, !cu_seqlens_q_padded=None, !cu_seqlens_kv_padded=None, !max_seqlen_q=None, !max_seqlen_kv=None, !fast_zero_fill=True, !pad_between_seqs=None, !thd_attention_policies=None, ?thd_attention_policy_dispatch='auto', !softcap=None` |

## Fusible operations

| Public entry | Arguments in Python order |
| --- | --- |
| `ops.BasicOperation.forward` | `+input, +*extra_inputs, +**kwargs` |
| `ops._ActivationOperation` | `*, +cache_quantized_input=False` |
| `ops._ScaledUnary` | `*, +activation_recompute_in_mlp=False` |
| `ops.ScaledTanhSReLU` | `*, +tanh_clamp_scale, +activation_recompute_in_mlp=False` |
| `ops.BasicOperation` | `()` |
| `ops.ClampedSwiGLU` | `*, +limit=7.0, +alpha=1.702, +glu_linear_offset=1.0, +cache_quantized_input=False, +glu_interleave_size=None` |
| `ops.ScaledClampedQGeGLU` | `+glu_interleave_size=None, *, +activation_recompute_in_mlp=False, +limit=7.0, +alpha=1.702, +glu_linear_offset=1.0` |
| `ops.ScaledSiTUGLU` | `+glu_interleave_size=None, *, +activation_recompute_in_mlp=False, +beta1=4.0, +beta2=25.0` |
| `ops._ScaledGLU` | `+glu_interleave_size=None, *, +activation_recompute_in_mlp=False` |
| `ops.SiTUGLU` | `*, +beta1=4.0, +beta2=25.0, +cache_quantized_input=False, +glu_interleave_size=None` |
| `ops.SwiGLU` | `*, +cache_quantized_input=False, +glu_interleave_size=None` |
| `ops.LayerNorm` | `+normalized_shape, *, +eps=1e-05, +device=None, +dtype=None, +zero_centered_gamma=False, +sm_margin=0` |
| `ops.RMSNorm` | `+normalized_shape, *, +eps=1e-05, +device=None, +dtype=None, +zero_centered_gamma=False, +sm_margin=0` |
| `ops.L2Normalization` | `*, +eps=1e-06, +seq_length=None, +micro_batch_size=None` |
| `ops.Quantize` | `+forward=True, +backward=False` |
| `ops.AllGather` | `+process_group=None` |
| `ops.AllReduce` | `+process_group=None, +reduce_in_backward=True` |
| `ops.ReduceScatter` | `+process_group=None` |
| `ops.Sequential` | `+*args` |
| `ops.Sequential.forward` | `+input, +*extra_inputs, +op_kwargs=None` |
| `ops.AddExtraInput` | `*, +in_place=False` |
| `ops.MakeExtraOutput` | `*, +in_place=False` |
| `ops.Reshape` | `+shape` |
| `ops.BasicLinear` | `+in_features, +out_features, *, +device=None, +dtype=None, +tensor_parallel_mode=None, +tensor_parallel_group=None, +sequence_parallel=False, +rng_state_tracker_function=None, +accumulate_into_main_grad=False, +userbuffers_options=None` |
| `ops.Linear` | `+in_features, +out_features, *, +bias=True, +device=None, +dtype=None, +tensor_parallel_mode=None, +tensor_parallel_group=None, +sequence_parallel=False, +rng_state_tracker_function=None, +accumulate_into_main_grad=False` |
| `ops.FusedOperation.forward` | `+input, +*extra_inputs, +basic_op_kwargs=None` |
| `ops.BatchedLinear` | `+batch_size, +in_features, +out_features, *, +input_batch_dim=0, +bias=True, ?device=None, +dtype=None, ?rng_state_tracker_function=None, +accumulate_into_main_grad=False, +save_original_input=False, ?init_method=None, ?name=None` |
| `ops.GroupedLinear` | `+num_groups, +in_features, +out_features, *, +bias=True, ?device=None, +dtype=None, ?rng_state_tracker_function=None, +accumulate_into_main_grad=False, +single_grouped_weight=False, +single_grouped_bias=False, +delay_wgrad_compute=False, +scale_bias=False, +split_alignment=None` |
| `ops.Bias` | `+size, *, +device=None, +dtype=None, +tensor_parallel=False, +tensor_parallel_group=None` |
| `ops.ConstantScale` | `+scale` |
| `ops.Dropout` | `+p` |
| `ops.MoeDispatch` | `+config, +buffer=None` |
| `ops.MoeCombine` | `+config, +buffer=None` |

## Inherited methods

- `ops.BasicOperation.forward` LayerNorm RMSNorm ops.AddExtraInput ops.AllGather ops.AllReduce ops.BasicLinear ops.BatchedLinear ops.Bias ops.ClampedSwiGLU ops.ConstantScale ops.Dropout ops.GEGLU ops.GELU ops.GLU ops.GroupedLinear ops.Identity ops.L2Normalization ops.LayerNorm ops.MakeExtraOutput ops.MoeCombine ops.MoeDispatch ops.QGEGLU ops.QGELU ops.Quantize ops.RMSNorm ops.ReGLU ops.ReLU ops.ReduceScatter ops.Reshape ops.SReGLU ops.SReLU ops.ScaledClampedQGeGLU ops.ScaledSReLU ops.ScaledSiTUGLU ops.ScaledSwiGLU ops.ScaledTanhSReLU ops.SiLU ops.SiLUGate ops.SiTUGLU ops.SwiGLU
- `ops._ActivationOperation` ops.GEGLU ops.GELU ops.GLU ops.QGEGLU ops.QGELU ops.ReGLU ops.ReLU ops.SReGLU ops.SReLU ops.SiLU
- `ops._ScaledUnary` ops.ScaledSReLU
- `ops.BasicOperation` ops.Identity ops.SiLUGate
- `ops._ScaledGLU` ops.ScaledSwiGLU
- `ops.FusedOperation.forward` ops.Linear
