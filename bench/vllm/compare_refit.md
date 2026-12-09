# Sim (refitted cost model) vs Trainium2

The simulator re-run with `common/costmodel.py`, which is fitted to these same hardware runs
(`bench/scripts/fit_cost.py`), so the step times here are in-sample. Scheduler-level columns
(padding, max running, peak KV) do not depend on the cost model. `compare.md` is the same table
against the original, unfitted cost model.

| scenario / variant | metric | sim | hw | hw/sim |
|---|---|---|---|---|
| bucket_padding__0 default buckets [8192] | output_tok_per_s | 302 | 307 | 1.01 |
| bucket_padding__0 default buckets [8192] | ttft_p50_ms | 2.27e+04 | 2.23e+04 | 0.98 |
| bucket_padding__0 default buckets [8192] | ttft_p99_ms | 5e+04 | 4.92e+04 | 0.98 |
| bucket_padding__0 default buckets [8192] | itl_p50_ms | 45.6 | 45.4 | 0.99 |
| bucket_padding__0 default buckets [8192] | itl_p99_ms | 103 | 102 | 0.99 |
| bucket_padding__0 default buckets [8192] | max_token_gap_max_ms | 177 | 143 | 0.81 |
| bucket_padding__0 default buckets [8192] | longest_decode_stall_ms | 131 | 97.7 | 0.75 |
| bucket_padding__0 default buckets [8192] | prefill_padding_waste | 0.951 | 0.951 | 1.00 |
| bucket_padding__0 default buckets [8192] | max_running | 16 | 16 | 1.00 |
| bucket_padding__0 default buckets [8192] | peak_kv_util | 0.0226 | 0.0226 | 1.00 |
| bucket_padding__0 | buckets | [8192] | [8192] | |
| bucket_padding__1 explicit buckets 256..8192 | output_tok_per_s | 302 | 307 | 1.01 |
| bucket_padding__1 explicit buckets 256..8192 | ttft_p50_ms | 2.27e+04 | 2.23e+04 | 0.98 |
| bucket_padding__1 explicit buckets 256..8192 | ttft_p99_ms | 5e+04 | 4.92e+04 | 0.98 |
| bucket_padding__1 explicit buckets 256..8192 | itl_p50_ms | 45.6 | 45.4 | 0.99 |
| bucket_padding__1 explicit buckets 256..8192 | itl_p99_ms | 103 | 102 | 0.99 |
| bucket_padding__1 explicit buckets 256..8192 | max_token_gap_max_ms | 177 | 143 | 0.81 |
| bucket_padding__1 explicit buckets 256..8192 | longest_decode_stall_ms | 131 | 97.4 | 0.74 |
| bucket_padding__1 explicit buckets 256..8192 | prefill_padding_waste | 0.302 | 0.302 | 1.00 |
| bucket_padding__1 explicit buckets 256..8192 | max_running | 16 | 16 | 1.00 |
| bucket_padding__1 explicit buckets 256..8192 | peak_kv_util | 0.0226 | 0.0226 | 1.00 |
| bucket_padding__1 | buckets | [256, 512, 1024, 2048, 4096, 8192] | [256, 512, 1024, 2048, 4096, 8192] | |
| bucket_padding__2 mnbt=2048 (default [2048]) | output_tok_per_s | 302 | 305 | 1.01 |
| bucket_padding__2 mnbt=2048 (default [2048]) | ttft_p50_ms | 2.27e+04 | 2.25e+04 | 0.99 |
| bucket_padding__2 mnbt=2048 (default [2048]) | ttft_p99_ms | 5e+04 | 4.95e+04 | 0.99 |
| bucket_padding__2 mnbt=2048 (default [2048]) | itl_p50_ms | 45.6 | 45.5 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | itl_p99_ms | 103 | 103 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | max_token_gap_max_ms | 177 | 144 | 0.82 |
| bucket_padding__2 mnbt=2048 (default [2048]) | longest_decode_stall_ms | 131 | 98 | 0.75 |
| bucket_padding__2 mnbt=2048 (default [2048]) | prefill_padding_waste | 0.805 | 0.805 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | max_running | 16 | 16 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | peak_kv_util | 0.0226 | 0.0226 | 1.00 |
| bucket_padding__2 | buckets | [2048] | [2048] | |
| burst__0 default (strict prefill priority) | output_tok_per_s | 628 | 620 | 0.99 |
| burst__0 default (strict prefill priority) | ttft_p50_ms | 1.6e+03 | 1.57e+03 | 0.98 |
| burst__0 default (strict prefill priority) | ttft_p99_ms | 8.68e+03 | 8.75e+03 | 1.01 |
| burst__0 default (strict prefill priority) | itl_p50_ms | 29.1 | 30.3 | 1.04 |
| burst__0 default (strict prefill priority) | itl_p99_ms | 180 | 157 | 0.87 |
| burst__0 default (strict prefill priority) | max_token_gap_max_ms | 1.96e+03 | 1.88e+03 | 0.96 |
| burst__0 default (strict prefill priority) | longest_decode_stall_ms | 1.93e+03 | 1.85e+03 | 0.96 |
| burst__0 default (strict prefill priority) | prefill_padding_waste | 0.566 | 0.566 | 1.00 |
| burst__0 default (strict prefill priority) | max_running | 32 | 32 | 1.00 |
| burst__0 default (strict prefill priority) | peak_kv_util | 0.148 | 0.148 | 1.00 |
| burst__0 | buckets | [2048] | [2048] | |
| burst__1 max_num_seqs=8 | output_tok_per_s | 375 | 379 | 1.01 |
| burst__1 max_num_seqs=8 | ttft_p50_ms | 1.07e+04 | 1.07e+04 | 1.00 |
| burst__1 max_num_seqs=8 | ttft_p99_ms | 2.03e+04 | 2e+04 | 0.99 |
| burst__1 max_num_seqs=8 | itl_p50_ms | 16.7 | 16.7 | 1.00 |
| burst__1 max_num_seqs=8 | itl_p99_ms | 85.3 | 72 | 0.84 |
| burst__1 max_num_seqs=8 | max_token_gap_max_ms | 531 | 525 | 0.99 |
| burst__1 max_num_seqs=8 | longest_decode_stall_ms | 514 | 503 | 0.98 |
| burst__1 max_num_seqs=8 | prefill_padding_waste | 0.566 | 0.566 | 1.00 |
| burst__1 max_num_seqs=8 | max_running | 8 | 8 | 1.00 |
| burst__1 max_num_seqs=8 | peak_kv_util | 0.045 | 0.045 | 1.00 |
| burst__1 | buckets | [2048] | [2048] | |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | output_tok_per_s | 254 | 258 | 1.02 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | ttft_p50_ms | 2.92e+04 | 2.85e+04 | 0.98 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | ttft_p99_ms | 6.92e+04 | 6.77e+04 | 0.98 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | itl_p50_ms | 45.6 | 45.6 | 1.00 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | itl_p99_ms | 116 | 106 | 0.91 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | max_token_gap_max_ms | 2.32e+03 | 2.15e+03 | 0.93 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | longest_decode_stall_ms | 2.27e+03 | 2.1e+03 | 0.92 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | prefill_padding_waste | 0.078 | 0.078 | 1.00 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | max_running | 16 | 16 | 1.00 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | peak_kv_util | 0.109 | 0.109 | 1.00 |
| long_prompt_chunking__0 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | output_tok_per_s | 263 | 264 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | ttft_p50_ms | 2.74e+04 | 2.74e+04 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | ttft_p99_ms | 6.51e+04 | 6.5e+04 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | itl_p50_ms | 45.6 | 45.7 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | itl_p99_ms | 116 | 103 | 0.88 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | max_token_gap_max_ms | 1.86e+03 | 1.73e+03 | 0.93 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | longest_decode_stall_ms | 1.82e+03 | 1.68e+03 | 0.92 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | prefill_padding_waste | 0.0831 | 0.0831 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | max_running | 16 | 16 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | peak_kv_util | 0.109 | 0.109 | 1.00 |
| long_prompt_chunking__1 | buckets | [256, 512, 1024, 2048, 4096, 8192] | [256, 512, 1024, 2048, 4096, 8192] | |
| max_model_len_admission__0 max_model_len=8k (cap 16) | output_tok_per_s | 573 | 559 | 0.98 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | ttft_p50_ms | 1.61e+04 | 1.67e+04 | 1.04 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | ttft_p99_ms | 3.66e+04 | 3.83e+04 | 1.05 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | itl_p50_ms | 20.8 | 21.7 | 1.04 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | itl_p99_ms | 129 | 121 | 0.94 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | max_token_gap_max_ms | 295 | 187 | 0.63 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | longest_decode_stall_ms | 275 | 165 | 0.60 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | max_running | 16 | 16 | 1.00 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | peak_kv_util | 0.229 | 0.228 | 1.00 |
| max_model_len_admission__0 | buckets | [2048] | [2048] | |
| max_model_len_admission__1 max_model_len=32k (cap 4) | output_tok_per_s | 181 | 185 | 1.02 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | ttft_p50_ms | 9.43e+04 | 9.22e+04 | 0.98 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | ttft_p99_ms | 1.88e+05 | 1.84e+05 | 0.98 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | itl_p50_ms | 20.8 | 20.4 | 0.98 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | itl_p99_ms | 67.4 | 57.4 | 0.85 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | max_token_gap_max_ms | 223 | 184 | 0.83 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | longest_decode_stall_ms | 202 | 161 | 0.80 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | max_running | 4 | 4 | 1.00 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | peak_kv_util | 0.0728 | 0.0713 | 0.98 |
| max_model_len_admission__1 | buckets | [2048] | [2048] | |
| max_model_len_admission__2 max_model_len=4k (cap 32) | output_tok_per_s | 892 | 850 | 0.95 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | ttft_p50_ms | 4.11e+03 | 4.83e+03 | 1.18 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | ttft_p99_ms | 1.19e+04 | 1.36e+04 | 1.15 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | itl_p50_ms | 20.8 | 23.1 | 1.11 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | itl_p99_ms | 181 | 159 | 0.88 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | max_token_gap_max_ms | 573 | 580 | 1.01 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | longest_decode_stall_ms | 552 | 553 | 1.00 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | max_running | 32 | 32 | 1.00 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | peak_kv_util | 0.415 | 0.415 | 1.00 |
| max_model_len_admission__2 | buckets | [2048] | [2048] | |
| prefix_caching__0 no prefix cache | output_tok_per_s | 339 | 337 | 0.99 |
| prefix_caching__0 no prefix cache | ttft_p50_ms | 1.23e+04 | 1.26e+04 | 1.02 |
| prefix_caching__0 no prefix cache | ttft_p99_ms | 2.96e+04 | 2.99e+04 | 1.01 |
| prefix_caching__0 no prefix cache | itl_p50_ms | 29.1 | 28.9 | 0.99 |
| prefix_caching__0 no prefix cache | itl_p99_ms | 353 | 327 | 0.93 |
| prefix_caching__0 no prefix cache | max_token_gap_max_ms | 2.98e+03 | 3.23e+03 | 1.08 |
| prefix_caching__0 no prefix cache | longest_decode_stall_ms | 2.95e+03 | 3.18e+03 | 1.08 |
| prefix_caching__0 no prefix cache | prefill_padding_waste | 0.294 | 0.294 | 1.00 |
| prefix_caching__0 no prefix cache | max_running | 16 | 16 | 1.00 |
| prefix_caching__0 no prefix cache | peak_kv_util | 0.266 | 0.266 | 1.00 |
| prefix_caching__0 | buckets | [4096] | [4096] | |
| prefix_caching__1 prefix cache, default buckets [4096] | output_tok_per_s | 429 | 403 | 0.94 |
| prefix_caching__1 prefix cache, default buckets [4096] | ttft_p50_ms | 6.29e+03 | 8.07e+03 | 1.28 |
| prefix_caching__1 prefix cache, default buckets [4096] | ttft_p99_ms | 1.78e+04 | 2.08e+04 | 1.17 |
| prefix_caching__1 prefix cache, default buckets [4096] | itl_p50_ms | 29.1 | 29.1 | 1.00 |
| prefix_caching__1 prefix cache, default buckets [4096] | itl_p99_ms | 183 | 272 | 1.49 |
| prefix_caching__1 prefix cache, default buckets [4096] | max_token_gap_max_ms | 821 | 968 | 1.18 |
| prefix_caching__1 prefix cache, default buckets [4096] | longest_decode_stall_ms | 800 | 936 | 1.17 |
| prefix_caching__1 prefix cache, default buckets [4096] | prefill_padding_waste | 0.781 | 0.781 | 1.00 |
| prefix_caching__1 prefix cache, default buckets [4096] | max_running | 16 | 16 | 1.00 |
| prefix_caching__1 prefix cache, default buckets [4096] | peak_kv_util | 0.133 | 0.131 | 0.98 |
| prefix_caching__1 | buckets | [4096] | [4096] | |
| prefix_caching__2 prefix cache + buckets 256..4096 | output_tok_per_s | 429 | 401 | 0.93 |
| prefix_caching__2 prefix cache + buckets 256..4096 | ttft_p50_ms | 6.29e+03 | 8.19e+03 | 1.30 |
| prefix_caching__2 prefix cache + buckets 256..4096 | ttft_p99_ms | 1.78e+04 | 2.1e+04 | 1.18 |
| prefix_caching__2 prefix cache + buckets 256..4096 | itl_p50_ms | 29.1 | 29.1 | 1.00 |
| prefix_caching__2 prefix cache + buckets 256..4096 | itl_p99_ms | 183 | 273 | 1.49 |
| prefix_caching__2 prefix cache + buckets 256..4096 | max_token_gap_max_ms | 821 | 971 | 1.18 |
| prefix_caching__2 prefix cache + buckets 256..4096 | longest_decode_stall_ms | 800 | 942 | 1.18 |
| prefix_caching__2 prefix cache + buckets 256..4096 | prefill_padding_waste | 0.355 | 0.355 | 1.00 |
| prefix_caching__2 prefix cache + buckets 256..4096 | max_running | 16 | 16 | 1.00 |
| prefix_caching__2 prefix cache + buckets 256..4096 | peak_kv_util | 0.133 | 0.131 | 0.98 |
| prefix_caching__2 | buckets | [256, 512, 1024, 2048, 4096] | [256, 512, 1024, 2048, 4096] | |
| steady_4rps__0 max_num_seqs=8 | output_tok_per_s | 388 | 389 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | ttft_p50_ms | 1.92e+04 | 1.92e+04 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | ttft_p99_ms | 4.37e+04 | 4.37e+04 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | itl_p50_ms | 16.7 | 16.9 | 1.01 |
| steady_4rps__0 max_num_seqs=8 | itl_p99_ms | 110 | 113 | 1.03 |
| steady_4rps__0 max_num_seqs=8 | max_token_gap_max_ms | 303 | 271 | 0.90 |
| steady_4rps__0 max_num_seqs=8 | longest_decode_stall_ms | 287 | 255 | 0.89 |
| steady_4rps__0 max_num_seqs=8 | prefill_padding_waste | 0.203 | 0.203 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | max_running | 8 | 8 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | peak_kv_util | 0.0831 | 0.0831 | 1.00 |
| steady_4rps__0 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |
| steady_4rps__2 max_num_seqs=32 | output_tok_per_s | 601 | 589 | 0.98 |
| steady_4rps__2 max_num_seqs=32 | ttft_p50_ms | 1.86e+03 | 2.26e+03 | 1.22 |
| steady_4rps__2 max_num_seqs=32 | ttft_p99_ms | 8.74e+03 | 9.72e+03 | 1.11 |
| steady_4rps__2 max_num_seqs=32 | itl_p50_ms | 29.1 | 30.8 | 1.06 |
| steady_4rps__2 max_num_seqs=32 | itl_p99_ms | 224 | 225 | 1.01 |
| steady_4rps__2 max_num_seqs=32 | max_token_gap_max_ms | 411 | 653 | 1.59 |
| steady_4rps__2 max_num_seqs=32 | longest_decode_stall_ms | 382 | 616 | 1.61 |
| steady_4rps__2 max_num_seqs=32 | prefill_padding_waste | 0.203 | 0.203 | 1.00 |
| steady_4rps__2 max_num_seqs=32 | max_running | 32 | 32 | 1.00 |
| steady_4rps__2 max_num_seqs=32 | peak_kv_util | 0.257 | 0.258 | 1.00 |
| steady_4rps__2 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |

