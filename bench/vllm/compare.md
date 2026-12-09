| scenario / variant | metric | sim | hw | hw/sim |
|---|---|---|---|---|
| bucket_padding__0 default buckets [8192] | output_tok_per_s | 340 | 307 | 0.90 |
| bucket_padding__0 default buckets [8192] | ttft_p50_ms | 2.41e+04 | 2.23e+04 | 0.93 |
| bucket_padding__0 default buckets [8192] | ttft_p99_ms | 4.9e+04 | 4.92e+04 | 1.00 |
| bucket_padding__0 default buckets [8192] | itl_p50_ms | 7.4 | 45.4 | 6.14 |
| bucket_padding__0 default buckets [8192] | itl_p99_ms | 504 | 102 | 0.20 |
| bucket_padding__0 default buckets [8192] | max_token_gap_max_ms | 7.46e+03 | 143 | 0.02 |
| bucket_padding__0 default buckets [8192] | longest_decode_stall_ms | 7.45e+03 | 97.7 | 0.01 |
| bucket_padding__0 default buckets [8192] | prefill_padding_waste | 0.951 | 0.951 | 1.00 |
| bucket_padding__0 default buckets [8192] | max_running | 16 | 16 | 1.00 |
| bucket_padding__0 default buckets [8192] | peak_kv_util | 0.0226 | 0.0226 | 1.00 |
| bucket_padding__0 | buckets | [8192] | [8192] | |
| bucket_padding__1 explicit buckets 256..8192 | output_tok_per_s | 1.1e+03 | 307 | 0.28 |
| bucket_padding__1 explicit buckets 256..8192 | ttft_p50_ms | 34.7 | 2.23e+04 | 642.67 |
| bucket_padding__1 explicit buckets 256..8192 | ttft_p99_ms | 457 | 4.92e+04 | 107.72 |
| bucket_padding__1 explicit buckets 256..8192 | itl_p50_ms | 7.3 | 45.4 | 6.22 |
| bucket_padding__1 explicit buckets 256..8192 | itl_p99_ms | 64.4 | 102 | 1.59 |
| bucket_padding__1 explicit buckets 256..8192 | max_token_gap_max_ms | 122 | 143 | 1.18 |
| bucket_padding__1 explicit buckets 256..8192 | longest_decode_stall_ms | 114 | 97.4 | 0.85 |
| bucket_padding__1 explicit buckets 256..8192 | prefill_padding_waste | 0.302 | 0.302 | 1.00 |
| bucket_padding__1 explicit buckets 256..8192 | max_running | 16 | 16 | 1.00 |
| bucket_padding__1 explicit buckets 256..8192 | peak_kv_util | 0.0227 | 0.0226 | 1.00 |
| bucket_padding__1 | buckets | [256, 512, 1024, 2048, 4096, 8192] | [256, 512, 1024, 2048, 4096, 8192] | |
| bucket_padding__2 mnbt=2048 (default [2048]) | output_tok_per_s | 868 | 305 | 0.35 |
| bucket_padding__2 mnbt=2048 (default [2048]) | ttft_p50_ms | 2.28e+03 | 2.25e+04 | 9.87 |
| bucket_padding__2 mnbt=2048 (default [2048]) | ttft_p99_ms | 5.57e+03 | 4.95e+04 | 8.88 |
| bucket_padding__2 mnbt=2048 (default [2048]) | itl_p50_ms | 7.4 | 45.5 | 6.15 |
| bucket_padding__2 mnbt=2048 (default [2048]) | itl_p99_ms | 122 | 103 | 0.85 |
| bucket_padding__2 mnbt=2048 (default [2048]) | max_token_gap_max_ms | 579 | 144 | 0.25 |
| bucket_padding__2 mnbt=2048 (default [2048]) | longest_decode_stall_ms | 572 | 98 | 0.17 |
| bucket_padding__2 mnbt=2048 (default [2048]) | prefill_padding_waste | 0.805 | 0.805 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | max_running | 16 | 16 | 1.00 |
| bucket_padding__2 mnbt=2048 (default [2048]) | peak_kv_util | 0.0227 | 0.0226 | 1.00 |
| bucket_padding__2 | buckets | [2048] | [2048] | |
| burst__0 default (strict prefill priority) | output_tok_per_s | 975 | 620 | 0.64 |
| burst__0 default (strict prefill priority) | ttft_p50_ms | 2.8e+03 | 1.57e+03 | 0.56 |
| burst__0 default (strict prefill priority) | ttft_p99_ms | 7.25e+03 | 8.75e+03 | 1.21 |
| burst__0 default (strict prefill priority) | itl_p50_ms | 8.35 | 30.3 | 3.63 |
| burst__0 default (strict prefill priority) | itl_p99_ms | 237 | 157 | 0.66 |
| burst__0 default (strict prefill priority) | max_token_gap_max_ms | 3.55e+03 | 1.88e+03 | 0.53 |
| burst__0 default (strict prefill priority) | longest_decode_stall_ms | 3.54e+03 | 1.85e+03 | 0.52 |
| burst__0 default (strict prefill priority) | prefill_padding_waste | 0.566 | 0.566 | 1.00 |
| burst__0 default (strict prefill priority) | max_running | 32 | 32 | 1.00 |
| burst__0 default (strict prefill priority) | peak_kv_util | 0.148 | 0.148 | 1.00 |
| burst__0 | buckets | [2048] | [2048] | |
| burst__1 max_num_seqs=8 | output_tok_per_s | 605 | 379 | 0.63 |
| burst__1 max_num_seqs=8 | ttft_p50_ms | 6.84e+03 | 1.07e+04 | 1.56 |
| burst__1 max_num_seqs=8 | ttft_p99_ms | 1.32e+04 | 2e+04 | 1.52 |
| burst__1 max_num_seqs=8 | itl_p50_ms | 7.39 | 16.7 | 2.26 |
| burst__1 max_num_seqs=8 | itl_p99_ms | 122 | 72 | 0.59 |
| burst__1 max_num_seqs=8 | max_token_gap_max_ms | 808 | 525 | 0.65 |
| burst__1 max_num_seqs=8 | longest_decode_stall_ms | 800 | 503 | 0.63 |
| burst__1 max_num_seqs=8 | prefill_padding_waste | 0.566 | 0.566 | 1.00 |
| burst__1 max_num_seqs=8 | max_running | 8 | 8 | 1.00 |
| burst__1 max_num_seqs=8 | peak_kv_util | 0.045 | 0.045 | 1.00 |
| burst__1 | buckets | [2048] | [2048] | |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | output_tok_per_s | 676 | 258 | 0.38 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | ttft_p50_ms | 3.8e+03 | 2.85e+04 | 7.51 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | ttft_p99_ms | 8.63e+03 | 6.77e+04 | 7.84 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | itl_p50_ms | 8.5 | 45.6 | 5.37 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | itl_p99_ms | 65.6 | 106 | 1.61 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | max_token_gap_max_ms | 2.04e+03 | 2.15e+03 | 1.05 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | longest_decode_stall_ms | 2.03e+03 | 2.1e+03 | 1.03 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | prefill_padding_waste | 0.078 | 0.078 | 1.00 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | max_running | 16 | 16 | 1.00 |
| long_prompt_chunking__0 mnbt=2048 (12 chunks) | peak_kv_util | 0.109 | 0.109 | 1.00 |
| long_prompt_chunking__0 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | output_tok_per_s | 676 | 264 | 0.39 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | ttft_p50_ms | 3.75e+03 | 2.74e+04 | 7.31 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | ttft_p99_ms | 8.6e+03 | 6.5e+04 | 7.57 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | itl_p50_ms | 8.5 | 45.7 | 5.37 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | itl_p99_ms | 65.5 | 103 | 1.57 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | max_token_gap_max_ms | 2.03e+03 | 1.73e+03 | 0.85 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | longest_decode_stall_ms | 2.02e+03 | 1.68e+03 | 0.83 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | prefill_padding_waste | 0.0831 | 0.0831 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | max_running | 16 | 16 | 1.00 |
| long_prompt_chunking__1 mnbt=8192 (3 chunks) | peak_kv_util | 0.109 | 0.109 | 1.00 |
| long_prompt_chunking__1 | buckets | [256, 512, 1024, 2048, 4096, 8192] | [256, 512, 1024, 2048, 4096, 8192] | |
| max_model_len_admission__0 max_model_len=8k (cap 16) | output_tok_per_s | 934 | 559 | 0.60 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | ttft_p50_ms | 5.72e+03 | 1.67e+04 | 2.92 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | ttft_p99_ms | 1.44e+04 | 3.83e+04 | 2.66 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | itl_p50_ms | 7.95 | 21.7 | 2.72 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | itl_p99_ms | 123 | 121 | 0.99 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | max_token_gap_max_ms | 579 | 187 | 0.32 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | longest_decode_stall_ms | 572 | 165 | 0.29 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | max_running | 16 | 16 | 1.00 |
| max_model_len_admission__0 max_model_len=8k (cap 16) | peak_kv_util | 0.228 | 0.228 | 1.00 |
| max_model_len_admission__0 | buckets | [2048] | [2048] | |
| max_model_len_admission__1 max_model_len=32k (cap 4) | output_tok_per_s | 432 | 185 | 0.43 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | ttft_p50_ms | 3.19e+04 | 9.22e+04 | 2.89 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | ttft_p99_ms | 6.51e+04 | 1.84e+05 | 2.83 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | itl_p50_ms | 7.25 | 20.4 | 2.82 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | itl_p99_ms | 122 | 57.4 | 0.47 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | max_token_gap_max_ms | 243 | 184 | 0.75 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | longest_decode_stall_ms | 236 | 161 | 0.68 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | max_running | 4 | 4 | 1.00 |
| max_model_len_admission__1 max_model_len=32k (cap 4) | peak_kv_util | 0.0713 | 0.0713 | 1.00 |
| max_model_len_admission__1 | buckets | [2048] | [2048] | |
| max_model_len_admission__2 max_model_len=4k (cap 32) | output_tok_per_s | 1.15e+03 | 850 | 0.74 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | ttft_p50_ms | 1.8e+03 | 4.83e+03 | 2.68 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | ttft_p99_ms | 6.07e+03 | 1.36e+04 | 2.24 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | itl_p50_ms | 8.89 | 23.1 | 2.60 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | itl_p99_ms | 245 | 159 | 0.65 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | max_token_gap_max_ms | 1.85e+03 | 580 | 0.31 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | longest_decode_stall_ms | 1.84e+03 | 553 | 0.30 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | prefill_padding_waste | 0.492 | 0.492 | 1.00 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | max_running | 32 | 32 | 1.00 |
| max_model_len_admission__2 max_model_len=4k (cap 32) | peak_kv_util | 0.417 | 0.415 | 0.99 |
| max_model_len_admission__2 | buckets | [2048] | [2048] | |
| prefix_caching__0 no prefix cache | output_tok_per_s | 445 | 337 | 0.76 |
| prefix_caching__0 no prefix cache | ttft_p50_ms | 9.41e+03 | 1.26e+04 | 1.34 |
| prefix_caching__0 no prefix cache | ttft_p99_ms | 2.07e+04 | 2.99e+04 | 1.45 |
| prefix_caching__0 no prefix cache | itl_p50_ms | 9.97 | 28.9 | 2.90 |
| prefix_caching__0 no prefix cache | itl_p99_ms | 508 | 327 | 0.64 |
| prefix_caching__0 no prefix cache | max_token_gap_max_ms | 4.58e+03 | 3.23e+03 | 0.70 |
| prefix_caching__0 no prefix cache | longest_decode_stall_ms | 4.57e+03 | 3.18e+03 | 0.70 |
| prefix_caching__0 no prefix cache | prefill_padding_waste | 0.294 | 0.294 | 1.00 |
| prefix_caching__0 no prefix cache | max_running | 16 | 16 | 1.00 |
| prefix_caching__0 no prefix cache | peak_kv_util | 0.266 | 0.266 | 1.00 |
| prefix_caching__0 | buckets | [4096] | [4096] | |
| prefix_caching__1 prefix cache, default buckets [4096] | output_tok_per_s | 513 | 403 | 0.79 |
| prefix_caching__1 prefix cache, default buckets [4096] | ttft_p50_ms | 6.14e+03 | 8.07e+03 | 1.31 |
| prefix_caching__1 prefix cache, default buckets [4096] | ttft_p99_ms | 1.5e+04 | 2.08e+04 | 1.39 |
| prefix_caching__1 prefix cache, default buckets [4096] | itl_p50_ms | 9.97 | 29.1 | 2.91 |
| prefix_caching__1 prefix cache, default buckets [4096] | itl_p99_ms | 267 | 272 | 1.02 |
| prefix_caching__1 prefix cache, default buckets [4096] | max_token_gap_max_ms | 4.05e+03 | 968 | 0.24 |
| prefix_caching__1 prefix cache, default buckets [4096] | longest_decode_stall_ms | 4.05e+03 | 936 | 0.23 |
| prefix_caching__1 prefix cache, default buckets [4096] | prefill_padding_waste | 0.781 | 0.781 | 1.00 |
| prefix_caching__1 prefix cache, default buckets [4096] | max_running | 16 | 16 | 1.00 |
| prefix_caching__1 prefix cache, default buckets [4096] | peak_kv_util | 0.125 | 0.131 | 1.04 |
| prefix_caching__1 | buckets | [4096] | [4096] | |
| prefix_caching__2 prefix cache + buckets 256..4096 | output_tok_per_s | 854 | 401 | 0.47 |
| prefix_caching__2 prefix cache + buckets 256..4096 | ttft_p50_ms | 417 | 8.19e+03 | 19.66 |
| prefix_caching__2 prefix cache + buckets 256..4096 | ttft_p99_ms | 1.62e+03 | 2.1e+04 | 12.96 |
| prefix_caching__2 prefix cache + buckets 256..4096 | itl_p50_ms | 9.89 | 29.1 | 2.94 |
| prefix_caching__2 prefix cache + buckets 256..4096 | itl_p99_ms | 152 | 273 | 1.80 |
| prefix_caching__2 prefix cache + buckets 256..4096 | max_token_gap_max_ms | 1.05e+03 | 971 | 0.92 |
| prefix_caching__2 prefix cache + buckets 256..4096 | longest_decode_stall_ms | 1.04e+03 | 942 | 0.90 |
| prefix_caching__2 prefix cache + buckets 256..4096 | prefill_padding_waste | 0.355 | 0.355 | 1.00 |
| prefix_caching__2 prefix cache + buckets 256..4096 | max_running | 16 | 16 | 1.00 |
| prefix_caching__2 prefix cache + buckets 256..4096 | peak_kv_util | 0.134 | 0.131 | 0.98 |
| prefix_caching__2 | buckets | [256, 512, 1024, 2048, 4096] | [256, 512, 1024, 2048, 4096] | |
| steady_4rps__0 max_num_seqs=8 | output_tok_per_s | 690 | 389 | 0.56 |
| steady_4rps__0 max_num_seqs=8 | ttft_p50_ms | 4.85e+03 | 1.92e+04 | 3.96 |
| steady_4rps__0 max_num_seqs=8 | ttft_p99_ms | 1.26e+04 | 4.37e+04 | 3.48 |
| steady_4rps__0 max_num_seqs=8 | itl_p50_ms | 7.6 | 16.9 | 2.22 |
| steady_4rps__0 max_num_seqs=8 | itl_p99_ms | 122 | 113 | 0.93 |
| steady_4rps__0 max_num_seqs=8 | max_token_gap_max_ms | 350 | 271 | 0.78 |
| steady_4rps__0 max_num_seqs=8 | longest_decode_stall_ms | 343 | 255 | 0.74 |
| steady_4rps__0 max_num_seqs=8 | prefill_padding_waste | 0.203 | 0.203 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | max_running | 8 | 8 | 1.00 |
| steady_4rps__0 max_num_seqs=8 | peak_kv_util | 0.0831 | 0.0831 | 1.00 |
| steady_4rps__0 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |
| steady_4rps__2 max_num_seqs=32 | output_tok_per_s | 904 | 589 | 0.65 |
| steady_4rps__2 max_num_seqs=32 | ttft_p50_ms | 121 | 2.26e+03 | 18.66 |
| steady_4rps__2 max_num_seqs=32 | ttft_p99_ms | 326 | 9.72e+03 | 29.83 |
| steady_4rps__2 max_num_seqs=32 | itl_p50_ms | 8.17 | 30.8 | 3.77 |
| steady_4rps__2 max_num_seqs=32 | itl_p99_ms | 236 | 225 | 0.95 |
| steady_4rps__2 max_num_seqs=32 | max_token_gap_max_ms | 1.32e+03 | 653 | 0.50 |
| steady_4rps__2 max_num_seqs=32 | longest_decode_stall_ms | 1.31e+03 | 616 | 0.47 |
| steady_4rps__2 max_num_seqs=32 | prefill_padding_waste | 0.203 | 0.203 | 1.00 |
| steady_4rps__2 max_num_seqs=32 | max_running | 28 | 32 | 1.14 |
| steady_4rps__2 max_num_seqs=32 | peak_kv_util | 0.221 | 0.258 | 1.17 |
| steady_4rps__2 | buckets | [256, 512, 1024, 2048] | [256, 512, 1024, 2048] | |

| kind | padded (tokens or batch) | ctx bin | n | measured p50 ms | model ms p50 | measured/model |
|---|---|---|---|---|---|---|
| decode | 1 | 0 | 2016 | 13.8 | 7.1 | 1.96 |
| decode | 2 | 0 | 709 | 13.5 | 7.2 | 1.87 |
| decode | 4 | 0 | 10936 | 20.4 | 7.2 | 2.82 |
| decode | 4 | 16384 | 62 | 20.6 | 8.3 | 2.49 |
| decode | 8 | 0 | 5235 | 16.8 | 7.5 | 2.25 |
| decode | 8 | 16384 | 1173 | 17.0 | 7.9 | 2.16 |
| decode | 16 | 0 | 5109 | 45.3 | 7.4 | 6.12 |
| decode | 16 | 16384 | 4110 | 22.4 | 8.2 | 2.73 |
| decode | 16 | 32768 | 1408 | 45.5 | 8.5 | 5.32 |
| decode | 16 | 49152 | 1895 | 29.0 | 9.8 | 2.96 |
| decode | 16 | 65536 | 1563 | 29.0 | 10.1 | 2.88 |
| decode | 32 | 16384 | 390 | 30.1 | 8.3 | 3.63 |
| decode | 32 | 32768 | 1342 | 23.2 | 8.9 | 2.61 |
| decode | 32 | 49152 | 629 | 30.6 | 9.4 | 3.26 |
| decode | 32 | 65536 | 3 | 31.8 | 10.0 | 3.17 |
| prefill | 256 | 0 | 181 | 29.0 | 15.2 | 1.91 |
| prefill | 512 | 0 | 156 | 36.8 | 29.0 | 1.27 |
| prefill | 512 | 4096 | 3 | 48.8 | 32.7 | 1.49 |
| prefill | 1024 | 0 | 152 | 56.0 | 57.0 | 0.98 |
| prefill | 2048 | 0 | 942 | 79.3 | 114.3 | 0.69 |
| prefill | 2048 | 4096 | 19 | 119.1 | 129.0 | 0.92 |
| prefill | 2048 | 8192 | 18 | 148.2 | 147.3 | 1.01 |
| prefill | 2048 | 12288 | 18 | 172.4 | 162.0 | 1.06 |
| prefill | 2048 | 16384 | 18 | 196.4 | 176.6 | 1.11 |
| prefill | 2048 | 20480 | 18 | 229.0 | 191.3 | 1.20 |
| prefill | 4096 | 0 | 208 | 179.9 | 256.5 | 0.70 |
| prefill | 4096 | 4096 | 33 | 117.4 | 263.8 | 0.45 |
| prefill | 8192 | 0 | 127 | 36.7 | 496.8 | 0.07 |
| prefill | 8192 | 8192 | 9 | 548.1 | 614.0 | 0.89 |
| prefill | 8192 | 16384 | 9 | 728.3 | 731.2 | 1.00 |
