# Offline Prefill / Decode Single-Side Benchmark

This directory contains an offline benchmark for measuring **prefill-only** and
**decode-only** performance of vLLM on Ascend NPUs without launching a server.
It mirrors the serving-oriented PD-disaggregation baseline (for example,
`vllm serve` with a Mooncake KV connector driven by `aisbench`), but runs the
engine in-process through `vllm.LLM`, so prefill and decode can be measured in
isolation on a single node.

## How it works

Everything is driven by a YAML config file. `vllm_infer.py` builds the
`vllm.LLM(...)` kwargs from the config, generates a batch of fixed-length
prompts, runs `llm.generate()` once and prints a report.

| Mode | How to select | What is measured |
| --- | --- | --- |
| `prefill_only` | `test_mode: prefill_only` (or `max_new_tokens: 1`) | Prefill runs normally; `max_new_tokens=1` makes the decode loop empty. Reports the per-request TTFT. |
| `decode_only` | `test_mode: decode_only` (or `skip_prefill: true`) | Prefill is skipped: `DecodeBenchSharedConnector` dummy-fills the KV / KDA caches so every request enters decode directly with a fake history of `input_max_len` tokens. Generated text is garbage; only decode timing is meaningful. |
| `decode_shared_prefix` | `test_mode: decode_shared_prefix` | One real prefill populates the prefix cache, then the measured batch (identical prompts) decodes at full `input_max_len` context while sharing the prefix blocks. Requires `enable_prefix_caching`. |
| `full` | `test_mode: full` | Normal prefill + decode; both phases are reported. |

### Why `decode_bench_shared.py`

The upstream `DecodeBenchConnector` only hash-registers the full-attention
group's external blocks. For hybrid models (FA + Mamba/KDA, e.g. Kimi K3) the
align-mode mamba blocks carry no hash, the scheduler's prefix lookup collapses
to zero, and identical requests cannot share a prefix. Each request then holds
a full copy of the KV cache, the pool overflows and the batch is split into
waves.

`DecodeBenchSharedConnector` sets `supports_divergent_local_hybrid_hits = True`
(the same capability the online `MooncakeConnectorV2` relies on) so the
scheduler accepts the FA-group local hit and the connector fills the suffix plus
the recurrent state. It also re-fills requests that come back after preemption
instead of forcing a real full-length re-prefill.

## Prerequisites

- vllm and vllm-ascend installed in an NPU container (see
  [quick_start](../../docs/source/quick_start.md)).
- A model that vllm-ascend supports with the DCP / speculative options used in
  the configs (the shipped configs target Kimi K3 with TP=8 + DCP=8 on one
  8-die node).
- `PyYAML` (`pip install pyyaml`).

## Quick start

Run from the host. The script `docker exec`s into `$CONTAINER`; if it is
already inside a container (`/.dockerenv` exists) it runs locally.

```bash
cd benchmarks/offline_pd_benchmark

# 1. Point the configs at your model / draft weights
#    config/kimi_k3_decode_only_8p*.yaml : model_path, draft_model_path, VLLM_CACHE_ROOT
#    config/kimi_k3_prefill_only_8p.yaml : model_path

# 2. Decode-only baseline (default: 45 reqs x ISL 131072 x OSL 1024, no MegaKDA)
CONTAINER=<your-container> bash run_bench.sh decode

# 2b. Decode-only baseline with MegaKDA + ReplaySSM (64 reqs x ISL 130048 x OSL 1024)
CONTAINER=<your-container> DECODE_YAML=config/kimi_k3_decode_only_8p_bs64.yaml bash run_bench.sh decode

# 3. Prefill-only baseline
CONTAINER=<your-container> bash run_bench.sh prefill

# 4. Both, sequentially
CONTAINER=<your-container> bash run_bench.sh all
```

Extra arguments after the mode are forwarded to `vllm_infer.py`:

```bash
bash run_bench.sh decode --batch-size 16 --input-max-len 4096 --max-new-tokens 128
```

Override the NIC used by HCCL / Gloo if your node names it differently:

```bash
HCCL_SOCKET_IFNAME=enp161s0f0 GLOO_SOCKET_IFNAME=enp161s0f0 bash run_bench.sh decode
```

### Running the Python entry point directly

Inside the container, `vllm_infer.py` can be used on its own:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml \
    --batch-size 16 --input-max-len 4096 --max-new-tokens 128
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml --dry-run   # validate config only
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--config` | YAML config file (required). |
| `--model` / `--draft-model` | Override `model_path` / `draft_model_path`. |
| `--tp` | Override `tensor_parallel_size`. |
| `--batch-size` / `--input-max-len` / `--max-new-tokens` | Override `data_config`. |
| `--skip-prefill` / `--no-skip-prefill` | Force decode-only / normal mode. |
| `--dry-run` | Resolve the engine config through vllm without loading weights or claiming NPU memory. |
| `--profile` | Wrap the measured run in the torch profiler. |
| `--output-dir` | Where to write `result.json`. |

## Config reference

```yaml
model_name: "kimi_k3"
model_path: "/path/to/kimi_k3_amct_model"
draft_model_path: "/path/to/Kimi-K3-DSpark-Block5"   # "" disables speculative decoding
devices: "0,1,2,3,4,5,6,7"
test_mode: "decode_only"        # auto | prefill_only | decode_only | decode_shared_prefix | full
output_dir: "results"
warmup: false                   # run one unmeasured round first
prefix_warmup: false            # decode_only: run 1 unmeasured request before the measured batch
prefix_warmup_mode: "prefill"   # "prefill": the warm-up request prefills the shared prompt;
                                # "decode": it is dummy-filled like the measured requests (no prefill)

env:                            # exported before importing vllm
  VLLM_USE_V2_MODEL_RUNNER: "1"
  ...

engine_config:                  # free-form kwargs passed to vllm.LLM(...)
  tensor_parallel_size: 8
  decode_context_parallel_size: 8
  enable_prefix_caching: true
  additional_config: { ... }
  compilation_config: { ... }

decode_bench:                   # DecodeBenchConnector fill options (decode_only)
  fill_mean: 0.015
  fill_std: 0.0

speculative_config:             # used only when draft_model_path is set
  method: "dspark"
  num_speculative_tokens: 3
  ...

data_config:
  dataset: "default"            # "default" or path to a .txt / .json ({"text": ...})
  input_max_len: 131072
  max_new_tokens: 1024
  batch_size: 45
  temperature: 0.0
  ignore_eos: true              # guarantee max_new_tokens decode steps
```

With `test_mode: auto` the mode is derived from the other keys:
`skip_prefill` -> `decode_only`, otherwise `max_new_tokens == 1` ->
`prefill_only`, otherwise `full`.

## Output

The report is printed to stdout and written to
`<output_dir>/<model_name>_<mode>_isl<ISL>_bs<BS>_osl<OSL>_<timestamp>/`:

- `result.json` – full per-request timings and the aggregate report.
- `config_used.json` – the resolved config for reproducibility.

Key metrics for `decode_only`:

```text
[decode]  per-token latency mean/min/max      : TPOT over the measured steps
[decode]  throughput (window)                 : tokens/s from the first to the last token
[decode]  throughput (steady-state, median)   : requests / median TPOT (tokens/s of the full batch)
[decode]  per-token latency incl. 1st step    : TPOT including the first step and the
                                                time until every request is admitted
```

Key metrics for `prefill_only`:

```text
[prefill] TTFT mean                       : first token - first scheduling of the request
[prefill] TTFT min / max                  : smallest / largest per-request TTFT
[prefill] TTFT p50 / p90 / p99            : percentiles of the per-request TTFT
[prefill] batch window                    : from the first scheduling in the batch to
                                            the last first token
```

The waiting time of a request before it is scheduled for the first time is not
counted. With `max_num_seqs` smaller than `batch_size` the requests run in
several steps, and a request's TTFT is about the duration of its step.

A reference result for `config/kimi_k3_decode_only_8p_bs64.yaml` on one
8 x Ascend950DT node (Kimi K3, 64 reqs x ISL 130048 x OSL 1024, speculative
decoding with synthetic acceptance 3.4, MegaKDA + ReplaySSM enabled):

```text
[decode]  per-token latency mean/min/max : 32.98 / 32.66 / 33.88 ms/token
[decode]  throughput (window)            : 1865.4 tok/s
[decode]  throughput (steady-state, median): 1959.3 tok/s
[decode]  per-token latency incl. 1st step: 34.45 ms/token (window 35.281 s, throughput 1857.6 tok/s)
```

The whole run, including engine start, takes about 5 min 40 s. It uses the Kimi
C8 static-FP8 attention path (`mla_cache_mode: "C8"`, requires the
`cann_ops_transformer_kimi_c8` package in the container and the vLLM-Ascend
change that accepts `DecodeBenchSharedConnector` for the C8 cache, see #60) and
the MegaKDA ReplaySSM operators (`ops.mega_recurrent_kda`,
`ops.commit_recurrent_kda`). With the same configuration and only
`enable_mega_kda_replayssm` switched off, the node reaches 1841 tok/s
steady-state and 1760 tok/s end-to-end at 34.9 ms/token. With the default C16
cache layout the same node reports 1294 tok/s at 34.8 ms/token (45 requests,
ISL 131072).

A reference result for `config/kimi_k3_prefill_only_8p.yaml` on the same node
(Kimi K3, 64 requests x ISL 130048 x 1 output token, every request hitting a
cached prefix):

```text
[prefill] TTFT mean            : 2105.9 ms
[prefill] TTFT min / max       : 1211.0 / 2165.7 ms
[prefill] TTFT p50 / p90 / p99 : 2133.9 / 2165.7 / 2165.7 ms
[prefill] batch window         : 9.756 s
```

The whole run, including engine start, takes about 5.5 min. The config follows
the online prefill service: the Kimi C8 attention path, block size 1664,
`max_num_seqs` 16 and `max_num_batched_tokens` 13312. With identical prompts
the attention over the cached prefix is still expanded once per request, so a
single step with 63 hit requests takes 8.6 s. With 16 requests per step a
request's TTFT is about the duration of one step, and the time until all 64
requests have their first token (`batch window`) stays at about 10 s.
`async_scheduling` is off because, with the default setting, the scheduler
sometimes splits a group of 16 requests into two steps; that raised the TTFT
max to 2.84 s in one of three runs.

`config/kimi_k3_prefill_only_8p_isl131072.yaml` is the same with ISL 131072,
where every hit request has 1280 new tokens instead of 256, and with
`max_num_seqs` 4:

```text
[prefill] TTFT mean            : 1244.0 ms
[prefill] TTFT min / max       : 868.8 / 1294.8 ms
[prefill] TTFT p50 / p90 / p99 : 1264.8 / 1268.6 / 1294.8 ms
[prefill] batch window         : 20.897 s
```

With 16 requests per step the TTFT max is 3.68 s for this ISL.

### MegaKDA + ReplaySSM in the offline benchmark

`enable_mega_kda_replayssm` needs `kv_role: "kv_consumer"`, as in the online
decode service. The engine then acts as a PD decode worker and releases the
prefill-only KDA weights right after the engine-init profile run, so no request
may prefill afterwards. `prefix_warmup_mode: "decode"` therefore warms up with
one dummy-filled decode request instead of the real prefill that the other
configs use.

Two constraints come with it:

- Concurrency: a decode step runs `batch_size * (1 + num_speculative_tokens)`
  tokens, which must be a multiple of `tensor_parallel_size *
  (1 + num_speculative_tokens)` = 32 and must not exceed the largest captured
  graph. With dspark n=3 the concurrency has to be a multiple of 8. With 45
  requests (180 tokens) the decode steps do not fit a captured graph and run
  eagerly, so `kimi_k3_decode_only_8p.yaml` keeps MegaKDA disabled.
- KDA state block: `input_max_len % block_size + max_new_tokens +
  num_speculative_tokens` must stay within one KDA state block (`block_size`,
  1664 tokens). When a request crosses a KDA state block boundary during
  speculative decoding, the align pre-copy reads
  `block_table[src_col + accepted_tokens - 1]`. MegaKDA sets
  `num_speculative_blocks` to 0, so that column is not allocated for the
  request and the run fails with a vector core error in
  `precopy_mamba_align_fused_kernel`. The config therefore uses ISL 130048
  (78 * 1664 + 256) instead of 131072.

The requests of the measured batch are admitted within about 1.8 s, so the
end-to-end number printed as `per-token latency incl. 1st step` is close to
`throughput (window)`.

The C8 kernels are JIT-compiled by cannbotdsl when they are first used. The
compiled kernels are kept in `.cannbotdsl_cache` next to this script, so graph
capture takes about 45 s instead of about 160 s from the second run on. With
MegaKDA + ReplaySSM the graph capture of the two configured sizes takes about
75 s, and the first run of a new configuration also compiles the model graph
(about 20 s more); the compiled graph is kept in `VLLM_CACHE_ROOT`.

## Notes

- On a shared node, submit the benchmark through your site's scheduler (for
  example `qrun-next run --num-cards 8 -- ...`) rather than occupying the
  devices directly.
- The compile cache (`VLLM_CACHE_ROOT`) persists across runs; the first run pays
  the graph-capture cost.
- `gpu_memory_utilization: 0.91` was chosen because `0.94` overflows on the
  reference node (pool + weights + graphs exceed the budget, see the comments in
  the decode config).
