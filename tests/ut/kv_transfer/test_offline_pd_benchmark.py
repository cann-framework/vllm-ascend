# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for the offline prefill/decode benchmark.

Covers ``benchmarks/offline_pd_benchmark``:

- ``_BlockFillWorker``: a block is one row for the KDA state and the Kimi C8
  cache, and ``kernel_blocks_per_manager`` rows for an MLA layer that runs on
  128-token kernel blocks inside a larger scheduler block.
- ``summarize``: the steady-state decode rate is ``batch / median TPOT``, and the
  prefill report lists the per-request TTFT with nearest-rank percentiles.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "offline_pd_benchmark"
FILL_VALUE = 0.015
KERNEL_BLOCKS_PER_BLOCK = 13


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCHMARK_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


decode_bench_shared = _load_module("decode_bench_shared")
vllm_infer = _load_module("vllm_infer")


def _bare_worker(num_blocks, kv_caches):
    """Construct a ``_BlockFillWorker`` without running ``__init__``."""
    worker = object.__new__(decode_bench_shared._BlockFillWorker)
    worker._num_blocks = num_blocks
    worker.kv_caches = dict(kv_caches)
    worker.group_to_layers = {0: list(kv_caches)}
    worker._zero_fill_group_ids = set()
    worker.fill_mean = FILL_VALUE
    worker.fill_std = 0.0
    return worker


def _metadata(*block_ids_per_request):
    # reqs_to_fill maps a request to (block ids per KV cache group, token count).
    reqs_to_fill = {f"r{i}": ([list(block_ids)], 2 * 1664) for i, block_ids in enumerate(block_ids_per_request)}
    return SimpleNamespace(reqs_to_fill=reqs_to_fill)


def _filled_rows(tensor):
    return [row for row in range(tensor.shape[0]) if torch.all(tensor[row] == FILL_VALUE)]


def _kernel_rows(*block_ids):
    return [
        block_id * KERNEL_BLOCKS_PER_BLOCK + row for block_id in block_ids for row in range(KERNEL_BLOCKS_PER_BLOCK)
    ]


class TestBlockFillWorker:
    def test_kernel_block_single_tensor_fills_every_row_of_the_block(self):
        # FlashMLA draft cache: 128-token kernel blocks in a 1664-token block.
        cache = torch.zeros(4 * KERNEL_BLOCKS_PER_BLOCK, 128, 2)
        _bare_worker(4, {"draft": cache}).start_fill_kv(_metadata([1, 3]))
        assert _filled_rows(cache) == _kernel_rows(1, 3)

    def test_kernel_block_tuple_fills_rows_instead_of_the_whole_tensor(self):
        k_cache, kr_cache = torch.zeros(52, 128, 1), torch.zeros(52, 128, 1)
        _bare_worker(4, {"mla": (k_cache, kr_cache)}).start_fill_kv(_metadata([2]))
        for cache in (k_cache, kr_cache):
            assert _filled_rows(cache) == _kernel_rows(2)

    @pytest.mark.parametrize(
        "cache",
        [
            torch.zeros(4, 6, 3),
            (torch.zeros(4, 6, 3), torch.zeros(4, 12, 2, 2)),
            (torch.zeros(4, 1, 18, 8),),
        ],
    )
    def test_manager_block_layout_fills_the_requested_blocks_only(self, cache):
        tensors = (cache,) if isinstance(cache, torch.Tensor) else cache
        _bare_worker(4, {"layer": cache}).start_fill_kv(_metadata([1, 3]))
        for tensor in tensors:
            assert _filled_rows(tensor) == [1, 3]

    @pytest.mark.parametrize("num_blocks", [None, 4])
    def test_single_tensor_without_block_ratio_keeps_the_block_ids(self, num_blocks):
        cache = torch.zeros(6, 4)
        _bare_worker(num_blocks, {"layer": cache}).start_fill_kv(_metadata([1, 5]))
        assert _filled_rows(cache) == [1, 5]

    def test_tuple_tensor_without_block_ratio_is_filled_in_full(self):
        cache = torch.zeros(6, 4)
        _bare_worker(4, {"layer": (cache,)}).start_fill_kv(_metadata([1]))
        assert _filled_rows(cache) == list(range(6))

    def test_fills_the_union_of_the_blocks_of_a_step_once(self):
        calls = []
        worker = _bare_worker(4, {"layer": torch.zeros(4, 8)})
        worker._fill_block_tensor = lambda tensor, rows, mean, std: calls.append(rows)
        worker.start_fill_kv(_metadata([1, 2], [2, 3]))
        assert calls == [[1, 2, 3]]


def _output(gen_tokens: int, decode_time: float):
    first_token_ts = 10.0
    return SimpleNamespace(
        metrics=SimpleNamespace(
            first_token_ts=first_token_ts,
            last_token_ts=first_token_ts + decode_time,
            scheduled_ts=first_token_ts - 1.0,
            queued_ts=first_token_ts - 1.0,
        ),
        outputs=[SimpleNamespace(token_ids=list(range(gen_tokens)), spec_decode_metrics=None)],
        prompt_token_ids=[0],
    )


def _steady_throughput(outputs, batch_size, max_new_tokens):
    cfg = {
        "test_mode": "decode_only",
        "data_config": {"batch_size": batch_size, "max_new_tokens": max_new_tokens, "input_max_len": 8},
    }
    return vllm_infer.summarize(outputs, cfg, 0.0)["decode"]["throughput_tok_s_steady"]


class TestSteadyStateThroughput:
    def test_counts_the_decoded_steps_not_max_new_tokens(self):
        # 15 decode steps of 10 ms for 4 requests: 400 tok/s, not 4 * 16 / 0.15.
        assert _steady_throughput([_output(16, 0.15)] * 4, 4, 16) == pytest.approx(400.0)

    def test_unequal_output_lengths(self):
        outputs = [_output(16, 0.15), _output(8, 0.07), _output(16, 0.15), _output(8, 0.07)]
        assert _steady_throughput(outputs, 4, 16) == pytest.approx(400.0)

    def test_full_length_requests(self):
        decode_time = (1024 - 1) * 0.028
        assert _steady_throughput([_output(1024, decode_time)] * 45, 45, 1024) == pytest.approx(45 / 0.028)

    def test_zero_decode_time(self):
        assert _steady_throughput([_output(16, 0.0)] * 4, 4, 16) is None


def _prefill_report(ttfts):
    outputs = [
        SimpleNamespace(
            metrics=SimpleNamespace(
                first_token_ts=10.0 + ttft,
                last_token_ts=10.0 + ttft,
                scheduled_ts=10.0,
                queued_ts=9.0,
            ),
            outputs=[SimpleNamespace(token_ids=[0], spec_decode_metrics=None)],
            prompt_token_ids=[0],
        )
        for ttft in ttfts
    ]
    cfg = {
        "test_mode": "prefill_only",
        "data_config": {"batch_size": len(outputs), "max_new_tokens": 1, "input_max_len": 8},
    }
    return vllm_infer.summarize(outputs, cfg, 0.0)["prefill"]


class TestPrefillTTFT:
    def test_percentiles_are_nearest_rank(self):
        # Of 10 requests p50 is the 5th, p90 the 9th and p99 the 10th smallest TTFT.
        report = _prefill_report([0.1 * value for value in range(1, 11)])
        assert report["ttft_ms_p50"] == pytest.approx(500.0)
        assert report["ttft_ms_p90"] == pytest.approx(900.0)
        assert report["ttft_ms_p99"] == pytest.approx(1000.0)

    def test_min_max_and_mean(self):
        report = _prefill_report([0.3, 0.1, 0.2])
        assert report["ttft_ms_min"] == pytest.approx(100.0)
        assert report["ttft_ms_max"] == pytest.approx(300.0)
        assert report["ttft_ms_mean"] == pytest.approx(200.0)

    def test_latency_fields_keep_the_ttft_values(self):
        report = _prefill_report([0.3, 0.1])
        assert report["latency_ms_mean"] == report["ttft_ms_mean"]
        assert report["latency_ms_min"] == report["ttft_ms_min"]
        assert report["latency_ms_max"] == report["ttft_ms_max"]

    def test_batch_window_starts_at_the_first_scheduling(self):
        # Every request is scheduled at 10.0; the last first token arrives at 12.0.
        assert _prefill_report([2.0, 1.0])["window_s"] == pytest.approx(2.0)

    def test_printed_report_shows_ttft_without_throughput(self, capsys):
        report = {
            "mode": "prefill_only",
            "batch_size": 2,
            "input_max_len": 8,
            "max_new_tokens": 1,
            "total_prompt_tokens": 2,
            "total_gen_tokens": 2,
            "wall_time_s": 2.0,
            "engine_window_s": 2.0,
            "prefill": _prefill_report([2.0, 1.0]),
        }
        vllm_infer.print_report(report)
        lines = capsys.readouterr().out.splitlines()
        assert any("[prefill] TTFT mean" in line for line in lines)
        assert any("[prefill] TTFT p50 / p90 / p99" in line for line in lines)
        assert not any("[prefill] throughput" in line for line in lines)


class TestDecodeWarmup:
    def test_runs_one_short_request_and_leaves_the_measured_config(self):
        calls = []

        class _LLM:
            def generate(self, prompts, sampling, use_tqdm):
                calls.append((list(prompts), sampling.max_tokens))
                return [SimpleNamespace(outputs=[], metrics=None, prompt_token_ids=[0])]

        cfg = {
            "data_config": {
                "batch_size": 64,
                "max_new_tokens": 1024,
                "input_max_len": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "seed": 0,
                "ignore_eos": True,
            }
        }
        wall = vllm_infer.run_decode_warmup(_LLM(), "prompt", cfg)
        assert calls == [(["prompt"], vllm_infer.DECODE_WARMUP_TOKENS)]
        assert cfg["data_config"]["batch_size"] == 64
        assert cfg["data_config"]["max_new_tokens"] == 1024
        assert wall >= 0.0
