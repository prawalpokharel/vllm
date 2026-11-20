# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import subprocess
from unittest.mock import Mock

import pytest

from vllm.utils.argparse_utils import FlexibleArgumentParser

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.mark.benchmark
def test_bench_latency():
    command = [
        "vllm",
        "bench",
        "latency",
        "--model",
        MODEL_NAME,
        "--input-len",
        "32",
        "--output-len",
        "1",
        "--enforce-eager",
        "--load-format",
        "dummy",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.benchmark
def test_latency_energy_covers_only_timed_iterations(monkeypatch, tmp_path):
    from vllm.benchmarks import latency
    from vllm.benchmarks.lib import energy
    from vllm.distributed import cleanup_dist_env_and_memory

    # Only NVML is faked: the energy counter reads 1 J, then 9 J.
    nvml = Mock(NVMLError=RuntimeError)
    nvml.nvmlDeviceGetTotalEnergyConsumption.side_effect = [1000, 9000]
    monkeypatch.setattr(energy, "import_pynvml", lambda: nvml)
    output = tmp_path / "results.json"
    parser = FlexibleArgumentParser()
    latency.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model",
            MODEL_NAME,
            "--load-format",
            "dummy",
            "--enforce-eager",
            "--max-model-len",
            "256",
            "--gpu-memory-utilization",
            "0.3",
            "--input-len",
            "32",
            "--output-len",
            "4",
            "--batch-size",
            "2",
            "--n",
            "2",
            "--num-iters-warmup",
            "2",
            "--num-iters",
            "3",
            "--energy-gpu-ids",
            "0",
            "--output-json",
            str(output),
        ]
    )
    try:
        latency.main(args)
    finally:
        cleanup_dist_env_and_memory()

    results = json.loads(output.read_text())
    assert results["gpu_energy_j"] == 8.0
    assert results["gpu_energy_per_output_token_j"] == 8.0 / (3 * 2 * 2 * 4)
    # A warmup iteration inside the window would add a whole iteration.
    untimed_s = results["gpu_energy_duration_s"] - sum(results["latencies"])
    assert 0 <= untimed_s < min(results["latencies"])
