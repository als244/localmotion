<p align="center"><img src="docs/assets/localmotion-logo.png" alt="LocalMotion" width="440"></p>

<p align="center"><a href="https://localmotion.readthedocs.io/en/latest/"><strong>Documentation</strong></a></p>

# LocalMotion

**Powers high-throughput large model, long-context training under strict memory budgets**

![Workload and hardware shape training choices that trade compute, memory, and communication against one another.](docs/assets/resource-tradeoffs.svg)

LocalMotion compiles PyTorch training steps, measures compute, memory, and communication costs, and solves for a verified execution plan that jointly optimizes **microbatch sizing, parallelism, recomputation, task ordering, and asynchronous collective communication and hierarchical data movement**.

Build, Measure, Plan and Execute work with both custom PyTorch models and catalog workloads. [Follow the pipeline in Python](docs/python/build-measure-plan-execute.md) or [use the training client](docs/python/client.md) to have LocalMotion coordinate the phases and manage workers.

## Models

For a custom PyTorch model, `localmotion.build_step` accepts your module, optimizer, loss and example inputs directly. You can also register the model in an extension package to train it through the client. See the [phase APIs](docs/python/phases.md) and [extension guide](docs/python/advanced/writing-extensions.md).

### Built-in models

LocalMotion supports full-parameter, partial-parameter, and LoRA training. The model links below are representative checkpoints for text training. [Architecture names and presets](docs/python/catalog.md#model-architectures)

| Family | Models |
| --- | --- |
| Inkling | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| GLM | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)<br>[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| Qwen | **Qwen4** [35B-A3B](packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md)<br>**Qwen3.8** [27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [2.4T-A95B-FP8 LoRA example](examples/pipeline/qwen38_2p4t/README.md)<br>**Qwen3.6** [27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)<br>**Qwen3.5** [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [27B](https://huggingface.co/Qwen/Qwen3.5-27B)<br>**Qwen3.5 MoE** [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) · [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) · [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)<br>**Qwen3** [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [4B](https://huggingface.co/Qwen/Qwen3-4B) · [8B](https://huggingface.co/Qwen/Qwen3-8B) · [14B](https://huggingface.co/Qwen/Qwen3-14B) · [32B](https://huggingface.co/Qwen/Qwen3-32B)<br>**Qwen3 MoE** [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) |
| OLMoE | [OLMoE-1B-7B-0125](https://huggingface.co/allenai/OLMoE-1B-7B-0125) |
| Llama 3 | **Llama 3.2** [1B](https://huggingface.co/meta-llama/Llama-3.2-1B) · [3B](https://huggingface.co/meta-llama/Llama-3.2-3B)<br>**Llama 3.1** [8B](https://huggingface.co/meta-llama/Llama-3.1-8B) · [70B](https://huggingface.co/meta-llama/Llama-3.1-70B) · [405B](https://huggingface.co/meta-llama/Llama-3.1-405B) |

## Benchmarked workloads

[Distributed H100](#distributed-h100) · [Single H100](#single-h100) · [Single RTX 5090](#single-rtx-5090)

**Seq / Global Batch** shows token limits. **Host** and **GPU** are per-rank budgets in GiB. A dash (—) repeats the host budget above. Allow extra host RAM for staging, tracing and the file cache.
**Measured** uses the traced update’s actual token count and duration. **[TFLOP/s/GPU](tools/README.md#benchmark-flops)** estimates useful model work per GPU, counting only visible causal attention pairs and excluding recompute.

**Plan** shows the predicted schedule. **Runtime** shows the traced update. **Code** opens the runnable example.
**Memory Sweep** compares the original candidates at each GPU budget with the workload, GPU count, host budget and transfer rates fixed. Runs that differ only in GPU budget share one sweep.
The chart shows the fastest plan by default. Select **Compare builds** for individual configurations or **Compare schedules** for traversal orders. Effective compute is 100% minus idle and confirmed recompute.

All LoRA runs use rank 32, alpha 32 and the [default targets for each model family](docs/python/advanced/build/moe-lora.md).

<details open><summary>

### Distributed H100

</summary>

<table><thead><tr><th rowspan="2" align="left">Model / Training</th><th rowspan="2">GPUs</th><th rowspan="2">Seq /<br />Global Batch</th><th rowspan="2">Host<br />(GiB)</th><th rowspan="2">Predicted<br />Perf.</th><th colspan="3" scope="colgroup">Measured</th><th rowspan="2">Run</th></tr>
  <tr><th>GPU (GiB)</th><th>tok/s/GPU</th><th>TFLOP/s/GPU</th></tr></thead><tbody>
    <tr><td><strong>Qwen3.8-2.4T-A95B-FP8</strong><br />LoRA</td><td align="center">32 × H100</td>
      <td align="right">32K / 1M</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen38-2p4t-fp8-lora/memory.html">Memory Sweep</a></td><td align="right">75</td><td align="right"><strong>381</strong></td><td align="right">172.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen38-2p4t-fp8-lora/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen38-2p4t-fp8-lora/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen38_2p4t/README.md#run-the-selected-plan">Code</a></td></tr>
    <tr><td rowspan="2"><strong>Qwen3.5-397B-A17B</strong><br />Full Finetune</td><td rowspan="2" align="center">32 × H100</td>
      <td rowspan="2" align="right">8K / 2M</td><td align="right">112</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-397b-a17b-32gib/memory.html">Memory Sweep</a></td><td align="right">32</td><td align="right"><strong>2,011</strong></td><td align="right">210.9</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-397b-a17b-32gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-397b-a17b-32gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen35_397b/README.md#run-both-budgets">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">64</td><td align="right"><strong>2,714</strong></td><td align="right">284.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-397b-a17b-64gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-397b-a17b-64gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen35_397b/README.md#run-both-budgets">Code</a></td></tr>
    <tr><td><strong>Qwen3-30B-A3B</strong><br />Pretraining</td><td align="center">16 × H100</td>
      <td align="right">4K / 2M</td><td align="right">96</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/memory.html">Memory Sweep</a></td><td align="right">20</td><td align="right"><strong>15,078</strong></td><td align="right">348.1</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen30b/README.md#sixteen-gpus">Code</a></td></tr>
    <tr><td rowspan="2"><strong>Qwen3-30B-A3B</strong><br />Pretraining</td><td rowspan="2" align="center">8 × H100</td>
      <td rowspan="2" align="right">4K / 2M</td><td align="right">96</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/memory.html">Memory Sweep</a></td><td align="right">10</td><td align="right"><strong>9,991</strong></td><td align="right">230.6</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen30b/README.md#eight-gpus">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">24</td><td align="right"><strong>15,846</strong></td><td align="right">365.8</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen30b/README.md#eight-gpus">Code</a></td></tr>
    <tr><td rowspan="3"><strong>Qwen3.6-35B-A3B</strong><br />Full Finetune</td><td rowspan="3" align="center">8 × H100</td>
      <td rowspan="2" align="right">128K / 1M</td><td align="right">112</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-128k-h100/memory.html">Memory Sweep</a></td><td align="right">40</td><td align="right"><strong>7,024</strong></td><td align="right">352.4</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-128k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-128k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen36_35b/README.md#execute">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">75</td><td align="right"><strong>7,312</strong></td><td align="right">366.9</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-128k-h100-75gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-128k-h100-75gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen36_35b/README.md#execute">Code</a></td></tr>
    <tr><td align="right">1M / 1M</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-1m-h100/memory.html">Memory Sweep</a></td><td align="right">75</td><td align="right"><strong>1,461</strong></td><td align="right">402.6</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-1m-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-35b-1m-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen36_35b/README.md#one-1m-sequence-with-context-parallelism">Code</a></td></tr>
    <tr><td rowspan="4"><strong>Qwen4-35B-A3B</strong><br />Full Finetune</td><td rowspan="4" align="center">8 × H100</td>
      <td align="right">8K / 2M</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-8k-h100/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>8,060</strong></td><td align="right">169.4</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-8k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-8k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#full-fine-tuning-at-8k">Code</a></td></tr>
    <tr><td rowspan="2" align="right">128K / 1M</td><td align="right">112</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-128k-h100/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>6,801</strong></td><td align="right">144.8</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-128k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-128k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#eight-128k-sequences-per-update">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">75</td><td align="right"><strong>9,036</strong></td><td align="right">192.4</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-128k-h100-75gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-128k-h100-75gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#eight-128k-sequences-per-update">Code</a></td></tr>
    <tr><td align="right">1M / 1M</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-1m-h100/memory.html">Memory Sweep</a></td><td align="right">75</td><td align="right"><strong>5,948</strong></td><td align="right">133.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-1m-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-1m-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#one-1m-sequence-with-context-parallelism">Code</a></td></tr>
    <tr><td><strong>GLM-5.3-Flash</strong><br />LoRA</td><td align="center">8 × H100</td>
      <td align="right">32K / 256K</td><td align="right">96</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/memory.html">Memory Sweep</a></td><td align="right">50</td><td align="right"><strong>2,887</strong></td><td align="right">223.0</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/glm53_flash/README.md">Code</a></td></tr>
</tbody></table>
</details>

<details open><summary>

### Single H100

</summary>

<table><thead><tr><th rowspan="2" align="left">Model / Training</th><th rowspan="2">GPUs</th><th rowspan="2">Seq /<br />Global Batch</th><th rowspan="2">Host<br />(GiB)</th><th rowspan="2">Predicted<br />Perf.</th><th colspan="3" scope="colgroup">Measured</th><th rowspan="2">Run</th></tr>
  <tr><th>GPU (GiB)</th><th>tok/s/GPU</th><th>TFLOP/s/GPU</th></tr></thead><tbody>
    <tr><td rowspan="3"><strong>Qwen3.5-9B</strong><br />Full Finetune</td><td rowspan="3" align="center">1 × H100</td>
      <td rowspan="3" align="right">8K / 64K</td><td align="right">128</td><td rowspan="3"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100/memory.html">Memory Sweep</a></td><td align="right">12</td><td align="right"><strong>9,037</strong></td><td align="right">434.5</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100-12gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100-12gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_9b_full.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">24</td><td align="right"><strong>9,135</strong></td><td align="right">439.2</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_9b_full.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">75</td><td align="right"><strong>9,873</strong></td><td align="right">474.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100-75gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-h100-75gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_9b_full.py">Code</a></td></tr>
    <tr><td rowspan="6"><strong>Qwen3.5-35B-A3B</strong><br />LoRA</td><td rowspan="6" align="center">1 × H100</td>
      <td rowspan="4" align="right">8K / 64K</td><td align="right">128</td><td rowspan="4"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-12gib/memory.html">Memory Sweep</a></td><td align="right">6</td><td align="right"><strong>9,415</strong></td><td align="right">119.6</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-6gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-6gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">8</td><td align="right"><strong>12,093</strong></td><td align="right">153.6</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-8gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-8gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">12</td><td align="right"><strong>15,113</strong></td><td align="right">192.0</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-12gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-12gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">75</td><td align="right"><strong>15,931</strong></td><td align="right">202.4</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-75gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-75gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td rowspan="2" align="right">128K / 128K</td><td align="right">—</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k-h100/memory.html">Memory Sweep</a></td><td align="right">28</td><td align="right"><strong>6,972</strong></td><td align="right">311.1</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_128k.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">75</td><td align="right"><strong>7,029</strong></td><td align="right">313.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k-h100-75gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k-h100-75gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_128k.py">Code</a></td></tr>
    <tr><td><strong>Qwen4-35B-A3B</strong><br />LoRA</td><td align="center">1 × H100</td>
      <td align="right">256K / 256K</td><td align="right">256</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/memory.html">Memory Sweep</a></td><td align="right">75</td><td align="right"><strong>9,472</strong></td><td align="right">143.8</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#256k-lora">Code</a></td></tr>
    <tr><td><strong>Qwen4-35B-A3B</strong><br />Last two blocks</td><td align="center">1 × H100</td>
      <td align="right">128K / 128K</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>24,045</strong></td><td align="right">213.5</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#h100-benchmark">Code</a></td></tr>
</tbody></table>
</details>

<details open><summary>

### Single RTX 5090

</summary>

<table><thead><tr><th rowspan="2" align="left">Model / Training</th><th rowspan="2">GPUs</th><th rowspan="2">Seq /<br />Global Batch</th><th rowspan="2">Host<br />(GiB)</th><th rowspan="2">Predicted<br />Perf.</th><th colspan="3" scope="colgroup">Measured</th><th rowspan="2">Run</th></tr>
  <tr><th>GPU (GiB)</th><th>tok/s/GPU</th><th>TFLOP/s/GPU</th></tr></thead><tbody>
    <tr><td rowspan="2"><strong>Qwen3.5-9B</strong><br />Full Finetune</td><td rowspan="2" align="center">1 × RTX 5090</td>
      <td rowspan="2" align="right">8K / 64K</td><td align="right">128</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/memory.html">Memory Sweep</a></td><td align="right">14</td><td align="right"><strong>3,563</strong></td><td align="right">171.3</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-14gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full-14gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_9b_full_14gib.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">24</td><td align="right"><strong>3,646</strong></td><td align="right">175.3</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-9b-full/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_9b_full.py">Code</a></td></tr>
    <tr><td rowspan="3"><strong>Inkling-2-Mini</strong><br />LoRA</td><td rowspan="3" align="center">1 × RTX 5090</td>
      <td rowspan="2" align="right">8K / 64K</td><td align="right">64</td><td rowspan="2"><a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/memory.html">Memory Sweep</a></td><td align="right">8</td><td align="right"><strong>3,888</strong></td><td align="right">88.4</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora-8gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora-8gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/inkling2_mini_8gib.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">30</td><td align="right"><strong>4,357</strong></td><td align="right">99.1</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-lora/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/inkling2_mini_lora.py">Code</a></td></tr>
    <tr><td align="right">64K / 64K</td><td align="right">—</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/memory.html">Memory Sweep</a></td><td align="right">30</td><td align="right"><strong>2,869</strong></td><td align="right">89.7</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/inkling-2-mini-64k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/inkling2_mini_64k.py">Code</a></td></tr>
    <tr><td><strong>Qwen4-35B-A3B</strong><br />LoRA</td><td align="center">1 × RTX 5090</td>
      <td align="right">64K / 64K</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>4,704</strong></td><td align="right">70.2</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#64k-lora">Code</a></td></tr>
    <tr><td rowspan="2"><strong>Qwen4-35B-A3B</strong><br />Last two blocks</td><td rowspan="2" align="center">1 × RTX 5090</td>
      <td align="right">64K / 64K</td><td align="right">112</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>12,164</strong></td><td align="right">106.9</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#64k-last-two-blocks">Code</a></td></tr>
    <tr><td align="right">128K / 128K</td><td align="right">—</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/memory.html">Memory Sweep</a></td><td align="right">24</td><td align="right"><strong>12,197</strong></td><td align="right">108.3</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/pipeline/qwen4/README.md#128k-last-two-blocks">Code</a></td></tr>
    <tr><td><strong>Qwen3.6-27B</strong><br />LoRA</td><td align="center">1 × RTX 5090</td>
      <td align="right">64K / 64K</td><td align="right">128</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/memory.html">Memory Sweep</a></td><td align="right">30</td><td align="right"><strong>957</strong></td><td align="right">136.9</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen36-27b-64k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen36_27b_64k.py">Code</a></td></tr>
    <tr><td rowspan="6"><strong>Qwen3.5-35B-A3B</strong><br />LoRA</td><td rowspan="6" align="center">1 × RTX 5090</td>
      <td rowspan="4" align="right">8K / 64K</td><td align="right">128</td><td rowspan="4"><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-12gib/memory.html">Memory Sweep</a></td><td align="right">6</td><td align="right"><strong>5,076</strong></td><td align="right">64.5</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-6gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-6gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">8</td><td align="right"><strong>6,324</strong></td><td align="right">80.3</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-8gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-8gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">12</td><td align="right"><strong>6,653</strong></td><td align="right">84.5</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-12gib/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-12gib/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">—</td><td align="right">24</td><td align="right"><strong>6,889</strong></td><td align="right">87.5</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_lora.py">Code</a></td></tr>
    <tr><td align="right">32K / 32K</td><td align="right">—</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/memory.html">Memory Sweep</a></td><td align="right">12</td><td align="right"><strong>4,427</strong></td><td align="right">90.6</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-32k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_32k.py">Code</a></td></tr>
    <tr><td align="right">128K / 128K</td><td align="right">—</td><td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/memory.html">Memory Sweep</a></td><td align="right">28</td><td align="right"><strong>2,688</strong></td><td align="right">120.0</td>
      <td><a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/plans.html">Plan</a>&#160;·&#160;<a href="https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-128k/runtime.html">Runtime</a>&#160;·&#160;<a href="examples/client/qwen35_35b_128k.py">Code</a></td></tr>
</tbody></table>
</details>

## Install

Run setup on a Linux compute node with an NVIDIA driver and the CUDA toolkit (`nvcc`).

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
./scripts/setup.sh
source .venv/bin/activate
```

Setup installs the engine, training service, client and CPU planner. For a separate client or planning host, or an existing Conda environment, see the [installation guide](docs/install.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Documentation (Read the Docs)](https://localmotion.readthedocs.io/en/latest/) | Hosted user guides and Python API reference |
| [Installation](docs/install.md) | GPU training, client and CPU planner setup |
| [LocalMotion Pipeline](docs/python/phases.md) | Phase inputs, outputs and public APIs |
| [Context parallelism](docs/python/advanced/build/context-parallelism.md) | Split text and multimodal packs across GPUs and combine with data or expert parallelism |
| [Client guide](docs/python/client.md) | [Start a training service](docs/python/client.md#start-the-service), submit updates, validate batches and save checkpoints |
| [Multimodal inputs](docs/python/data.md#ordered-messages-with-images-and-video) | Check model support, combine text, images and video in messages, and size batches |
| [Data & training examples](docs/examples/client-training.md) | Dataset prep (UltraChat, FineWeb-Edu), custom batches, and 8-GPU pretraining |
| [Runnable examples](examples/README.md) | Qwen and GLM pipeline scripts, training client recipes, advanced workflows, and a custom extension |
| [Model catalog](docs/python/catalog.md) | Supported architectures and checkpoints, LoRA, and training objectives |
| [Advanced usage](docs/python/advanced/README.md) | Build policies, planning candidates, split updates, custom extensions and diagnostics |
| [Full documentation index](docs/README.md) | Architecture, engine APIs, C interface, and contributor reference |
