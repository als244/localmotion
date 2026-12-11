# Qwen4 text training reference

The reference loads one decoder layer of the published Qwen4-35B-A3B checkpoint at a time. Transformers 5.26.0 supplies the text decoder, attention, DeltaNet, Engram hashes and routed experts. For LoRA, explicit PyTorch linear operations apply the exported adapter factors to the dense projections and both routed expert banks. The harness uses rank 16, alpha 16 and zero weight decay.

Use a flat PyTorch tensor of tokenizer IDs. An update with four 32,768-token documents needs at least 131,073 IDs. Document boundaries, shifted targets and loss normalization are identical in the public run and the reference. The final loss is evaluated on the same batch after the last nonzero learning-rate update.

Run the following from the LocalMotion checkout, with the checkpoint-matched Transformers on the reference Python path. Set `tokens`, `model` and `output` to local paths.

```bash
for mode in lora last-two; do
    lr=.0003
    if [ "$mode" = last-two ]; then lr=.00005; fi
    work="$output/$mode"
    common=(--model "$model" --output "$work" --mode "$mode" --length 2304)
    python -m qualification.reference.training.qwen4.public build "${common[@]}"
    python -m qualification.reference.training.qwen4.public prepare "${common[@]}"
    python -m qualification.reference.training.qwen4.public run "${common[@]}" \
        --tokens "$tokens" --lr "$lr" --updates 2 --snapshots
    python -m qualification.reference.training.qwen4.reference \
        --model "$model" --initial "$work/initial" --public "$work" \
        --tokens "$tokens" --length 2304 --updates 2 --lr "$lr" \
        --output "$work/upstream"
done
```

The LoRA case trains 520 adapter tensors throughout all 40 blocks. The
reference splits packed Q/K/V/Z and shared MLP gate/up factors and uses
the same gate/up A and down B for each routed expert in a layer. The
partial-training case uses the same 39 trainable base tensors in blocks
38 and 39 as the 64K and 128K pipeline variants. Both modes freeze every
MoE router projection and sparse-attention indexer. The partial-training
case updates both final shared-expert gates. The manifest identifies
trainable weights, including FP32 parameters that serve as their own
masters. The comparison checks gradient availability against every saved
AdamW binding. [Pipeline example](../../../../examples/pipeline/qwen4/README.md#64k-last-two-blocks)

The GPU reference holds the frozen Engram shards on the host, stores layer boundaries on the host and recomputes each layer for backward. Vocabulary projections run in 64-token tiles. Beyond 4,096 tokens the harness also tiles sparse attention queries, carries the differentiable DeltaNet state across tiles and checkpoints the expert calls. Each attention query still uses its complete document history.

`reference.json` records losses and aggregate gradient, first-moment, second-moment and cumulative master-update agreement. `tensors-*.json` records each parameter separately. Gradients come from successive FP32 first moments before Adam normalization. To reduce output storage for longer sequences, use `public run --match-initial PATH`. The harness verifies the committed rank archive in the local service store, checks the whole initial export against the supplied weights and saves up to 4,096 evenly spaced entries per tensor at each update. Sampling reads the archive in place. Use the same initial export for the reference. The default `--snapshots` comparison includes every element.

The default reference follows eager Transformers routing. `--router-dtype float32 --stable-selection` evaluates top-k logits in FP32, normalizes the selected experts, sums their weighted outputs in FP32 and uses upstream's stable sparse-index tie order, matching the workload conventions. Long GPU runs use Transformers' grouped linear implementation for those expert projections. For a full-checkpoint FP32 control, `python -m qualification.reference.training.qwen4.paired` takes `--model`, `--initial`, `--tokens` and `--output`. It streams both implementations through CPU memory and uses a short document by default. The CPU control and the compiled BF16 comparison have separate evidence files.

Use `reference --implementation workload-eager` to compare the compiled service with ordinary autograd over the workload's own operators. This additional diagnostic shares the production operators and helps locate differences between eager and compiled execution.

Check the saved FP32 or BF16 comparisons for both training modes from the LocalMotion checkout. The command checks every reported gradient, master update and moment against the project tolerances, including each aggregate and the final loss. It exits with a failing status if a case misses a threshold or lacks comparison data.

```bash
python -m qualification.reference.training.qwen4.compare \
    "$output/lora/upstream" "$output/last-two/upstream"
```
