# Rank placement across nodes

Build declares logical ranks and how they share model state. Measure assigns
each rank to a GPU and measures the collectives on that arrangement. When you
start training from a saved plan, Execute needs the same grouping of ranks by
host. The hostnames and GPU IDs can change between allocations.

## Compare two layouts on 16 GPUs

```python
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

flat = data_parallel(16)
two_replicas = data_parallel(16, ranks_per_replica=8)

candidates = BuildCandidates(
    microbatch_sizes=[65536],
    microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
    parallelism=[flat, two_replicas],
)
```

Both layouts assign a distinct share of each global batch to every rank.
For parameters above the storage sharding threshold, the layouts communicate
differently on two eight-GPU nodes.

| Layout | Weight all-gather and gradient reduce-scatter | Synchronization between replicas |
| --- | --- | --- |
| `data_parallel(16)` | One 16-rank group spans both nodes. | One replica holds the state. |
| `data_parallel(16, ranks_per_replica=8)` | Ranks 0–7 form one storage group and ranks 8–15 form another. Each fits on one node. | Eight pairs all-reduce matching gradient shards across nodes, beginning with (0, 8) and ending with (7, 15). |

For the second layout, `two_replicas.group("all_ranks").groups` gives the two
storage groups. The equivalent lower-level declaration is
`Parallelism.dp(ranks_per_replica=8, num_replicas=2, inputs=flat.inputs)`.
Each replica receives different training data. Gradients from both replicas
contribute to one optimizer update. [Parallelism and ownership](parallelism.md)

## Let the service place ranks

Start one node daemon per compute node in the same pool. Measure and Execute
select from the GPUs those daemons register. With two available eight-GPU
nodes, automatic placement keeps each eight-rank replica together. With
fragmented capacity it prefers available GPUs, so a replica can span nodes.
On a host with 16 free GPUs, both replicas can share that host. Select nodes
explicitly when the experiment requires one replica per physical node.

Measure records the participating logical ranks, their host grouping, the
message size and the measured collective duration. A 16-rank all-gather that
crosses nodes is measured on all 16 GPUs. Named link rates in Plan let you
compare assumptions about another interconnect. [Named cases and transfer rates](../planning.md#named-cases-and-transfer-rates)

```python
hardware = service.list_hardware().result()
print(hardware.summary())
```

The inventory lists the registered node IDs and each node's assigned GPUs.
Pass `progress=True` to Measure or Execute to see the chosen node and GPU
for each rank. To execute both layouts, pass `save_alternatives=True` to
`plan_training`. Inspect the saved names and use `plan_name` at execution
to select a layout. [Inspect or execute a saved plan](../planning.md#inspect-or-execute-a-saved-plan)

```python
from localmotion import load_plans

for name, plan in load_plans("plans.lm").items():
    ranks_per_replica = plan.settings["parallelism"]["ranks_per_replica"]
    print(name, ranks_per_replica, plan.settings["topology"])
```

For two node-local replicas, one entry contains ranks 0–7 and the other
contains ranks 8–15. Labels such as `node0` identify hosts within the
measurement and are portable across allocations. Build and CPU Plan can run on
the head node. Older plan catalogs expose the grouping through
`plan.for_rank(0).communication_info.topology`.
[Multi-node deployment](../deployment.md#multi-node-deployment-with-node-daemons)

## Pin individual ranks

Pass a list of `Resources` in **logical rank order**. This example pins ranks
0–7 to the eight devices on `node-0` and ranks 8–15 to the eight on `node-1`.
Use node IDs and device indexes from your service inventory.

```python
from localmotion_client import Resources

placement = [
    Resources(node=node, devices=[device])
    for node in ("node-0", "node-1")
    for device in range(8)
]

service.measure_training(
    "builds.lm", "measurements.lm", worker_resources=placement,
).result()

# After CPU planning, use the node IDs in the execution allocation.
training = service.create_training_client(
    plans="plans.lm", worker_resources=placement,
).result()
```

For a topology experiment, reverse the two loops to put even ranks on one
node and odd ranks on the other. Measure that mapping and execute its saved
plan with the same grouping. Automatic selection can reproduce the measured
grouping on different hosts. Explicit pins must fit that grouping. To pin a
rank to a node while allowing any GPU on that node, use
`Resources(node="node-0")`. An entry of `None` leaves that rank open.
[Compute resources](../compute-resources.md)
