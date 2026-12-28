# Service deployment

A client connects to one endpoint. The operator supplies compute, credentials and
storage; client training scripts need only the endpoint and their training
settings. See [Compute resources](compute-resources.md) for inventory, preview
and optional hardware selection.

## Start a local service

Install the engine and required component packages on the compute host. With
the service credential in `LOCALMOTION_TOKEN`:

```python
from localmotion.server import Allocation, Server

server = Server(
    service_root="/local-ssd/localmotion/runs",
    model_root="/models",
    allocation=Allocation.from_environment(pool="lab"),
)
server.serve(host="127.0.0.1", port=8000)
```

Omit `model_root` if there is no existing checkpoint directory. Omit `allocation`
to use assigned resources from the current environment and pool `"default"`.
`Allocation.from_environment()` consumes a supplied local machine or single-node
Slurm step; it does not request capacity. Multiple assigned devices on that host
can serve one distributed run.

The laptop needs only `localmotion-client`. Connect using the same credential:

```python
from localmotion_client import SSH, ServiceClient

service = ServiceClient(ssh=SSH(host="service-host", server_port=8000))
print(service.list_hardware().result().summary())
```

`service-host` is the service's SSH alias. It is not a worker list. Direct HTTPS
uses `ServiceClient("https://training.example.org")` instead. The same training
scripts work through either connection.

## Hardware for each phase

Build can capture every logical rank on the same device. Its compute capability
and toolchain must match those used for measurement. Measure records compute, memory, and
communication on the target GPU topology. Plan needs CPU workers and a
compatible workload package. Execute needs GPUs that satisfy a saved plan's
memory and topology requirements.

Each Execute worker defaults to `OMP_NUM_THREADS=1` to reduce CPU overhead
during weight initialization. To override it, set `OMP_NUM_THREADS` in the
environment of the local service or node daemon before startup.

Phases can share a working directory or transfer `builds.lm`, `measurements.lm` and
`plans.lm` as each file becomes available. For a complete example, see
[Qwen3-30B-A3B pretraining](../../examples/qwen-pretraining.md).

## Storage and deployment controls

| Setting | Purpose |
| --- | --- |
| `service_root` | Mutable sessions, request outcomes, Plans, reports and checkpoints; preserve it across service restarts |
| `model_root` | Optional existing frozen checkpoints; separate from mutable run storage |
| `cache_root` | Temporary preparation/worker staging; defaults to `.cache` under `service_root`; use local SSD |
| `workload_packages` | Installed component packages; omission enables the supplied workloads when installed |
| `allocation` | Already assigned environment and optional pool name |
| `authentication` | Explicit owner credentials instead of the default `LOCALMOTION_TOKEN` owner |
| `limits` | `ServerLimits` for concurrency, host accounting, scratch, artifacts and request I/O |
| `host`, `port`, `tls` | Listener configuration passed to `serve()` or `start()` |

Datasets remain client-owned. `model_root` neither locates datasets nor stores
training outputs. Deployment limits are accounting envelopes, not OS quotas or
changes to a client's execution/spill budget. Incomplete uploads expire after
24 hours without a verified chunk by default (`ServerLimits.upload_ttl_seconds`);
saved artifacts do not expire under this policy.

`ServerLimits.request_timeout`, 120 seconds by default, bounds one HTTP
exchange. An artifact download is the exception: each block it sends has
the whole timeout, so a download of any size completes while it keeps
moving, and one whose reader stalls that long is cut. Uploads are sent in
chunks, one exchange each.

`ServerLimits.creation` holds one creation's envelopes. Its
`max_preparation_files`, 65,536 by default, bounds the entries of a
preparation's working directory, measurement cache included: workers whose
programs differ keep one cache entry per worker and task, so the count grows
with both. A preparation beyond an envelope fails with the envelope named, and
its directory is removed without being published.

Its `worker_startup_seconds`, 1,800 by default, is how long a started training
worker may take to report ready. A worker binds its Plans and loads the run's
model values in that time, so a large checkpoint on slow storage needs more.
A worker that exits is reported immediately. Check the failing rank and
startup phase first. When available, the error includes an exit code or
signal and a short excerpt from the worker's standard error. Increasing the
timeout only helps a worker that is still loading.
To change either envelope, replace it on the default limits:

```python
from dataclasses import replace
from localmotion.server import ServerLimits

defaults = ServerLimits()
limits = ServerLimits(creation=replace(defaults.creation, worker_startup_seconds=3600))
```

For a directly reachable listener, pass a server TLS context:

```python
import ssl

tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
tls.load_cert_chain("/etc/localmotion/server.crt", "/etc/localmotion/server.key")
server.serve(host="0.0.0.0", port=8443, tls=tls)
```

Use a certificate trusted by clients for the endpoint's hostname. A private CA
can be supplied through the client's `ssl_context`. Each example starts the
listener once; choose the loopback/SSH or direct TLS deployment.

`server.start(...)` embeds a background listener; `server.address` reports its
address. `server.close()` stops owned work and retains persistent artifacts.
Closing a client connection does not stop accepted work. See
[failure handling](failures.md) for run recovery.

### Service limits for the distributed pipeline examples

The Qwen3-30B and GLM examples used 64 GiB of preparation host memory,
64 GiB of preparation disk and 192 GiB of temporary disk. Set these limits
on the service that handles Measure and Execute. Plan sets the per-rank
training budgets separately.

```python
from dataclasses import replace
from localmotion.server import Server, ServerLimits

limits = ServerLimits()
limits = replace(
    limits,
    temporary_disk_bytes=192 << 30,
    creation=replace(
        limits.creation,
        preparation_host_bytes=64 << 30,
        preparation_disk_bytes=64 << 30,
    ),
)
Server(service_root="runs/service", limits=limits).serve()
```

For the GLM example's two-update profiler capture, the benchmark also set
`limits.creation.profiler` to 2 GiB of host memory (`host_bytes`), 3 GiB of
disk (`disk_bytes`) per worker, and 240 seconds to finalize (`finish_seconds`).
On one node, each captured worker reserves that disk allowance twice, once for
Nsight's working files and once for the downloadable report. At 3 GiB per
worker, the default rank-zero capture reserves 6 GiB of temporary disk.
With `--profile-ranks all`, eight captures together reserve 48 GiB.

The Qwen3.6-35B full fine-tuning example measures and runs 128K sequences
on one eight-GPU node. For its two-update Nsight capture, the service used
`temporary_disk_bytes=512 << 30` and these profiler limits. Apply them to
the limits above before starting the service.

```python
limits = replace(
    limits,
    temporary_disk_bytes=512 << 30,
    creation=replace(
        limits.creation,
        profiler=replace(
            limits.creation.profiler,
            host_bytes=2 << 30,
            disk_bytes=16 << 30,
            finish_seconds=330,
        ),
    ),
)
```

With `--profile`, the rank-zero capture reserves 32 GiB of temporary disk
in addition to preparation and runtime storage. With
`--profile --profile-ranks all`, eight captures reserve a combined 256 GiB.
Omit `--profile` to collect the Runtime report alone.

The Qwen3.8-2.4T-A95B-FP8 LoRA example uses four eight-GPU nodes.
For Measure, set `max_nodes=4`, `remote_worker_slots=32`, 64 GiB of
preparation host memory, 128 GiB of preparation disk and 384 GiB of
temporary disk. Execute records Runtime on all 32 ranks. With `--profile`,
the example also runs one Nsight collector per node on ranks 0, 8, 16
and 24. Profiling all eight GPUs on each node can exhaust host memory
even when the spill pool fits.

For this workload's long captures, the following example raises the host
allowance from the service default of 1 GiB to 24 GiB per selected collector
and reserves 32 GiB of scratch disk per collector. Budget this RAM separately
from the 112 GiB spill pool per rank. Leave room for the operating system and
file cache. These reservations do not cap Nsight's actual memory usage.

```python
limits = ServerLimits()
limits = replace(
    limits,
    max_nodes=4,
    remote_worker_slots=32,
    temporary_disk_bytes=512 << 30,
    creation=replace(
        limits.creation,
        preparation_host_bytes=64 << 30,
        preparation_disk_bytes=64 << 30,
        profiler=replace(
            limits.creation.profiler,
            host_bytes=24 << 30,
            disk_bytes=32 << 30,
            finish_seconds=360,
        ),
    ),
)
```

## Checkpoint lookup and component packages

For an unpinned `Model.from_pretrained("Qwen/Qwen3.5-9B")`, the server looks for
`model_root/Qwen/Qwen3.5-9B` or `model_root/Qwen3.5-9B`. Distinct matches are an
error. A match records the absolute path, checks the architecture and pins local
shard metadata. Set `verify_checksums=True` to verify full weight contents.
[Checkpoint verification](components.md#pretrained-model-resolution)

A missing match uses
the installed reference resolver. Explicit revisions and already resolved
configurations retain their exact source; lookup never substitutes a local
directory for an explicitly pinned remote revision.

An explicit `workload_packages` list replaces the defaults. List only installed
packages and include every [extension package](writing-extensions.md) whose
components clients use. Omitting it enables the supplied workloads when installed; it does not
discover unrelated extension packages.

## Multi-node deployment with node daemons

To span multiple compute machines (including heterogeneous GPUs or a CPU-only
coordinating service driving remote compute nodes), start `Server` with
`Allocation.controller()` and `node_authentication=NodeTokens(...)` over TLS,
and run one `NodeDaemon` on each participating compute node (including the
service host itself if it also contributes GPUs). Every machine in a multi-node
run is driven uniformly through its `NodeDaemon`, while clients connect to the
same `Server` endpoint using the same `ServiceClient` API.

Each daemon opens an outbound HTTPS connection when it registers. Heartbeats
and command receipts use independent connections so a waiting command cannot
delay either. When a rank starts, its daemon opens a persistent receive channel
for commands and a send channel for replies. Input files and results can use
the corresponding channel between messages. Collective traffic flows directly
between training ranks through the distributed backend.

`ServerLimits(max_nodes=16, remote_worker_slots=128)` budgets the controller
for 16 eight-GPU nodes. Each remote worker slot reserves two relay connections.
By default the controller budgets eight slots per configured node. The client
and node-management exchanges have additional capacity.

### 1. Start the coordinating service with node credentials and TLS

```python
import os, ssl
from localmotion.server import Allocation, BearerTokens, NodeAccess, NodeTokens, Server

tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
tls.load_cert_chain("/etc/localmotion/server.crt", "/etc/localmotion/server.key")

server = Server(
    service_root="/local-ssd/localmotion/runs",
    allocation=Allocation.controller(),
    authentication=BearerTokens({os.environ["LOCALMOTION_TOKEN"]: "owner"}),
    node_authentication=NodeTokens({
        os.environ["NODE_0_TOKEN"]: NodeAccess("node-0", "lab"),
        os.environ["NODE_1_TOKEN"]: NodeAccess("node-1", "lab"),
    }),
)
server.serve(host="0.0.0.0", port=8443, tls=tls)
```

Each node credential is distinct from client credentials and authorizes only
its assigned `(node_id, pool)`.

### 2. Start one `NodeDaemon` per compute node

On each GPU compute node, start `NodeDaemon` with the service HTTPS URL, its
node credential, an optional local `checkpoint_root` (for fast host-local shard
caching without requiring a shared filesystem), and `worker_address` set to the
IP/interface reachable by peer workers for direct NCCL/Gloo collectives:

```python
import os, ssl
from localmotion.server import NodeDaemon

tls = ssl.create_default_context(cafile="/etc/localmotion/ca.crt")
daemon = NodeDaemon(
    os.environ["LOCALMOTION_URL"],
    node_id=os.environ["NODE_ID"],
    work_root="/local-ssd/localmotion/daemon",
    checkpoint_root="/local-ssd/localmotion/checkpoints",
    token=os.environ["NODE_TOKEN"],
    pool="lab",
    worker_address=os.environ["WORKER_ADDR"],
    ssl_context=tls,
)
daemon.serve()
```

When nodes communicate over a dedicated interconnect or point-to-point NIC, set
`NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` in the daemon's environment so
worker collectives bind to that interface.

To try different NCCL tuning with a saved plan, set `NCCL_CTA_POLICY`,
`NCCL_MIN_CTAS`, `NCCL_MAX_CTAS`, `NCCL_ALGO` or `NCCL_PROTO` consistently
on the participating daemons before starting workers. Rank 0 logs one startup
warning with the saved and live values when they differ. The plan's predicted
times use the original measurements. Measure communication and compute overlap
again when choosing a schedule for the new settings.

### Multi-node Slurm recipe

Save the Python examples above as `serve_multinode.py` and `run_node_daemon.py` on a shared filesystem. Start the controller in the background on the login node. Set `LOCALMOTION_URL` to its HTTPS endpoint using the name on its certificate. Supply the client credential and the two node credentials from the controller example in the submitting environment.

```bash
export LOCALMOTION_URL=https://login.example.org:8443
python serve_multinode.py > controller.log 2>&1 &
sbatch workers.slurm
```

Save the allocation script below as `workers.slurm`. Each Slurm task starts one daemon for its node’s GPUs. The example uses routable hostnames for the worker network. Set `WORKER_ADDR` to the appropriate interface address on clusters with a dedicated interconnect.

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

srun --ntasks-per-node=1 bash -c '
  export NODE_ID="node-${SLURM_NODEID}"
  token_variable="NODE_${SLURM_NODEID}_TOKEN"
  export NODE_TOKEN="${!token_variable}"
  export WORKER_ADDR="$(hostname -f)"
  exec python run_node_daemon.py
'
```

Use `ServiceClient(os.environ["LOCALMOTION_URL"], ssl_context=tls)` from the application,
where `tls = ssl.create_default_context(cafile="/etc/localmotion/ca.crt")`.
The controller can stay running between measurement and execution allocations.
The Qwen pipeline uses the same service URL for Measure and Execute. For the
sixteen-rank recipe, register two nodes with eight GPUs each.
[Qwen benchmark configurations](../../../examples/pipeline/qwen30b/README.md#sixteen-gpus)

See [Service and node daemons](../../architecture/service/README.md) for the
registration protocol, relay channels, and fault/reconciliation guarantees.
