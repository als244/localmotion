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
preparation's working directory, profiling cache included: workers whose
programs differ keep one cache entry per worker and task, so the count grows
with both. A preparation beyond an envelope fails with the envelope named, and
its directory is removed without being published.

Its `worker_startup_seconds`, 1,800 by default, is how long a started training
worker may take to report ready. A worker binds its Plans and loads the run's
model values in that time, so a large checkpoint on slow storage needs more.
A worker that exits is reported at once; the wait bounds only one that hangs.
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

## Checkpoint lookup and component packages

For an unpinned `Model.from_pretrained("Qwen/Qwen3.5-9B")`, the server looks for
`model_root/Qwen/Qwen3.5-9B` or `model_root/Qwen3.5-9B`. Distinct matches are an
error. A match uses the installed checkpoint reader, validates architecture and
contents, and records the absolute source and content checksums in resolved
settings. It never writes to that checkpoint directory. A missing match uses
the installed reference resolver. Explicit revisions and already resolved
configurations retain their exact source; lookup never substitutes a local
directory for an explicitly pinned remote revision.

An explicit `workload_packages` list replaces the defaults. List only installed
packages and include every [extension package](writing-extensions.md) whose
components clients use. Omitting it enables the supplied workloads when installed; it does not
discover unrelated extension packages.

## Multi-node deployment with node daemons

To span multiple machines (including heterogeneous GPUs or a CPU-only service
host coordinating remote GPU servers), enable `node_authentication` on the
`Server` over TLS and run one `NodeDaemon` on each participating compute host.
Every machine in a multi-node run is driven uniformly through its `NodeDaemon`;
if the service host also contributes GPUs, hide them from the service process
(`CUDA_VISIBLE_DEVICES=""`) and run a local `NodeDaemon` alongside it.

### 1. Start the service with node credentials and TLS

```python
import os, ssl
from localmotion.orchestration.nodes.authentication import NodeAccess, NodeTokens
from localmotion.server import Allocation, BearerTokens, Server

tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
tls.load_cert_chain("/etc/localmotion/server.crt", "/etc/localmotion/server.key")

server = Server(
    service_root="/local-ssd/localmotion/runs",
    allocation=Allocation(pool="lab", environment={**os.environ, "CUDA_VISIBLE_DEVICES": ""}),
    authentication=BearerTokens({os.environ["LOCALMOTION_TOKEN"]: "owner"}),
    node_authentication=NodeTokens({
        os.environ["NODE_A_TOKEN"]: NodeAccess("node-a", "lab"),
        os.environ["NODE_B_TOKEN"]: NodeAccess("node-b", "lab"),
    }),
)
server.serve(host="0.0.0.0", port=8443, tls=tls)
```

Each node credential is distinct from client credentials and authorizes only
its assigned `(node_id, pool)`.

### 2. Start one `NodeDaemon` per compute machine

On each GPU host, start `NodeDaemon` with the service HTTPS URL, its node
credential, an optional local `checkpoint_root` (for fast host-local shard
caching without requiring a shared filesystem), and `worker_address` set to the
IP/interface reachable by peer workers for direct NCCL/Gloo collectives:

```python
import os, ssl
from localmotion.orchestration.nodes.daemon import NodeDaemon

tls = ssl.create_default_context(cafile="/etc/localmotion/ca.crt")
daemon = NodeDaemon(
    "https://service-host:8443",
    node_id="node-a",
    work_root="/local-ssd/localmotion/daemon",
    checkpoint_root="/local-ssd/localmotion/checkpoints",
    token=os.environ["NODE_A_TOKEN"],
    pool="lab",
    worker_address="192.168.50.23",  # Address peers use for direct NCCL/Gloo collectives
    ssl_context=tls,
)
daemon.serve()
```

When nodes communicate over a dedicated interconnect or point-to-point NIC, set
`NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` in the daemon's environment so
worker collectives bind to that interface.

### Multi-node Slurm recipe

Inside an existing multi-node Slurm allocation (`salloc` / `sbatch`), start the
service once on the head node and launch one `NodeDaemon` per allocated node
with `srun --ntasks-per-node=1` (no SSH host lists required):

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

# 1. Start the service on the first allocated node with TLS and per-node tokens.
python serve_multinode.py &
SERVICE_PID=$!

# 2. Launch one NodeDaemon per allocated node; each discovers its own Slurm GPUs.
srun --ntasks-per-node=1 bash -c '
  export NODE_ID="node-${SLURM_NODEID}"
  export WORKER_ADDR="$(hostname -I | awk "{print \$1}")"
  python run_node_daemon.py
'

wait "$SERVICE_PID"
```

See [Service and node daemons](../../architecture/service/README.md) for the
registration protocol, relay channels, and fault/reconciliation guarantees.
