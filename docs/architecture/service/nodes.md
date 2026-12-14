# Node registration and control

A node daemon registers an operator-assigned machine with the [service](README.md)
and keeps that membership alive over outbound requests. This page describes the
protocol between them.

## Join algorithm

1. The node daemon takes its node and device ownership locks and probes its
   assigned resources. If its journal names an earlier incarnation, it sends
   `Reconcile` for it: holding the locks shows that incarnation's children have
   exited.
2. It journals its own incarnation, then sends a bounded `Join` to the
   configured service URL: the protocol version, a fresh process incarnation,
   its hardware (including the stable node ID and pool), installed component
   packages, an optional worker address, and the previous membership scope when
   it has one. A `Join` whose version differs from the service's is refused.
3. The service checks that the credential authorizes that node ID and pool. It
   refuses a join that would replace a live membership, or an earlier one that
   is not reconciled. A node daemon cannot evict another process by registering
   its name.
4. `Joined` returns the membership scope (controller incarnation and membership
   ID) and the heartbeat, lease and poll durations. The node becomes an entry in
   the registry that hardware listings read. Joining reserves no resources.
5. The node daemon sends heartbeats, polls for commands and returns receipts,
   all over outbound requests; the service opens no connection to it.

A hostname is display/contact information, not node identity. The service's
trust policy binds credentials to identities. Client and node credentials have
different permissions: a client cannot register hardware, and a node daemon cannot
submit another user's training requests. TLS verifies the service identity;
Internet connections do not use plaintext bearer credentials.

An expired membership cannot become live again through a late heartbeat. A new
membership requires reconciliation and confirmed cleanup of the old one. A
controller restart changes its incarnation and cannot continue old assignments.

## Registry

The registry combines observed capacity, membership liveness and confirmed
resource claims. It records each node's devices with their IDs, types and
capacities, its CPU and host limits, its installed packages and its optional
worker address. Hardware listings show registered node daemons alongside the
service's own host; preview and creation select from either the service's local
host or registered node daemons (never mixing both in one run).

## Outbound HTTP control

Every exchange is one bounded request from the node daemon, over HTTPS unless
the service is on a loopback address. TLS must verify the service's certificate
and hostname.

The daemon reuses its registration connection for command polling. It keeps one
poll pending. The service answers when a command arrives or the poll expires.
Heartbeats and command receipts use separate connections, so the daemon can
renew its membership while waiting for work. The node
daemon's request timeout must exceed the poll duration, and so must any proxy's
([RFC 6202](https://www.rfc-editor.org/rfc/rfc6202) describes long polling
behind intermediaries). The registry bounds the commands pending per node and in
all, with room for one stop beyond each bound.

The membership state machine (`NodeRegistry`) is independent of the HTTP
transport.

## Message contract

| Exchange | Meaning |
| --- | --- |
| `Join` / `Joined` | Authenticate and establish one versioned membership |
| `Heartbeat` / `Acknowledged` | Renew the lease and report the active assignment IDs |
| `Poll` / `Command` or `Acknowledged` | Deliver the next command over the node daemon's outbound request, or report which receipts the service has retired |
| `Receipt` / `Acknowledged` | Return one command's result |
| `Leave` / `Acknowledged` | End the membership after local cleanup, releasing its claims |
| `Reconcile` / `Reconcile` | Confirm that a journaled earlier incarnation's children have exited |

The daemon accepts five commands.

- `claim` reserves host memory and memory on the named devices. Rank 0 can
  also request a TCP port for rendezvous.
- `phase` downloads preparation inputs, runs `build`, `measurement`, or `communicate`
  on the claimed device, and uploads verified outputs and logs.
- `worker` launches the installed `localmotion.training.worker.bootstrap` process
  with its startup files. The daemon opens two persistent connections for this
  rank during startup. One receives commands and input files. The other returns
  replies, results and traces. A pending receive leaves the send connection free.
- `prefetch` lets a running worker's daemon download and verify input files for
  a queued call. Each rank retains at most one upcoming batch. Staging can fetch
  a file on demand if its verified copy is unavailable.
- `stop` stops any owned child process, releases the assignment's claimed
  resources, and removes assignment scratch.

The node daemon refuses any other operation. Commands name installed modules
only; they carry no shell command, arbitrary import or executable.

Assignment-scoped HTTP routes (`/v1/nodes/assignments/<assignment>/files/<id>`,
`/uploads/<slot>`, and `/stream/down|up`) authenticate with the node token plus
the live membership ID and enforce per-assignment SHA-256 checksums, path
prefixes, and byte/file envelopes. When a node's lease expires or its membership
is fenced, the registry immediately closes its relay channels so blocked worker
reads fail without hanging.

When the controller supports numbered worker streams, each direction has its
own sequence starting at 1. The daemon retries a transient HTTPS failure using
the same sequence. A repeated downlink poll receives the same bytes. A repeated
uplink write acknowledges the bytes already accepted, even if the controller
has since consumed them. The next sequence releases the previous receipt. If
delivery remains uncertain, the run stops. Its history retains the records for
all confirmed updates.

During orderly shutdown the daemon closes the command side of the worker's
socket first. The reply side stays open for the final response. If the
controller closes the relay before the daemon sends its empty end-of-stream
marker, the controller can still acknowledge that marker or its exact retry
for the live assignment. The closed relay rejects further payloads. A partial
message at the end of either stream is an error.

Each command and receipt carries the membership scope and a sequence, and a
command names its assignment. A command's payload is immutable. Late or
incorrectly scoped messages are rejected.

A claim for an assignment that already exists is refused rather than enqueued
again; its recorded receipt is the answer. A receipt cannot change once
recorded. Receipt retention is bounded by explicit acknowledgement and
retirement, and an assignment ID stays known, so a reused one is rejected rather
than interpreted as new. This deduplication applies within a live membership.

---

Previous: [Service and node daemons](README.md) ·
[Architecture index](../README.md) ·
Next: [Assignments and recovery](execution.md)
