# External Linux evaluation driver

The checked-in driver and security helpers are the portable implementation used
by the local `.claude/skills/cybertron-evaluate` orchestration. Credentials, model
aliases, remote task IDs and operator-specific orchestration remain local.

Build a fresh upload bundle with:

```sh
python3 skills/cybertron-evaluate/scripts/stage_trial.py TASK_PATH OUTPUT_DIRECTORY --level issue
```

The bundle contains the workspace, instruction, trusted prepare inputs and
runtime helpers and `task.env` from the task configuration. `evaluations/issue/verifier/prepare/` is staged only as
`environment/private/`; the verifier and oracle are never included. Supply a
private `env` file containing the driver variables documented at the top of
`scripts/driver.sh`.
Create `/workspace`, `/logs`, and
`/autorlbench/prepared` links, then run `bash driver.sh RUN_DIRECTORY prepare`
followed by `bash driver.sh RUN_DIRECTORY agent`.

The legacy `verifier` entry point exits 96 before reading credentials or exposing
scoring inputs. It previously ran agent-modified training code beside the oracle.
Use `autorlbench harbor-evaluate` with the reviewed isolated rerun adapter for
solution scoring. Do not invoke a generated `verifier_wrapper.sh` directly to
bypass this check; a separate verifier container alone does not isolate the
agent-modified code it executes.

The agent requires Landlock ABI 1 or newer (upstream Linux 5.13+) plus the
reviewed seccomp compatibility policy for ABI 1/2, a C compiler, `unshare`,
mount/PID/IPC/UTS namespace support, network namespaces and permission to set
up private mounts. It fails closed if these are unavailable. Image comparison
sources and Git histories are masked inside the
private namespace. Host temporary files and processes are hidden. A fresh chroot binds inputs and
the selected CLI installation to fixed names; the operator run/cache/CLI paths
never enter agent arguments, environment, symlink targets or standard stream
descriptors. CLI wrappers and links are rewritten in a private copy. The agent
receives only neutral symlink targets in prepared/workspace outputs. Prepared
dependencies are checked separately for comparison source copies and archives;
such inputs stop startup even when the original image has already been cleaned.
The agent
gets a fixed hostname and an explicit environment allowlist. `/etc` contains
only selected runtime configuration and neutral account/host records. All
capabilities are dropped before any agent executable starts. The allowlist
permits only this run's inputs and explicit CLI installations; tests, solutions,
the preparation directory and global caches remain denied even if cleanup fails.
The launcher handles cross-directory links/renames and file truncation. On an
older Landlock ABI, seccomp rejects path-based truncation and opaque namespace
or mount syscalls while preserving truncation through an explicitly allowed
writable file descriptor.
The launcher also requires seccomp filtering on Linux x86_64 or aarch64. Agent
processes may create IPv4/IPv6 sockets and anonymous UNIX stream socket pairs.
Named UNIX sockets, other socket families and datagram socket pairs are disabled
to prevent reaching host services outside the network namespace. `io_uring_setup`
returns `ENOSYS`, allowing runtimes to fall back to ordinary system calls. Tools
requiring named UNIX sockets need a TCP loopback mode; isolation is never relaxed
automatically. The private IPC namespace isolates System V shared memory and
message queues between trials. `/proc/self/exe` remains available as a link for
Node; process files such as `mountinfo`, `cmdline`, `environ` and `maps` cannot be
read. CUDA gets only its driver subtree and selected global CPU/memory entries.
Tools requiring readable per-process `/proc` files may be incompatible. Every
run checks the selected CLI's `--version` and, if installed, Torch import and
`torch.cuda.device_count()` inside the final sandbox; incompatibility exits 96
before the agent starts. These checks do not certify full GPU workloads.
Only fixed runtime roots under `/opt` are exposed. Trial storage inside exposed
system runtime trees, and system wrappers/symlinks that reveal private host paths,
are rejected. Absolute CLI dependencies outside the copied installation or runtime allowlist
require portable repackaging; failed checks do not relax isolation.

`filesystem-isolation.json` and `network-isolation.json` record probes executed
inside the same namespace and Landlock rules as the agent. Preserve these with
the trial logs. The network namespace has loopback only. A private descriptor
connects a trusted loopback relay to a host broker that forwards only inference
routes to the configured model endpoints. The agent cannot connect to the
platform proxy, public hosts or the host network. The broker refuses redirects,
arbitrary proxy destinations and server-side web-search tools. Probes verify this
boundary before starting each agent.
Requests cannot add alternate model lists or fallbacks, or invoke a provider-stored
prompt whose tools and context are absent from the inspected request.

Existing local orchestration now copies the public driver and repository runtime
helpers for every trial. Do not copy an old private `driver.sh` or rely on a
preinstalled `llrun`: the driver compiles the reviewed launcher on each run.
Deployments must validate the required namespace permissions and GPU/library
access before using their scores. The launcher uses the kernel new mount API
and an existing privileged mount namespace rather than `unshare --mount-proc`;
this avoids container AppArmor failure while keeping the child mount namespace
private. No remote infrastructure is changed by this implementation.
The network namespace is created only after chroot in a nested user namespace,
where loopback can be enabled without granting the outer container
`CAP_NET_ADMIN`; the trusted relay remains the sole reachable endpoint.
