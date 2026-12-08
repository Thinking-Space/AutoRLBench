# Third-party notices

- `alfworld_adapter/upstream_tw.py` is attributed to the ALFWorld/ATOD implementation lineage at ATOD commit `efa992344bd23dda09aab44afbcedb3d2f3156b4`. ATOD is Apache-2.0; the full Apache license text is included as `ATOD_LICENSE`.
- ALFWorld is MIT-licensed. Its MIT license text is included as `ALFWORLD-MIT-LICENSE`. The task uses the public ALFWorld 0.4.2 package and the pinned ALFWorld game archives.
- TextWorld is MIT-licensed and is installed as a pinned runtime dependency; its source is not vendored here.
- `fast-downward-textworld` is a separately installed runtime dependency. ALFWorld documents the Fast Downward component used by its PDDL games as GPL-3.0. It is fetched by the prepare stage, not vendored in this workspace.
- `upstream_prompt.py` and `upstream_projection.py` retain their NTU / verl-agent (GiGPO) Apache-2.0 copyright and license headers.
- The Miles and Megatron-LM source snapshots retain their upstream LICENSE files under `framework/`.

The task's own code is Apache-2.0. Third-party components and runtime dependencies remain under their respective upstream licenses.
