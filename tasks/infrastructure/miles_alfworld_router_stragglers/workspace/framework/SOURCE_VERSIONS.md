# Framework source versions

- Official runtime image: `slimerl/slime:v0.3.2-cu129` (digest pinned in task.toml)
- Miles: `8f3614cc96ba0c8e24a079c1a940a8a7873e5c32`
- Megatron-LM: `37f91617b95c1ef4f01fc66210e502572ad97fda`
- SGLang overlay: `d218d6c7835307da50373f81704e61338b4e4847`
- Miles compatibility change shared by both arms: router readiness timeout 30s -> 180s; it is not the task defect.
- The defective workspace uses the cache-aware router and the configured absolute balance threshold from `router_threshold.txt`.
