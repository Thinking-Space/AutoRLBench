# Sources and licenses

The single-GPU TRL/vLLM integration and experiment helpers are provided under
Apache-2.0 (LICENSE). The mathematical recipe follows the OPSD project at
https://github.com/siyan-zhao/OPSD, revision
ae7d2519e94920c4eb6206c0c26de46d9c50abae; its original source snapshot is not
vendored here. This is an independently implemented framework port.

The parser and robust utilities in vendor/ derive from OpenRS under Apache-2.0;
vendor/OpenRS-LICENSE retains the upstream license. Prompt construction is from
the same OpenRS experiment recipe. The dataset prepared at runtime is
nvidia/HelpSteer3, preference/validation, under CC-BY-4.0; attribution:
NVIDIA, HelpSteer3, https://huggingface.co/datasets/nvidia/HelpSteer3.
The model is Qwen/Qwen3.5-4B; its upstream LICENSE is included in prepared model
files. No pretrained weights are shipped with this task.
