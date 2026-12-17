---
pipeline_tag: text-generation
base_model:
- Qwen/Qwen4-35B-A3B
license: apache-2.0
library_name: Model Optimizer
tags:
- nvidia
- ModelOpt
- Qwen4
- quantized
- FP4
- fp4
---

# Model Overview

## Description:
The NVIDIA Qwen4-35B-NVFP4 model is the quantized version of Alibaba's Qwen4-35B-A3B model, which is an auto-regressive language model that uses an optimized transformer architecture. For more information, please check [here](https://huggingface.co/Qwen/Qwen4-35B-A3B). The NVIDIA Qwen4-35B-NVFP4 model is quantized with [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer).

This model is ready for commercial or non-commercial use. <br>

## Third-Party Community Consideration
This model is not owned or developed by NVIDIA. This model has been developed and built to a third-party's requirements for this application and use case; see link to Non-NVIDIA [(Qwen4-35B-A3B) Model Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) from Qwen.

### License/Terms of Use:
**GOVERNING DOWNLOAD TERMS:** Use of the model is governed by the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

### Deployment Geography:
Global <br>

### Use Case: <br>
Developers looking to take off-the-shelf, pre-quantized models for deployment in AI Agent systems, chatbots, RAG systems, and other AI-powered applications. <br>

## References
NVIDIA Model Optimizer: https://github.com/NVIDIA/Model-Optimizer

## Model Architecture:
**Architecture Type:** Transformer <br>
**Network Architecture:** Other: Mixture Of Experts <br>
**Base model:** Qwen4-35B-A3B <br>

## Input:
**Input Type(s):** Text and images <br>
**Input Format(s):** Prompts with optional images <br>
**Other Properties Related to Input:** Context length up to 1,048,576 <br>

## Output:
**Output Type(s):** Text <br>
**Output Format:** String <br>
**Output Parameters:** One-Dimensional (1D): Sequences <br>
**Other Properties Related to Output:** Generated text sequences. Context length up to 1,048,576 tokens. <br>

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions. <br>

## Software Integration:
**Runtime Engine(s):** <br>
* vLLM <br>
* SGLang <br>

**Supported Hardware Microarchitecture Compatibility:** <br>
* NVIDIA Blackwell <br>

**Supported Operating System(s):** <br>
* Linux <br>

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.

## Post Training Quantization

NVIDIA Model Optimizer quantizes the routed MoE expert weights and activations to NVFP4 (W4A4). The 20.5B-parameter n-gram embedding table uses FP8 E4M3 weights with one scale shared across 128 shards. The remaining floating-point weights use BF16. The checkpoint occupies 46.88 GB, compared with 113.65 GB for BF16.

## Usage

Use a [vLLM](https://github.com/vllm-project/vllm) build with Qwen4 and ModelOpt mixed-precision support. The evaluation used four NVIDIA GB300 GPUs with expert parallelism, a BF16 KV cache and no multi-token prediction.

```sh
vllm serve nvidia/Qwen4-35B-NVFP4 --data-parallel-size 4 --enable-expert-parallel --max-model-len 393216
```

To serve this checkpoint with [SGLang](https://github.com/sgl-project/sglang), you can start the latest nightly docker `lmsysorg/sglang:dev-cu13` and run the sample command below. SGLang reads the mixed-precision settings from the checkpoint, so no `--quantization` flag is needed.

```sh
sglang serve --model-path nvidia/Qwen4-35B-A3B-NVFP4 --tp 1 --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4
```

This command was tested on one NVIDIA GB300 GPU with `lmsysorg/sglang:nightly-dev-cu13-20261214-42783e2d`; `--tp 2` also works.

## Evaluation

Mean scores (%), higher is better. Terminal-Bench 2.1 measures terminal-based agent tasks; MMMU-Pro measures multimodal reasoning.

<table>
  <tr>
    <td><strong>Precision</strong></td>
    <td><strong>GPQA Diamond</strong></td>
    <td><strong>AA-LCR</strong></td>
    <td><strong>IFBench</strong></td>
    <td><strong>SciCode</strong></td>
    <td><strong>Terminal-Bench 2.1</strong></td>
    <td><strong>MMMU-Pro</strong></td>
  </tr>
  <tr>
    <td>BF16</td>
    <td><strong>86.53</strong></td>
    <td><strong>82.41</strong></td>
    <td><strong>51.90</strong></td>
    <td><strong>45.58</strong></td>
    <td><strong>83.71</strong></td>
    <td><strong>73.66</strong></td>
  </tr>
  <tr>
    <td>NVFP4 (NVIDIA)</td>
    <td><strong>86.70</strong></td>
    <td><strong>82.44</strong></td>
    <td><strong>52.58</strong></td>
    <td><strong>46.27</strong></td>
    <td><strong>85.67</strong></td>
    <td><strong>73.36</strong></td>
  </tr>
</table>

> Baseline: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

> Benchmarked with temperature=1.0, top_p=0.95, top_k=20, reasoning_effort=xhigh and up to 131072 new tokens.


## Model Limitations:
The base model was trained on data that contains toxic language and societal biases originally crawled from the internet. Therefore, the model may amplify those biases and return toxic responses especially when prompted with toxic prompts. The model may generate answers that may be inaccurate, omit key information, or include irrelevant or redundant text producing socially unacceptable or undesirable text, even if the prompt itself does not include anything explicitly offensive.

## Ethical Considerations

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
