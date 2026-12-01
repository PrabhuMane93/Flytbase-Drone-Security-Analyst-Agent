# RunPod setup (Qwen3.5-9B)

This uses RunPod's ready-made **Serverless vLLM worker**. RunPod runs the server, and the app calls it through an OpenAI-compatible API.

**Status:** used for this project on 1 December 2026 with a 48 GB RTX 6000 Ada. Image input, JSON output and tool calls passed the basic check.

## 1. Create the endpoint

1. Sign in to RunPod and check your credit. Review the GPU price before you create anything.
2. Open the **vLLM** worker in the RunPod **Hub** and click **Deploy**. Use the latest version.
3. Set the model to `Qwen/Qwen3.5-9B`.
4. Under **Advanced**, set **Max Model Length** to `16384`.
5. Choose a GPU. RunPod suggests a **24 GB RTX 4090**. The weights alone are 19 GB, so choose a **48 GB** card if one is available at a price you're happy with.
6. Click **Create Endpoint**.

## 2. Add the settings

In the endpoint, go to **Manage > Edit Endpoint > Public Environment Variables**. Add any that are missing:

| Name | Value |
|---|---|
| `MODEL_NAME` | `Qwen/Qwen3.5-9B` |
| `MAX_MODEL_LEN` | `16384` |
| `ENABLE_AUTO_TOOL_CHOICE` | `true` |
| `TOOL_CALL_PARSER` | `qwen3_coder` |
| `REASONING_PARSER` | `qwen3` |

These values aren't secret. **Never put an API key here.**

To limit cost, set **max workers to 1** and **active (minimum) workers to 0**. An idle timeout of about 300 seconds means fewer slow restarts, but idle time before shutdown may be billed. Check the price and billing details shown in the console.

## 3. Connect the app

1. Create a RunPod API key. If RunPod lets you limit its access, allow only this endpoint.
2. Copy `.env.example` to `.env` in the repo root.
3. Add your endpoint ID and API key to `.env`. Git ignores this file. **Don't paste the key into chat or commit it.**

The first request can take several minutes while the model downloads and loads.

## If it doesn't start

- **Out of memory:** lower `MAX_MODEL_LEN` to `8192`, or use a 48 GB GPU.
- **"Model does not exist" in the worker logs, or a 502 error in the app:** the log may list the name to use under `Valid aliases`. Set `VLM_MODEL` in `.env` to that exact name, including upper and lower case. Our endpoint listed `qwen/qwen3.5-9b`. A 502 can have other causes, so check the logs first.
- **Other startup errors:** check the worker logs. For many setup errors, the worker also returns the cause and fix in its response.

## When you finish

Check that active workers is `0`. Delete the endpoint and API key when you no longer need them.

## Sources

- [RunPod: deploy vLLM](https://docs.runpod.io/serverless/vllm/get-started)
- [RunPod: vLLM environment variables](https://docs.runpod.io/serverless/vllm/environment-variables)
- [RunPod: OpenAI compatibility](https://docs.runpod.io/serverless/vllm/openai-compatibility)
- [RunPod: Qwen3.5-9B](https://www.runpod.io/models/qwen-qwen3-5-9b)
- [vLLM recipe: Qwen3.5-9B](https://recipes.vllm.ai/Qwen/Qwen3.5-9B) (parser settings)
- [RunPod worker source](https://github.com/runpod-workers/worker-vllm)
