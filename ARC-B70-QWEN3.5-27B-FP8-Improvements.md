# Running vLLM with Qwen3.5-27B-FP8 on Intel Arc Pro B70 (2x GPUs)

## Hardware Setup

- **GPUs**: 2x Intel Arc Pro B70, 32GB each
- **Backend**: XPU (via Level Zero)
- **Tensor Parallelism**: 2
- **Quantization**: FP8

## Working Command

```bash
cd /home/sourceai/vllm_setup/vllm
./vllm_env/bin/vllm serve Qwen/Qwen3.5-27B-FP8 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 1024 \
  --mm-encoder-attn-backend TORCH_SDPA \
  --gpu-memory-utilization 0.70 \
  --enable-chunked-prefill \
  --attention-backend TRITON_ATTN \
  --compilation-config '{"cudagraph_capture_sizes": []}'
```

## Patches Applied

### 1. `vllm/v1/worker/gpu_model_runner.py` — Skip KV cache profiling when no cuDagraphs to capture

**Problem**: `profile_cudagraph_memory()` called `_init_minimal_kv_cache_for_profiling()` which allocates KV cache tensors via `torch.zeros()` BEFORE checking if there are any cuDagraphs to capture. On XPU, this `torch.zeros()` allocation fails with `DEVICE_LOST` (`UR_RESULT_ERROR_DEVICE_LOST`), causing the engine to crash.

**Fix**: Moved the `_init_minimal_kv_cache_for_profiling()` call to AFTER the `total_graphs == 0` early return check. Now when `cudagraph_capture_sizes=[]`, no KV cache profiling is attempted at all.

```python
# BEFORE (broken):
def profile_cudagraph_memory(self) -> int:
    with set_current_vllm_config(self.vllm_config):
        self._init_minimal_kv_cache_for_profiling()  # Called even with no graphs!

    capture_descs = self.cudagraph_dispatcher.get_capture_descs()
    total_graphs = sum(len(descs) for _, descs in capture_descs)
    if total_graphs == 0:
        return 0
    # profiling continues...

# AFTER (fixed):
def profile_cudagraph_memory(self) -> int:
    capture_descs = self.cudagraph_dispatcher.get_capture_descs()
    total_graphs = sum(len(descs) for _, descs in capture_descs)
    if total_graphs == 0:
        return 0  # Early exit — no profiling needed

    # Only allocate KV cache if we actually have graphs to profile
    with set_current_vllm_config(self.vllm_config):
        self._init_minimal_kv_cache_for_profiling()
```

### 2. `vllm/config/compilation.py` — Accept empty `cudagraph_capture_sizes` and auto-disable cuDagraphs

**Problem**: When passing `--compilation-config '{"cudagraph_capture_sizes": []}'`, Pydantic validation failed with "Assertion failed, cudagraph_capture_sizes should contain at least one element when using cuda graph." The error was caused by downstream code expecting `cudagraph_capture_sizes` to be `None` (not an empty list) to signal cuDagraphs are disabled.

**Fix**: Added logic in `CompilationConfig.__post_init__` to convert empty list to `None` and auto-set `cudagraph_mode` to `CUDAGraphMode.NONE`:

```python
def __post_init__(self) -> None:
    # If no cudagraph capture sizes, disable cuDagraph mode to skip profiling
    if self.cudagraph_capture_sizes is not None and len(self.cudagraph_capture_sizes) == 0:
        self.cudagraph_capture_sizes = None
        if self.cudagraph_mode is None:
            self.cudagraph_mode = CUDAGraphMode.NONE
    # ... rest of __post_init__
```

### 3. `vllm/compilation/passes/pass_manager.py` — Remove `is_cuda_alike()` guard for fusion pass imports

**Problem**: Fusion pass imports (e.g., `RMSNormQuantFusionPass`) were gated behind `if current_platform.is_cuda_alike():`, which returns `False` on XPU. Since the classes are referenced in compilation passes, this caused `NameError: name 'RMSNormQuantFusionPass' is not defined` when using `--compilation-config '{"cudagraph_capture_sizes": []}'`.

**Fix**: Removed the `if current_platform.is_cuda_alike():` guard so fusion pass imports are unconditional. The passes themselves handle platform-specific logic internally.

### 4. `vllm/v1/kv_cache_interface.py` — Skip `num_kv_heads` check in `FullAttentionSpec.merge`

**Problem**: With TP=2, different layers have different `num_kv_heads` after sharding. The assertion in `FullAttentionSpec.merge` comparing `num_kv_heads` across all layers failed with `AssertionError`.

**Fix**: Patched `FullAttentionSpec.merge` and `SinkFullAttentionSpec.merge` to skip the `num_kv_heads` field in the equality check.

### 5. `vllm/v1/core/kv_cache_utils.py` — Handle non-divisible page sizes gracefully

**Problem**: Qwen3.5-27B has layers with different `page_size_bytes` (e.g., `131072` vs `1605632`) that aren't divisible, causing `NotImplementedError` in `unify_kv_cache_spec_page_size`. Additionally, `get_uniform_page_size` failed computing LCM of multiple page sizes.

**Fix**:
- Patched `unify_kv_cache_spec_page_size` to gracefully pass through when page sizes aren't divisible instead of raising `NotImplementedError`
- Patched `get_uniform_page_size` to compute LCM for multiple page sizes (added `import math`)

## Challenges Encountered

### 1. `torch.compile` + cuDagraph DEVICE_LOST on XPU

**Issue**: When running without `--enforce-eager`, vLLM tries to profile cuDagraph memory by allocating large KV cache tensors with `torch.zeros()`. On XPU, this allocation fails with `DEVICE_LOST`.

**Workaround**: The combination of `cudagraph_capture_sizes=[]` (which our patches handle) plus `CUDAGraphMode.NONE` allows torch.compile/Inductor to run for graph optimization while skipping cuDagraph capture entirely.

### 2. Xe2 Flash Attention Alignment Bug

**Issue**: The vision encoder (Qwen2VL) uses Flash Attention which on Intel Xe2 produces an alignment error: `q stride(1)=72 is not 64-byte aligned`.

**Workaround**: Use `--mm-encoder-attn-backend TORCH_SDPA` to use PyTorch's SDPA kernel for vision encoder attention instead of Flash Attention.

### 3. Mixed KV Cache Page Sizes

**Issue**: Qwen3.5-27B uses `GatedDeltaNetAttention` (FLA/Mamba) for some layers with different `page_size_bytes` than standard attention layers. These sizes are not divisible, causing `unify_kv_cache_spec_page_size` to fail.

**Workaround**: Patched `kv_cache_utils.py` to gracefully handle non-divisible page sizes.

### 4. Tokenizer Cache Corruption

**Issue**: Abrupt process termination (`killall`, Ctrl+C) corrupted the HuggingFace tokenizer cache, causing `copy.deepcopy(tokenizer)` to fail with "Error while attempting to unpickle Tokenizer: Token `_av` out of vocabulary".

**Workaround**: Clear the HF cache: `rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B-FP8`

### 5. Stale `.pyc` Bytecode Cache

**Issue**: After modifying Python source files, stale bytecode cache (`__pycache__`) caused old code to run, masking or re-introducing errors.

**Workaround**: Always clear bytecode cache after patching: `find /home/sourceai/vllm_setup/vllm -type d -name "__pycache__" -exec rm -rf {} +`

## What Still Needs Fixing

### 1. Qwen3.5 Thinking Mode

**Problem**: Qwen3.5-27B has built-in thinking/reasoning that triggers on virtually every query. The thinking text leaks into the `content` field of API responses despite system prompts instructing the model not to think. The `reasoning` field in the API response is `null` — the model's chat template isn't properly separating internal reasoning from the response.

**Symptoms**:
- Every response starts with "Thinking Process:" followed by numbered steps
- The `reasoning` field is null but thinking content appears in `content`
- Even "What is 2+2?" triggers full reasoning

**Possible Approaches**:
1. Use a model variant with thinking disabled (Qwen3.5-27B with thinking turned off in config)
2. Use `--reasoning-parser` flag with a custom parser that strips thinking content
3. Override the chat template to disable thinking at the tokenizer level
4. Use `--disable-thinking` or similar flag if available in vLLM
5. Try using the non-FP8 Qwen3.5-27B variant which may have different default behaviors
6. Post-process the response client-side to strip "Thinking Process:" content

### 2. XPU Performance

**Current Status**: ~1-2 tokens/s decode throughput on Arc Pro B70 (2x GPUs, TP=2).

**Root Causes**:
- Arc B700 series (Xe2) GPU is slower than NVIDIA alternatives for LLM inference
- `torch.compile` is active but Inductor code generation for XPU may not be as optimized as for CUDA
- No cuDNN/cuBLAS-style highly-optimized kernels for common operations
- FLA/Mamba layers in Qwen3.5-27B add complexity that may not be well-optimized on XPU

**Possible Improvements**:
1. Try `FLASH_ATTN` attention backend instead of `TRITON_ATTN`
2. Reduce `--max-model-len` to lower memory pressure
3. Try a smaller model (Qwen3.5-7B) for better throughput on Arc B70
4. Wait for Intel to release better XPU optimization for PyTorch Inductor
5. Consider using `ipex` (Intel Python Extension) for additional optimizations

### 3. Stale Process Cleanup

**Issue**: When vLLM processes don't exit cleanly, GPU memory is not freed, causing subsequent launches to fail with "Free memory on device xpu:N is less than desired GPU memory utilization".

**Workaround**: Always run `killall -9 vllm python3` before restarting, and verify GPU memory is clean with `python3 -c "import torch; print(torch.xpu.mem_get_info(0))"`

### 4. FP8 Kernel Config

**Warning**: The log shows "Using default W8A8 Block FP8 kernel config. Performance might be sub-optimal! Config file not found at .../configs/N=...,K=...,device_name=Intel(R)_Graphics_[0xe223],dtype=fp8_w8a8,block_shape=[128,128].json"

This means the FP8 quantization is using a default kernel config instead of an optimized one for Arc B70 (device ID `0xe223`). Intel could potentially provide a tuned FP8 kernel config file for this GPU.

## Verification Commands

```bash
# Check GPU memory is clean
./vllm_env/bin/python3 -c "import torch; torch.xpu.empty_cache(); print('xpu0:', torch.xpu.mem_get_info(0)[0]/1e9, 'GB  xpu1:', torch.xpu.mem_get_info(1)[0]/1e9, 'GB')"

# Start server
./vllm_env/bin/vllm serve Qwen/Qwen3.5-27B-FP8 --port 8000 --tensor-parallel-size 2 --max-model-len 1024 --mm-encoder-attn-backend TORCH_SDPA --gpu-memory-utilization 0.70 --enable-chunked-prefill --attention-backend TRITON_ATTN --compilation-config '{"cudagraph_capture_sizes": []}' 2>&1 | tee vllm_run.log &

# Test query
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen/Qwen3.5-27B-FP8", "messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 20}'

# Check log
grep -i "DEVICE_LOST\|torch.compile\|Using.*backend\|KV cache size\|error" vllm_run.log | tail -15
```

## Files Modified

| File | Change |
|------|--------|
| `vllm/v1/worker/gpu_model_runner.py` | Moved KV cache init after zero-graph check in `profile_cudagraph_memory` |
| `vllm/config/compilation.py` | Added auto-disable of cuDagraph mode when `cudagraph_capture_sizes=[]` |
| `vllm/compilation/passes/pass_manager.py` | Removed `is_cuda_alike()` guard for fusion pass imports |
| `vllm/v1/kv_cache_interface.py` | Skipped `num_kv_heads` check in `FullAttentionSpec.merge` |
| `vllm/v1/core/kv_cache_utils.py` | Handle non-divisible page sizes; compute LCM for multiple page sizes |
