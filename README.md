# ComfyUI HY-World-2.0 (WorldMirror) Adapter

This custom node adapts Tencent Hunyuan `HY-World-2.0` **WorldMirror 2.0** inference into ComfyUI.

## Scope

- Supported now: `WorldMirror 2.0` reconstruction workflow (image folder or video -> 3D assets).
- Not supported now: full `World Generation` main pipeline (officially not open-sourced yet).

## Install

1. Put this folder into `ComfyUI/custom_nodes/`:

```text
ComfyUI/custom_nodes/comfyui_hyworld2_worldmirror
```

2. Install this node's basic dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare HY-World-2.0 runtime (`hyworld2` import must work). Two common options:

- Clone `Tencent-Hunyuan/HY-World-2.0`, install its dependencies, and run ComfyUI in the same env.
- Or set `hyworld_repo_path` in node input to your local HY-World-2.0 repo path.

## Nodes

### 1) HYWorld2 Load Pipeline

Inputs:
- `source`: `modelscope` / `huggingface` / `local`
- `repo_id`: default `Tencent-Hunyuan/HY-World-2.0`
- `subfolder`: default `HY-WorldMirror-2.0`
- `local_path`: used when source=`local`
- `cache_root`, `force_download`
- pipeline options: `use_fsdp`, `enable_bf16`, `fsdp_cpu_offload`, `disable_heads_csv`

Outputs:
- `backend`: internal pipeline handle
- `model_dir`: resolved model directory

### 2) HYWorld2 Run WorldMirror

Inputs:
- `backend` from previous node
- `input_mode`: `auto` / `video` / `images_dir` / `image_batch`
- `input_path`: video path or image directory path
- `image` (optional `IMAGE`): when connected (or mode=`image_batch`), batch images are exported to temp PNG sequence automatically
- `output_path`
- common official args: `target_size`, `fps`, `video_strategy`, `save_*`, `apply_*`, compression and mask params

Outputs:
- `output_dir`
- `gaussians_ply`
- `points_ply`
- `camera_json`
- `depth_dir`
- `normal_dir`
- `rendered_video`

### 3) HYWorld2 ThreeJS Preview

Build a browser-viewable three.js point cloud preview page from WorldMirror output.

Inputs:
- `output_dir`
- `points_ply` / `gaussians_ply`
- `prefer`: auto-select priority
- `max_points`, `point_size`, `bg_color`, `title`

Outputs:
- `preview_html`
- `used_ply`
- `shown_points`

Notes:
- This is true three.js interactive rendering (orbit/zoom/pan), generated as a local HTML file.
- The plugin exposes a safe local preview route (`/hyworld2/preview`) and provides `preview_url`.
- With included frontend extension, preview is embedded directly in `HYWorld2 ThreeJS Preview` node via iframe.
- A fallback button is also available to open the preview in a new browser tab.

## Notes

- The node auto-filters kwargs by the loaded pipeline signature, so minor upstream parameter changes are more tolerant.
- If `hyworld2` cannot be imported, ComfyUI will raise a clear error message with setup direction.
