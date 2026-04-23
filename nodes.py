import inspect
import json
import os
import shutil
import time
import urllib.parse
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image


def _log(msg: str) -> None:
    print(f"[comfyui_hyworld2_worldmirror] {msg}", flush=True)


def _safe_mkdir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _get_default_model_cache_root() -> str:
    try:
        import folder_paths  # type: ignore

        return os.path.join(folder_paths.models_dir, "HYWorld2")
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, "models")


def _get_default_output_root() -> str:
    try:
        import folder_paths  # type: ignore

        return os.path.join(folder_paths.output_directory, "hyworld2_worldmirror")
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, "outputs")


def _get_comfy_output_root() -> str:
    try:
        import folder_paths  # type: ignore

        return os.path.abspath(folder_paths.output_directory)
    except Exception:
        return os.path.abspath(_get_default_output_root())


def _normalize_repo_key(repo_id: str) -> str:
    return (repo_id or "").strip().replace("/", "__").replace("\\", "__")


def _resolve_hyworld_import(repo_path: str = "") -> None:
    if repo_path:
        repo_path = os.path.abspath(repo_path)
        if os.path.isdir(repo_path) and repo_path not in os.sys.path:
            os.sys.path.insert(0, repo_path)
    try:
        import hyworld2  # type: ignore # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Cannot import `hyworld2`. Install HY-World-2.0 first, or set `hyworld_repo_path` "
            "to the local HY-World-2.0 repository path."
        ) from e


def _filter_kwargs_for_callable(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        params = inspect.signature(fn).parameters
    except Exception:
        return kwargs
    supported = set(params.keys())
    return {k: v for k, v in kwargs.items() if k in supported}


def _download_from_huggingface(repo_id: str, target_dir: str, force_download: bool) -> str:
    from huggingface_hub import snapshot_download  # type: ignore

    _log(f"Downloading from HuggingFace: {repo_id}")
    return snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        local_dir_use_symlinks=False,
        force_download=force_download,
    )


def _download_from_modelscope(repo_id: str, target_dir: str, force_download: bool) -> str:
    from modelscope.hub.snapshot_download import snapshot_download  # type: ignore

    _log(f"Downloading from ModelScope: {repo_id}")
    if force_download and os.path.isdir(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)
        os.makedirs(target_dir, exist_ok=True)
    return snapshot_download(model_id=repo_id, cache_dir=target_dir)


def _find_existing(base_dir: str, candidates: Tuple[str, ...]) -> str:
    for c in candidates:
        p = os.path.join(base_dir, c)
        if os.path.exists(p):
            return p
    return ""


def _save_image_tensor_batch(image_tensor: Any, base_output_dir: str) -> str:
    """
    Save ComfyUI IMAGE tensor batch [B,H,W,C] (float 0..1) into a temp folder.
    Returns folder path for WorldMirror input_path.
    """
    try:
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError("torch is required to use IMAGE input.") from e

    if image_tensor is None:
        raise ValueError("image tensor is None.")
    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError("IMAGE input is not a torch.Tensor.")
    if image_tensor.ndim != 4:
        raise ValueError("Expected IMAGE tensor shape [B,H,W,C].")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    temp_dir = os.path.join(base_output_dir, "_comfy_image_input", stamp)
    os.makedirs(temp_dir, exist_ok=True)

    batch = image_tensor.detach().cpu().numpy()
    for i in range(batch.shape[0]):
        arr = np.clip(batch[i] * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        img.save(os.path.join(temp_dir, f"{i:04d}.png"))
    return temp_dir


def _resolve_input_mode(mode: str, input_path: str, has_image: bool) -> str:
    mode = (mode or "auto").strip().lower()
    if mode not in {"auto", "video", "images_dir", "image_batch"}:
        raise ValueError(f"Unsupported input_mode: {mode}")
    if mode == "image_batch":
        if not has_image:
            raise ValueError("input_mode=image_batch requires IMAGE input.")
        return "image_batch"
    if mode == "auto":
        if has_image:
            return "image_batch"
        if os.path.isdir(input_path):
            return "images_dir"
        if os.path.isfile(input_path):
            return "video"
        return "unknown"
    return mode


def _load_vertices_with_trimesh(ply_path: str, max_points: int):
    try:
        import trimesh  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "trimesh is required for ThreeJS preview. Install with: pip install trimesh"
        ) from e

    obj = trimesh.load(ply_path, process=False)
    if hasattr(obj, "vertices"):
        vertices = np.asarray(obj.vertices, dtype=np.float32)
        colors = None
        visual = getattr(obj, "visual", None)
        if visual is not None and hasattr(visual, "vertex_colors"):
            vc = np.asarray(visual.vertex_colors)
            if vc.ndim == 2 and vc.shape[0] == vertices.shape[0] and vc.shape[1] >= 3:
                colors = vc[:, :3].astype(np.float32) / 255.0
    elif hasattr(obj, "points"):
        vertices = np.asarray(obj.points, dtype=np.float32)
        colors = None
        if hasattr(obj, "colors"):
            vc = np.asarray(obj.colors)
            if vc.ndim == 2 and vc.shape[0] == vertices.shape[0] and vc.shape[1] >= 3:
                colors = vc[:, :3].astype(np.float32) / 255.0
    else:
        raise RuntimeError(f"Cannot read vertices from: {ply_path}")

    if vertices.size == 0:
        raise RuntimeError(f"No vertices in ply: {ply_path}")

    if max_points > 0 and vertices.shape[0] > max_points:
        idx = np.linspace(0, vertices.shape[0] - 1, max_points).astype(np.int64)
        vertices = vertices[idx]
        if colors is not None:
            colors = colors[idx]

    if colors is None:
        colors = np.ones((vertices.shape[0], 3), dtype=np.float32)
    return vertices, colors


def _write_threejs_html(
    html_path: str,
    vertices: np.ndarray,
    colors: np.ndarray,
    point_size: float,
    bg_color: str,
    title: str,
) -> None:
    payload = {
        "positions": vertices.reshape(-1).tolist(),
        "colors": colors.reshape(-1).tolist(),
        "point_size": float(point_size),
        "bg_color": bg_color,
        "title": title,
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    html, body, #app {{ margin: 0; width: 100%; height: 100%; overflow: hidden; background: #111; }}
    .hud {{
      position: absolute; top: 12px; left: 12px; z-index: 9;
      color: #fff; font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: rgba(0,0,0,0.45); padding: 8px 10px; border-radius: 8px;
    }}
  </style>
</head>
<body>
  <div id="app"></div>
  <div class="hud">
    <div><strong>{title}</strong></div>
    <div id="count"></div>
    <div>Mouse: rotate / zoom / pan</div>
  </div>
  <script type="module">
    import * as THREE from "https://unpkg.com/three@0.161.0/build/three.module.js";
    import {{ OrbitControls }} from "https://unpkg.com/three@0.161.0/examples/jsm/controls/OrbitControls.js";
    const payload = {data_json};
    const app = document.getElementById("app");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(payload.bg_color || "#111111");
    const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 10000);
    camera.position.set(0, 0, 2.2);
    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    app.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.enablePan = true;
    const geometry = new THREE.BufferGeometry();
    const p = new Float32Array(payload.positions);
    const c = new Float32Array(payload.colors);
    geometry.setAttribute("position", new THREE.BufferAttribute(p, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(c, 3));
    geometry.computeBoundingSphere();
    const material = new THREE.PointsMaterial({{
      size: payload.point_size || 0.01,
      vertexColors: true,
      sizeAttenuation: true,
    }});
    const points = new THREE.Points(geometry, material);
    scene.add(points);
    const axes = new THREE.AxesHelper(0.25);
    scene.add(axes);
    const bs = geometry.boundingSphere;
    if (bs) {{
      controls.target.copy(bs.center);
      camera.position.set(bs.center.x, bs.center.y, bs.center.z + Math.max(1.5 * bs.radius, 1.0));
      camera.near = Math.max(0.001, bs.radius / 200);
      camera.far = Math.max(1000, bs.radius * 50);
      camera.updateProjectionMatrix();
    }}
    document.getElementById("count").textContent = `Points: ${{Math.floor(p.length / 3).toLocaleString()}} | WASD move, Q/E up/down, Shift speed`;
    const keyState = new Map();
    window.addEventListener("keydown", (e) => {{
      keyState.set(e.code, true);
    }});
    window.addEventListener("keyup", (e) => {{
      keyState.set(e.code, false);
    }});
    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
    function tick() {{
      const fast = keyState.get("ShiftLeft") || keyState.get("ShiftRight");
      const moveSpeed = (fast ? 0.08 : 0.03) * (bs ? Math.max(bs.radius, 1.0) / 10.0 : 1.0);
      const forward = new THREE.Vector3();
      camera.getWorldDirection(forward);
      forward.y = 0;
      if (forward.lengthSq() < 1e-8) forward.set(0, 0, -1);
      forward.normalize();
      const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
      const up = new THREE.Vector3(0, 1, 0);
      const delta = new THREE.Vector3();
      if (keyState.get("KeyW")) delta.add(forward);
      if (keyState.get("KeyS")) delta.sub(forward);
      if (keyState.get("KeyD")) delta.add(right);
      if (keyState.get("KeyA")) delta.sub(right);
      if (keyState.get("KeyE")) delta.add(up);
      if (keyState.get("KeyQ")) delta.sub(up);
      if (delta.lengthSq() > 1e-8) {{
        delta.normalize().multiplyScalar(moveSpeed);
        camera.position.add(delta);
        controls.target.add(delta);
      }}
      controls.update();
      renderer.render(scene, camera);
      requestAnimationFrame(tick);
    }}
    tick();
  </script>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def _is_subpath(path: str, base: str) -> bool:
    path = os.path.abspath(path)
    base = os.path.abspath(base)
    try:
        common = os.path.commonpath([path, base])
    except Exception:
        return False
    return common == base


def _to_preview_url(html_path: str) -> str:
    q = urllib.parse.quote(os.path.abspath(html_path))
    return f"/hyworld2/preview?path={q}"


def _register_preview_route() -> None:
    try:
        from aiohttp import web  # type: ignore
        from server import PromptServer  # type: ignore
    except Exception:
        return

    routes = PromptServer.instance.routes
    if getattr(routes, "_hyworld2_preview_registered", False):
        return

    @routes.get("/hyworld2/preview")
    async def hyworld2_preview(request):
        raw_path = request.query.get("path", "")
        if not raw_path:
            raise web.HTTPBadRequest(text="Missing path")
        abs_path = os.path.abspath(raw_path)
        if not os.path.isfile(abs_path):
            raise web.HTTPNotFound(text="Preview file not found")
        if not abs_path.lower().endswith(".html"):
            raise web.HTTPForbidden(text="Only .html is allowed")

        allowed_roots = [_get_comfy_output_root(), os.path.abspath(_get_default_output_root())]
        if not any(_is_subpath(abs_path, r) for r in allowed_roots):
            raise web.HTTPForbidden(text="Path is outside allowed output directories")
        return web.FileResponse(abs_path, headers={"Content-Type": "text/html; charset=utf-8"})

    routes._hyworld2_preview_registered = True


class HYWorld2LoadPipeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": (["modelscope", "huggingface", "local"], {"default": "modelscope"}),
                "repo_id": ("STRING", {"default": "Tencent-Hunyuan/HY-World-2.0"}),
                "subfolder": ("STRING", {"default": "HY-WorldMirror-2.0"}),
            },
            "optional": {
                "local_path": ("STRING", {"default": ""}),
                "cache_root": ("STRING", {"default": _get_default_model_cache_root()}),
                "force_download": ("BOOLEAN", {"default": False}),
                "use_fsdp": ("BOOLEAN", {"default": False}),
                "enable_bf16": ("BOOLEAN", {"default": True}),
                "fsdp_cpu_offload": ("BOOLEAN", {"default": False}),
                "disable_heads_csv": ("STRING", {"default": "normal_head"}),
                "hyworld_repo_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("HYWORLD2_PIPELINE", "STRING")
    RETURN_NAMES = ("backend", "model_dir")
    FUNCTION = "load"
    CATEGORY = "HYWorld2"

    def load(
        self,
        source: str,
        repo_id: str,
        subfolder: str,
        local_path: str = "",
        cache_root: str = "",
        force_download: bool = False,
        use_fsdp: bool = False,
        enable_bf16: bool = True,
        fsdp_cpu_offload: bool = False,
        disable_heads_csv: str = "normal_head",
        hyworld_repo_path: str = "",
    ):
        _resolve_hyworld_import(hyworld_repo_path)
        from hyworld2.worldrecon.pipeline import WorldMirrorPipeline  # type: ignore

        repo_id = (repo_id or "").strip()
        subfolder = (subfolder or "").strip() or "HY-WorldMirror-2.0"
        cache_root = (cache_root or "").strip() or _get_default_model_cache_root()
        _safe_mkdir(cache_root)

        if source == "local":
            model_dir = os.path.abspath((local_path or "").strip())
            if not os.path.isdir(model_dir):
                raise ValueError(f"local_path does not exist: {model_dir}")
        else:
            if not repo_id:
                raise ValueError("repo_id is empty.")
            target_dir = _safe_mkdir(
                os.path.join(cache_root, source, _normalize_repo_key(repo_id))
            )
            if source == "modelscope":
                model_dir = _download_from_modelscope(repo_id, target_dir, force_download)
            elif source == "huggingface":
                model_dir = _download_from_huggingface(repo_id, target_dir, force_download)
            else:
                raise ValueError(f"Unsupported source: {source}")

        disable_heads = [
            x.strip() for x in (disable_heads_csv or "").split(",") if x.strip()
        ]

        init_kwargs: Dict[str, Any] = {
            "subfolder": subfolder,
            "use_fsdp": use_fsdp,
            "enable_bf16": enable_bf16,
            "fsdp_cpu_offload": fsdp_cpu_offload,
            "disable_heads": disable_heads,
        }
        filtered = _filter_kwargs_for_callable(WorldMirrorPipeline.from_pretrained, init_kwargs)
        _log(f"Loading WorldMirrorPipeline from: {model_dir}, subfolder={subfolder}")
        pipeline = WorldMirrorPipeline.from_pretrained(model_dir, **filtered)

        backend = {
            "pipeline": pipeline,
            "source": source,
            "repo_id": repo_id,
            "model_dir": model_dir,
            "subfolder": subfolder,
            "loaded_at": int(time.time()),
        }
        return (backend, model_dir)


class HYWorld2RunWorldMirror:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "backend": ("HYWORLD2_PIPELINE",),
                "input_path": ("STRING", {"default": ""}),
                "input_mode": (["auto", "video", "images_dir", "image_batch"], {"default": "auto"}),
                "output_path": ("STRING", {"default": _get_default_output_root()}),
                "target_size": ("INT", {"default": 952, "min": 280, "max": 2048, "step": 14}),
                "fps": ("INT", {"default": 16, "min": 1, "max": 120, "step": 1}),
                "video_strategy": (["new", "old"], {"default": "new"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "min_video_frames": ("INT", {"default": 100, "min": 1, "max": 2000, "step": 1}),
                "max_video_frames": ("INT", {"default": 120, "min": 1, "max": 2000, "step": 1}),
                "save_depth": ("BOOLEAN", {"default": True}),
                "save_normal": ("BOOLEAN", {"default": False}),
                "save_gs": ("BOOLEAN", {"default": True}),
                "save_camera": ("BOOLEAN", {"default": True}),
                "save_points": ("BOOLEAN", {"default": True}),
                "save_colmap": ("BOOLEAN", {"default": False}),
                "save_rendered": ("BOOLEAN", {"default": True}),
                "save_rendered_depth": ("BOOLEAN", {"default": False}),
                "apply_sky_mask": ("BOOLEAN", {"default": True}),
                "sky_mask_source": (["auto", "model", "onnx"], {"default": "auto"}),
                "model_sky_threshold": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
                "apply_edge_mask": ("BOOLEAN", {"default": False}),
                "edge_normal_threshold": ("FLOAT", {"default": 85.0, "min": 0.0, "max": 180.0, "step": 0.1}),
                "edge_depth_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01}),
                "apply_confidence_mask": ("BOOLEAN", {"default": False}),
                "confidence_percentile": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "compress_pts": ("BOOLEAN", {"default": False}),
                "compress_pts_max_points": ("INT", {"default": 200000, "min": 1000, "max": 10000000, "step": 1000}),
                "compress_pts_voxel_size": ("FLOAT", {"default": 0.02, "min": 0.0001, "max": 1.0, "step": 0.0001}),
                "max_resolution": ("INT", {"default": 1600, "min": 256, "max": 8192, "step": 16}),
                "compress_gs_max_points": ("INT", {"default": 2000000, "min": 1000, "max": 20000000, "step": 1000}),
                "prior_cam_path": ("STRING", {"default": ""}),
                "prior_depth_path": ("STRING", {"default": ""}),
                "strict_output_path": ("STRING", {"default": ""}),
                "log_time": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "output_dir",
        "gaussians_ply",
        "points_ply",
        "camera_json",
        "depth_dir",
        "normal_dir",
        "rendered_video",
    )
    FUNCTION = "run"
    CATEGORY = "HYWorld2"

    def run(
        self,
        backend: Dict[str, Any],
        input_path: str,
        input_mode: str,
        output_path: str,
        target_size: int,
        fps: int,
        video_strategy: str,
        image=None,
        min_video_frames: int = 100,
        max_video_frames: int = 120,
        save_depth: bool = True,
        save_normal: bool = False,
        save_gs: bool = True,
        save_camera: bool = True,
        save_points: bool = True,
        save_colmap: bool = False,
        save_rendered: bool = True,
        save_rendered_depth: bool = False,
        apply_sky_mask: bool = True,
        sky_mask_source: str = "auto",
        model_sky_threshold: float = 0.75,
        apply_edge_mask: bool = False,
        edge_normal_threshold: float = 85.0,
        edge_depth_threshold: float = 0.1,
        apply_confidence_mask: bool = False,
        confidence_percentile: float = 0.5,
        compress_pts: bool = False,
        compress_pts_max_points: int = 200000,
        compress_pts_voxel_size: float = 0.02,
        max_resolution: int = 1600,
        compress_gs_max_points: int = 2000000,
        prior_cam_path: str = "",
        prior_depth_path: str = "",
        strict_output_path: str = "",
        log_time: bool = True,
    ):
        if not isinstance(backend, dict) or "pipeline" not in backend:
            raise ValueError("Invalid backend. Please run 'HYWorld2 Load Pipeline' first.")
        pipeline = backend["pipeline"]

        output_path = os.path.abspath((output_path or "").strip() or _get_default_output_root())
        _safe_mkdir(output_path)

        raw_input_path = os.path.abspath((input_path or "").strip()) if input_path else ""
        resolved_mode = _resolve_input_mode(input_mode, raw_input_path, image is not None)

        if resolved_mode == "image_batch":
            input_path = _save_image_tensor_batch(image, output_path)
        else:
            input_path = raw_input_path
            if not input_path:
                raise ValueError("input_path is empty. Provide input_path or connect IMAGE input.")
            if not os.path.exists(input_path):
                raise ValueError(f"input_path does not exist: {input_path}")
            if resolved_mode == "video" and not os.path.isfile(input_path):
                raise ValueError("input_mode=video requires input_path to be a video file.")
            if resolved_mode == "images_dir" and not os.path.isdir(input_path):
                raise ValueError("input_mode=images_dir requires input_path to be a directory.")

        _log(f"Resolved input mode: {resolved_mode}")

        call_kwargs: Dict[str, Any] = {
            "input_path": input_path,
            "output_path": output_path,
            "target_size": target_size,
            "fps": fps,
            "video_strategy": video_strategy,
            "min_video_frames": min_video_frames,
            "max_video_frames": max_video_frames,
            "save_depth": save_depth,
            "save_normal": save_normal,
            "save_gs": save_gs,
            "save_camera": save_camera,
            "save_points": save_points,
            "save_colmap": save_colmap,
            "save_rendered": save_rendered,
            "save_rendered_depth": save_rendered_depth,
            "apply_sky_mask": apply_sky_mask,
            "sky_mask_source": sky_mask_source,
            "model_sky_threshold": model_sky_threshold,
            "apply_edge_mask": apply_edge_mask,
            "edge_normal_threshold": edge_normal_threshold,
            "edge_depth_threshold": edge_depth_threshold,
            "apply_confidence_mask": apply_confidence_mask,
            "confidence_percentile": confidence_percentile,
            "compress_pts": compress_pts,
            "compress_pts_max_points": compress_pts_max_points,
            "compress_pts_voxel_size": compress_pts_voxel_size,
            "max_resolution": max_resolution,
            "compress_gs_max_points": compress_gs_max_points,
            "prior_cam_path": (prior_cam_path or "").strip() or None,
            "prior_depth_path": (prior_depth_path or "").strip() or None,
            "strict_output_path": (strict_output_path or "").strip() or None,
            "log_time": log_time,
        }

        filtered = _filter_kwargs_for_callable(pipeline.__call__, call_kwargs)
        _log(f"Running WorldMirror on: {input_path}")
        result = pipeline(**filtered)
        output_dir = os.path.abspath(result if isinstance(result, str) and result else output_path)

        gaussians_ply = _find_existing(output_dir, ("gaussians.ply", "gaussian.ply"))
        points_ply = _find_existing(output_dir, ("points.ply", "point_cloud.ply"))
        camera_json = _find_existing(output_dir, ("camera_params.json", "camera.json"))
        depth_dir = _find_existing(output_dir, ("depth", "depths"))
        normal_dir = _find_existing(output_dir, ("normal", "normals"))
        rendered_video = _find_existing(
            output_dir,
            (
                os.path.join("rendered", "rendered_rgb.mp4"),
                os.path.join("rendered", "rgb.mp4"),
                "rendered_rgb.mp4",
                "rendered.mp4",
            ),
        )

        return (
            output_dir,
            gaussians_ply,
            points_ply,
            camera_json,
            depth_dir,
            normal_dir,
            rendered_video,
        )


class HYWorld2ThreeJSPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "output_dir": ("STRING", {"default": _get_default_output_root()}),
            },
            "optional": {
                "gaussians_ply": ("STRING", {"default": ""}),
                "points_ply": ("STRING", {"default": ""}),
                "prefer": (["auto", "gaussians", "points"], {"default": "auto"}),
                "max_points": ("INT", {"default": 500000, "min": 1000, "max": 5000000, "step": 1000}),
                "point_size": ("FLOAT", {"default": 0.01, "min": 0.001, "max": 0.2, "step": 0.001}),
                "bg_color": ("STRING", {"default": "#111111"}),
                "title": ("STRING", {"default": "HYWorld2 ThreeJS Preview"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = ("preview_url", "preview_html", "used_ply", "shown_points")
    FUNCTION = "build"
    CATEGORY = "HYWorld2"

    def build(
        self,
        output_dir: str,
        gaussians_ply: str = "",
        points_ply: str = "",
        prefer: str = "auto",
        max_points: int = 500000,
        point_size: float = 0.01,
        bg_color: str = "#111111",
        title: str = "HYWorld2 ThreeJS Preview",
    ):
        _register_preview_route()
        output_dir = os.path.abspath((output_dir or "").strip() or _get_default_output_root())
        _safe_mkdir(output_dir)
        gaussians_ply = os.path.abspath((gaussians_ply or "").strip()) if gaussians_ply else ""
        points_ply = os.path.abspath((points_ply or "").strip()) if points_ply else ""

        if prefer == "gaussians":
            candidates = [gaussians_ply, points_ply]
        elif prefer == "points":
            candidates = [points_ply, gaussians_ply]
        else:
            candidates = [points_ply, gaussians_ply]

        used = ""
        for p in candidates:
            if p and os.path.isfile(p):
                used = p
                break
        if not used:
            raise ValueError("No valid ply found. Provide points_ply or gaussians_ply.")

        vertices, colors = _load_vertices_with_trimesh(used, int(max_points))
        shown_points = int(vertices.shape[0])

        stamp = time.strftime("%Y%m%d_%H%M%S")
        html_path = os.path.join(output_dir, f"hyworld2_threejs_preview_{stamp}.html")
        _write_threejs_html(
            html_path=html_path,
            vertices=vertices,
            colors=colors,
            point_size=point_size,
            bg_color=bg_color,
            title=title,
        )
        preview_url = _to_preview_url(html_path)
        return {
            "ui": {
                "preview_url": [preview_url],
                "preview_html": [html_path],
                "shown_points": [shown_points],
            },
            "result": (preview_url, html_path, used, shown_points),
        }


NODE_CLASS_MAPPINGS = {
    "HYWorld2LoadPipeline": HYWorld2LoadPipeline,
    "HYWorld2RunWorldMirror": HYWorld2RunWorldMirror,
    "HYWorld2ThreeJSPreview": HYWorld2ThreeJSPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HYWorld2LoadPipeline": "HYWorld2 Load Pipeline",
    "HYWorld2RunWorldMirror": "HYWorld2 Run WorldMirror",
    "HYWorld2ThreeJSPreview": "HYWorld2 ThreeJS Preview",
}


_register_preview_route()
