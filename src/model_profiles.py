from pathlib import Path


MODEL_ROOT = Path("models")

# These are display profiles used by the Streamlit dashboard.
# The app will prefer the local model file if it exists.
# For Strong/Medium, it can fall back to official YOLO weights for quick demo.
# For Weak, there is intentionally no fake fallback; place a genuinely weak/undertrained .pt file there.
MODEL_PROFILES = [
    {
        "id": "strong",
        "name": "Strong Model",
        "folder": "models/strong",
        "preferred_path": "models/strong/strong_model.pt",
        "fallback_path": "yolov8s.pt",
        "description": "Best available detector. Use a well-trained custom model here. Demo fallback uses YOLOv8s.",
        "ready_made": False,
    },
    {
        "id": "medium",
        "name": "Medium Model",
        "folder": "models/medium",
        "preferred_path": "models/medium/medium_model.pt",
        "fallback_path": "yolov8n.pt",
        "description": "Normal lightweight detector. Use a smaller or average model here. Demo fallback uses YOLOv8n.",
        "ready_made": False,
    },
    {
        "id": "weak",
        "name": "Weak Model",
        "folder": "models/weak",
        "preferred_path": "models/weak/weak_model.pt",
        "fallback_path": "",
        "description": "A genuinely weak model. Put an undertrained/wrong-domain .pt file here. No fake fallback is used.",
        "ready_made": False,
    },
    {
        "id": "custom",
        "name": "Custom Model Path",
        "folder": "models/custom",
        "preferred_path": "",
        "fallback_path": "",
        "description": "Type any YOLO .pt path manually.",
        "ready_made": False,
    },
]


BUILTIN_YOLO_WEIGHTS = {
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
}


def ensure_model_folders():
    """Create model folders if they do not exist yet."""
    for profile in MODEL_PROFILES:
        folder = profile.get("folder")
        if folder:
            Path(folder).mkdir(parents=True, exist_ok=True)


def get_model_profiles():
    """Return model profiles in sidebar display order."""
    return MODEL_PROFILES.copy()


def get_profile_by_name(profile_name: str):
    for profile in MODEL_PROFILES:
        if profile["name"] == profile_name:
            return profile
    return MODEL_PROFILES[0]


def _looks_like_builtin_yolo_weight(path_text: str) -> bool:
    return Path(path_text).name in BUILTIN_YOLO_WEIGHTS and len(Path(path_text).parts) == 1


def resolve_model_profile(profile_name: str, custom_model_path: str = "") -> dict:
    """
    Resolve the selected sidebar profile into the actual model path used by YOLO.

    Returns a dictionary so the dashboard can show exactly what is happening.
    """
    ensure_model_folders()
    profile = get_profile_by_name(profile_name)

    if profile["id"] == "custom":
        model_path = (custom_model_path or "").strip()
        if not model_path:
            return {
                "profile_id": profile["id"],
                "profile_name": profile["name"],
                "display_name": profile["name"],
                "configured_path": "",
                "model_path": "",
                "status": "missing_required",
                "is_available": False,
                "used_fallback": False,
                "note": "Enter a custom YOLO .pt path before running.",
                "description": profile["description"],
            }

        path_obj = Path(model_path)
        exists = path_obj.exists() or _looks_like_builtin_yolo_weight(model_path)
        return {
            "profile_id": profile["id"],
            "profile_name": profile["name"],
            "display_name": profile["name"],
            "configured_path": model_path,
            "model_path": model_path,
            "status": "ready" if exists else "missing_required",
            "is_available": bool(exists),
            "used_fallback": False,
            "note": "Custom model ready." if exists else "Custom model file was not found.",
            "description": profile["description"],
        }

    preferred_path = profile["preferred_path"]
    fallback_path = profile.get("fallback_path", "")

    if preferred_path and Path(preferred_path).exists():
        return {
            "profile_id": profile["id"],
            "profile_name": profile["name"],
            "display_name": profile["name"],
            "configured_path": preferred_path,
            "model_path": preferred_path,
            "status": "ready",
            "is_available": True,
            "used_fallback": False,
            "note": "Using local profile model file.",
            "description": profile["description"],
        }

    if fallback_path:
        return {
            "profile_id": profile["id"],
            "profile_name": profile["name"],
            "display_name": profile["name"],
            "configured_path": preferred_path,
            "model_path": fallback_path,
            "status": "demo_fallback",
            "is_available": True,
            "used_fallback": True,
            "note": f"{preferred_path} not found, so the app will use demo fallback {fallback_path}. Put your real model in the folder to override this.",
            "description": profile["description"],
        }

    return {
        "profile_id": profile["id"],
        "profile_name": profile["name"],
        "display_name": profile["name"],
        "configured_path": preferred_path,
        "model_path": preferred_path,
        "status": "missing_required",
        "is_available": False,
        "used_fallback": False,
        "note": f"Required model file missing: {preferred_path}",
        "description": profile["description"],
    }


def model_profiles_to_rows():
    rows = []
    for profile in MODEL_PROFILES:
        rows.append(
            {
                "profile": profile["name"],
                "expected_file": profile.get("preferred_path", "Custom"),
                "demo_fallback": profile.get("fallback_path", "") or "None",
                "description": profile.get("description", ""),
            }
        )
    return rows
