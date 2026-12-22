"""The integration folders under dist/ must be self-contained: only light modules, only relative imports."""

import ast
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
LIGHT = {"torch", "numpy", "PIL"} | set(sys.stdlib_module_names)


def build(tmp_path):
    spec = importlib.util.spec_from_file_location("build_integrations", ROOT / "scripts" / "build_integrations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build(tmp_path)


def top_level_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_comfyui_folder_is_self_contained(tmp_path):
    out = build(tmp_path)["comfyui"]
    assert out == tmp_path / "ComfyUI-dit-daam"
    assert {p.name for p in out.iterdir()} == {"__init__.py", "heatmap_nodes.py", "ditdaam"}
    shipped = {p.stem for p in (out / "ditdaam").glob("*.py")}
    assert {"live", "comfy_hook", "align", "sheet", "core"} <= shipped
    assert not shipped & {"run", "cli", "quant", "lora", "evaluate"}  # the offline pipeline stays out
    for path in out.rglob("*.py"):
        assert top_level_imports(path) <= LIGHT, f"{path.name} imports {top_level_imports(path) - LIGHT}"


def test_no_module_named_nodes_is_shipped(tmp_path):
    """ComfyUI has its own top-level `nodes` module; a file of that name in a custom node invites clashes."""
    assert not list(build(tmp_path)["comfyui"].rglob("nodes.py"))


def test_ai_toolkit_folder_is_self_contained(tmp_path):
    out = build(tmp_path)["ai_toolkit"]
    assert out == tmp_path / "dit_daam"  # a valid package name: ai-toolkit imports extensions.<folder>
    assert {p.name for p in out.iterdir()} == {"__init__.py", "ditdaam"}
    shipped = {p.stem for p in (out / "ditdaam").glob("*.py")}
    assert {"aitk", "sdpa_hook", "live", "sheet"} <= shipped and "comfy_hook" not in shipped
    for path in out.rglob("*.py"):
        assert top_level_imports(path) <= LIGHT, f"{path.name} imports {top_level_imports(path) - LIGHT}"


def load_extension(folder, name):
    spec = importlib.util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_ai_toolkit_extension_installs_itself_when_imported(tmp_path, monkeypatch):
    import types

    class BaseModel:
        def generate_images(self, image_configs, sampler=None, pipeline=None):
            return "ran"

    class SampleConfig:
        def __init__(self, **kwargs):
            pass

    for name, attrs in (("toolkit", {}), ("toolkit.models", {}), ("toolkit.models.base_model", {"BaseModel": BaseModel}),
                        ("toolkit.config_modules", {"SampleConfig": SampleConfig})):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    ext = load_extension(build(tmp_path)["ai_toolkit"], "extensions_dit_daam_test")
    assert ext.AI_TOOLKIT_EXTENSIONS == []
    assert getattr(BaseModel.generate_images, "_ditdaam", False) is True
    assert BaseModel().generate_images([]) == "ran"  # off by default: straight through


def test_ai_toolkit_extension_never_breaks_start_up(tmp_path, monkeypatch, capsys):
    """Without ai-toolkit around (or after it moved things) the import must still succeed."""
    for name in [n for n in sys.modules if n == "toolkit" or n.startswith("toolkit.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "toolkit", None)  # import toolkit -> ImportError
    ext = load_extension(build(tmp_path)["ai_toolkit"], "extensions_dit_daam_test2")
    assert ext.AI_TOOLKIT_EXTENSIONS == [] and "[dit-daam] not loaded" in capsys.readouterr().out
