AI_TOOLKIT_EXTENSIONS = []  # no trainer of its own; this extension only adds the heatmap hook

try:
    from .ditdaam import aitk as _aitk

    _aitk.install()
except Exception as _exc:  # noqa: BLE001 - a heatmap add-on must never stop ai-toolkit from starting
    print(f"[dit-daam] not loaded: {type(_exc).__name__}: {_exc}")
