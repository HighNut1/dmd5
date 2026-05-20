from __future__ import annotations

def locate_scope_from_state_dict_keys(keys):
    keys = list(keys)
    layer4 = any(("layer4" in k or k.startswith("backbone.7") or k.startswith("module.backbone.7")) for k in keys)
    hash_head = any("hash_layer" in k or "hash" in k.lower() for k in keys)
    classifier = any("classifier" in k for k in keys)
    return {"layer4_located": layer4, "hash_head_located": hash_head, "classifier_located": classifier}
