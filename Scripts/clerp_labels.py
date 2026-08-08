"""Fetch labels from neuronpedia"""

from __future__ import annotations

from Scripts.common.config import Config, load_config
from Scripts.common.paths import RunLayout
from concurrent.futures import ThreadPoolExecutor
import json



def _fetch_neuronpedia_label(key: tuple[str, str]) -> tuple[tuple[str, str], str | None]:
    import requests

    layer, feat_idx = key
    url = f"https://www.neuronpedia.org/api/feature/qwen3-4b/{layer}-transcoder-hp/{feat_idx}"
    try:
        r = requests.get(url, timeout=8)
        if r.ok:
            explanations = r.json().get("explanations", [])
            if explanations:
                return key, explanations[0].get("description", "")
    except Exception:
        pass
    return key, None


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)

    # Paths come from the run layout, with the config able to point elsewhere.
    # Reading an artifact produced by an earlier step is just asking the layout
    # for it - no filename bookkeeping between steps.
    in_path = layout.pick(cfg.clerp_labels.in_path, layout.attribution_dir)

    # A step that writes artifacts records the config that produced them.
    layout.snapshot_config()

    with in_path.open(encoding="utf-8") as f:
        data = json.load(f)

    unique: dict[tuple[str, str], str | None] = {}
    for node in data["nodes"]:
        if node["feature_type"] != "cross layer transcoder":
            continue
        parts = node["node_id"].split("_")
        key = (parts[0], parts[1])
        if key not in unique:
            unique[key] = None


    with ThreadPoolExecutor(max_workers=16) as ex:
        for _,(key, label) in enumerate(ex.map(_fetch_neuronpedia_label, unique)):
            unique[key] = label
            if label is None:
                _, unique[key] = _fetch_neuronpedia_label(key)
                if unique[key] is None:
                    print(str(key) + "!!!!!!!")
            else:
                print(label+ " layer " + key[0])
            
    
        for node in data["nodes"]:
            if node.get("feature_type") != "cross layer transcoder":
                continue
            parts = node["node_id"].split("_")
            key = (parts[0], parts[1])
            node["clerp"] = unique.get(key) or ""
            node["vis_link"] = f"https://www.neuronpedia.org/qwen3-4b/{key[0]}-transcoder-hp/{key[1]}"
    

    with in_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"{in_path.name}: labels written.")



def main() -> None:
    run(load_config())


if __name__ == "__main__":
    main()
