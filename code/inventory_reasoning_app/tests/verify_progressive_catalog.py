from __future__ import annotations

import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parents[1]
sys.path[:0] = [str(APP_DIR), str(APP_DIR.parent / "inventory_count_app")]

from run_text_prompt_count import build_text_catalog, constrain_shortlist, parse_json_object


def main() -> None:
    parsed = parse_json_object(
        '```json {"name":"世达大锤","spec":"八角锤,塑料纤维柄,8lb"'
    )
    assert parsed["name"] == "世达大锤"
    assert parsed["spec"].startswith("八角锤")

    catalog_path = (
        REPO_ROOT
        / "data"
        / "inventory_dataset"
        / "catalogs"
        / "密集库物资种类管理(2)_Qwen视觉描述.xlsx"
    )
    catalog = build_text_catalog(catalog_path, "Sheet1")
    shortlist, valid, error = constrain_shortlist(
        {"candidate_names": ["世达大锤", "大锤"], "is_valid_instance": True},
        catalog,
        "",
    )
    assert valid and not error
    assert shortlist == ["世达大锤", "大锤"]
    assert len(catalog.items) == 192
    assert all(item.description for item in catalog.items)
    print("progressive_catalog_regression_ok")


if __name__ == "__main__":
    main()
