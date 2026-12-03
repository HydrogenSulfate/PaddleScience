#!/usr/bin/env python3
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build bilingual (zh + en) PaddleScience docs with Zensical from mkdocs.yml.

Zensical 0.1.x does not support mkdocs-static-i18n yet, so this script uses
mkdocs.yml as the single source of truth for navigation and translations,
stages each locale into a temporary directory, builds both locales with
Zensical, and merges them into a single static output directory:

    <output-dir>/          -> Chinese (default) + Chinese search.json
    <output-dir>/en/       -> English           + English search.json
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_ASSET_DIRS = ("images", "stylesheets", "javascripts")
UNSUPPORTED_OR_STAGED_PLUGINS = {
    "i18n",
    "mike",
    "git-revision-date-localized",
}
PYNAME_SENTINEL = "__PYNAME_TAG__:"


class _MkDocsLoader(yaml.SafeLoader):
    pass


_MkDocsLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/name:",
    lambda loader, suffix, node: f"{PYNAME_SENTINEL}{suffix}",
)


def _dump_mkdocs_yaml(data: dict[str, Any]) -> str:
    dumped = yaml.dump(data, allow_unicode=True, sort_keys=False)
    return re.sub(
        rf"['\"]?{re.escape(PYNAME_SENTINEL)}([A-Za-z0-9_.]+)['\"]?",
        r"!!python/name:\1",
        dumped,
    )


def _translate_nav(items: list[Any], translations: dict[str, str]) -> list[Any]:
    out = []
    for item in items:
        if isinstance(item, dict):
            new_dict = {}
            for k, v in item.items():
                tk = translations.get(k, k)
                if isinstance(v, list):
                    new_dict[tk] = _translate_nav(v, translations)
                else:
                    new_dict[tk] = v
            out.append(new_dict)
        else:
            out.append(item)
    return out


def _extract_i18n_languages(plugins: list[Any]) -> list[dict[str, Any]]:
    for plugin in plugins:
        if isinstance(plugin, dict) and "i18n" in plugin:
            return plugin["i18n"].get("languages", [])
    return [
        {"locale": "zh", "default": True, "name": "简体中文", "build": True},
        {"locale": "en", "default": False, "name": "English", "build": True},
    ]


def _stage_locale_docs(src_docs: Path, locale: str, stage_docs: Path) -> None:
    if stage_docs.exists():
        shutil.rmtree(stage_docs)
    shutil.copytree(src_docs / locale, stage_docs)
    for asset_dir in SHARED_ASSET_DIRS:
        src = src_docs / asset_dir
        if src.is_dir():
            shutil.copytree(src, stage_docs / asset_dir)

    # Top-level pages (overview.md, quickstart.md, user_guide.md, etc.) reference
    # shared images as ../images/... because their source files live under docs/<locale>/.
    # Once flattened to docs_dir root, rewrite ../images/ -> images/ so Zensical
    # resolves them cleanly for directory URLs without modifying tracked files.
    for md_file in stage_docs.glob("*.md"):
        text = md_file.read_text(encoding="utf-8")
        updated = text.replace("(../images/", "(images/").replace(
            'src="../images/', 'src="images/'
        )
        if updated != text:
            md_file.write_text(updated, encoding="utf-8")


def _filter_plugins(plugins: list[Any]) -> list[Any]:
    filtered = []
    for plugin in plugins:
        name = plugin if isinstance(plugin, str) else next(iter(plugin.keys()))
        if name not in UNSUPPORTED_OR_STAGED_PLUGINS:
            filtered.append(plugin)
    return filtered


def _needs_poll_watcher() -> bool:
    if "ZENSICAL_POLL_WATCHER" in os.environ:
        return os.environ["ZENSICAL_POLL_WATCHER"] == "1"
    inotify_path = Path("/proc/sys/fs/inotify/max_user_instances")
    if inotify_path.exists():
        try:
            return int(inotify_path.read_text().strip()) <= 128
        except ValueError:
            return False
    return False


def build_bilingual(
    site_url: str,
    output_dir: Path,
    zensical_cmd: list[str],
    keep_temp: bool = False,
) -> None:
    if not site_url.endswith("/"):
        site_url += "/"
    base_path = urlsplit(site_url).path
    if not base_path.endswith("/"):
        base_path += "/"

    mkdocs_path = REPO_ROOT / "mkdocs.yml"
    base_cfg = yaml.load(mkdocs_path.read_text(encoding="utf-8"), Loader=_MkDocsLoader)
    languages = [
        lang for lang in _extract_i18n_languages(base_cfg.get("plugins", []))
        if lang.get("build", True)
    ]

    alternate = []
    for lang in languages:
        locale = lang["locale"]
        is_default = bool(lang.get("default", False))
        link = base_path if is_default else f"{base_path}{locale}/"
        alternate.append(
            {
                "name": lang.get("name", locale),
                "link": link,
                "lang": locale,
            }
        )

    work_dir = REPO_ROOT / ".zensical_build"
    temp_configs: list[Path] = []
    env = os.environ.copy()
    if _needs_poll_watcher():
        env["ZENSICAL_POLL_WATCHER"] = "1"

    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)

        built_sites: list[tuple[dict[str, Any], Path]] = []
        for lang in languages:
            locale = lang["locale"]
            is_default = bool(lang.get("default", False))
            stage_docs = work_dir / f"docs_{locale}"
            site_dir = work_dir / f"site_{locale}"
            _stage_locale_docs(REPO_ROOT / "docs", locale, stage_docs)

            cfg = copy.deepcopy(base_cfg)
            cfg["docs_dir"] = str(stage_docs.relative_to(REPO_ROOT))
            cfg["site_dir"] = str(site_dir.relative_to(REPO_ROOT))
            cfg["site_url"] = site_url if is_default else f"{site_url}{locale}/"
            cfg["edit_uri"] = f"edit/develop/docs/{locale}/"
            cfg["theme"]["language"] = locale

            translations = lang.get("nav_translations") or {}
            if translations:
                cfg["nav"] = _translate_nav(cfg["nav"], translations)

            cfg["plugins"] = _filter_plugins(cfg.get("plugins", []))

            extra = copy.deepcopy(cfg.get("extra") or {})
            extra.pop("version", None)
            extra["alternate"] = alternate
            cfg["extra"] = extra

            cfg_file = REPO_ROOT / f".zensical_{locale}.yml"
            cfg_file.write_text(_dump_mkdocs_yaml(cfg), encoding="utf-8")
            temp_configs.append(cfg_file)

            print(f"[build_zensical_docs] Building locale '{locale}' -> {site_dir}")
            subprocess.run(
                [*zensical_cmd, "build", "-c", "-f", str(cfg_file)],
                cwd=REPO_ROOT,
                env=env,
                check=True,
            )
            built_sites.append((lang, site_dir))

        if output_dir.exists():
            shutil.rmtree(output_dir)

        default_site = next(
            site for lang, site in built_sites if lang.get("default", False)
        )
        shutil.copytree(default_site, output_dir)

        for lang, site in built_sites:
            if not lang.get("default", False):
                target = output_dir / lang["locale"]
                shutil.copytree(site, target)

        (output_dir / ".nojekyll").write_text("", encoding="utf-8")
        print(f"[build_zensical_docs] Merged bilingual site into {output_dir}")
    finally:
        if not keep_temp:
            for cfg_file in temp_configs:
                if cfg_file.exists():
                    cfg_file.unlink()
            if work_dir.exists():
                shutil.rmtree(work_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site-url",
        default="https://hydrogensulfate.github.io/PaddleScience/",
        help="Root URL where the merged site will be served.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist"),
        help="Output directory for the merged bilingual site.",
    )
    parser.add_argument(
        "--zensical-bin",
        default=None,
        help="Path to zensical executable (defaults to `<sys.executable> -m zensical`).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary staged docs and configs for debugging.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    zensical_cmd = (
        [args.zensical_bin] if args.zensical_bin else [sys.executable, "-m", "zensical"]
    )
    build_bilingual(args.site_url, out_dir, zensical_cmd, keep_temp=args.keep_temp)


if __name__ == "__main__":
    main()
