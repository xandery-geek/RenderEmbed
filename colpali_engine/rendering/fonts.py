import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import regex
from fontTools.ttLib import TTFont, TTLibError
from PIL import ImageFont, features


class SystemFontError(RuntimeError):
    pass


def _require_raqm() -> None:
    if not features.check("raqm"):
        raise SystemFontError(
            "Pillow is built without libraqm; complex-script shaping and bidi reordering "
            "would silently fall back to basic layout. Install a Pillow build with RAQM support "
            "to use Visual Substrate Rendering"
        )


def _cluster_description(cluster: str) -> str:
    return ", ".join(
        f"U+{ord(character):04X} {unicodedata.name(character, 'UNNAMED CHARACTER')}"
        for character in cluster
    )


def extended_grapheme_clusters(text: str) -> tuple[str, ...]:
    return tuple(regex.findall(r"\X", text))


def select_grapheme_font_runs(
    text: str,
    font_cmaps: Sequence[frozenset[int]],
    family: str,
) -> list[tuple[str, int]]:
    if not text:
        return []
    codepoints = frozenset(map(ord, text))
    for index, cmap in enumerate(font_cmaps):
        if codepoints.issubset(cmap):
            return [(text, index)]
    runs: list[tuple[str, int]] = []
    for cluster in extended_grapheme_clusters(text):
        cluster_codepoints = frozenset(map(ord, cluster))
        selected_index = next(
            (
                index
                for index, cmap in enumerate(font_cmaps)
                if cluster_codepoints.issubset(cmap)
            ),
            None,
        )
        if selected_index is None:
            raise SystemFontError(
                f"No installed font for family {family!r} covers grapheme cluster "
                f"{cluster!r} ({_cluster_description(cluster)}); "
                f"checked {len(font_cmaps)} system font faces"
            )
        if runs and runs[-1][1] == selected_index:
            prior_text, _ = runs[-1]
            runs[-1] = (prior_text + cluster, selected_index)
        else:
            runs.append((cluster, selected_index))
    return runs


@dataclass(frozen=True)
class FontRun:
    text: str
    font: ImageFont.FreeTypeFont


@dataclass(frozen=True)
class _SystemFontFace:
    path: Path
    index: int
    cmap: frozenset[int]


def _unicode_cmap(path: Path, index: int) -> frozenset[int]:
    try:
        with TTFont(path, fontNumber=index, lazy=True) as font:
            codepoints: set[int] = set()
            for table in font["cmap"].tables:
                if table.isUnicode():
                    codepoints.update(table.cmap)
            return frozenset(codepoints)
    except (KeyError, OSError, TTLibError) as error:
        raise SystemFontError(
            f"Unable to read system font face {path} at index {index}: {error}"
        ) from error


def _fontconfig_faces(family: str) -> tuple[_SystemFontFace, ...]:
    command = [
        "fc-match",
        "-s",
        "--format=%{file}\\t%{index}\\n",
        family,
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise SystemFontError(
            "Unable to run fc-match; install fontconfig to use Visual Substrate Rendering"
        ) from error
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise SystemFontError(f"fc-match failed for family {family!r}: {detail}")

    supported_suffixes = {".ttf", ".otf", ".ttc", ".otc"}
    seen: set[tuple[Path, int]] = set()
    faces: list[_SystemFontFace] = []
    failures: list[str] = []
    for line in result.stdout.splitlines():
        if not line:
            continue
        try:
            raw_path, raw_index = line.rsplit("\t", 1)
            path = Path(raw_path).resolve(strict=True)
            index = int(raw_index)
            if index < 0:
                raise ValueError("negative face index")
        except (OSError, ValueError) as error:
            failures.append(f"{line!r}: {error}")
            continue
        key = (path, index)
        if path.suffix.lower() not in supported_suffixes or key in seen:
            continue
        seen.add(key)
        try:
            cmap = _unicode_cmap(path, index)
        except SystemFontError as error:
            failures.append(str(error))
            continue
        if cmap:
            faces.append(_SystemFontFace(path, index, cmap))

    if not faces:
        detail = f"; first failure: {failures[0]}" if failures else ""
        raise SystemFontError(
            f"fontconfig returned no usable TrueType/OpenType faces for family {family!r}{detail}"
        )
    return tuple(faces)


class SystemFontResolver:
    def __init__(self, family: str, faces: tuple[_SystemFontFace, ...]) -> None:
        self._family = family
        self._faces = faces
        self._font_cache: dict[tuple[Path, int, int], ImageFont.FreeTypeFont] = {}

    @classmethod
    def load(cls, family: str) -> "SystemFontResolver":
        if not isinstance(family, str) or not family.strip():
            raise ValueError("font_family must be a non-empty string")
        _require_raqm()
        normalized_family = family.strip()
        return cls(normalized_family, _fontconfig_faces(normalized_family))

    def _font(self, face: _SystemFontFace, size: int) -> ImageFont.FreeTypeFont:
        key = (face.path, face.index, size)
        if key not in self._font_cache:
            try:
                self._font_cache[key] = ImageFont.truetype(
                    face.path,
                    size=size,
                    index=face.index,
                    layout_engine=ImageFont.Layout.RAQM,
                )
            except OSError as error:
                raise SystemFontError(
                    f"Unable to load system font face {face.path} at index {face.index}: {error}"
                ) from error
        return self._font_cache[key]

    def _runs(self, text: str) -> list[tuple[str, int]]:
        return select_grapheme_font_runs(
            text,
            tuple(face.cmap for face in self._faces),
            self._family,
        )

    def font_for_text(self, text: str, size: int) -> ImageFont.FreeTypeFont:
        runs = self._runs(text)
        if len(runs) != 1:
            raise SystemFontError("Text requires multiple fonts; use split_supported_runs")
        return self._font(self._faces[runs[0][1]], size)

    def split_supported_runs(self, text: str, size: int) -> list[FontRun]:
        return [
            FontRun(run_text, self._font(self._faces[index], size))
            for run_text, index in self._runs(text)
        ]
