"""Launcher icon loader with a three-tier fallback chain.

Order:
    1. user-provided custom path (if non-empty)
    2. built-in ``launcher_default.png`` shipped with the addon
    3. a procedurally-generated fallback graphic

A non-null icon is ALWAYS returned. Each failure step logs a warning that
mentions the path or stage that failed, in keeping with Property 3 and
Requirements 1.6, 1.13, 1.14, 12.3, 12.4, 12.5, 12.6, 12.11.

``bpy`` is imported lazily inside :meth:`LauncherIcon.load` so this module
remains importable in tooling and tests that run outside Blender.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger("ai_toolkit")

ICON_DIR = os.path.dirname(__file__)
BUILTIN_ICON_PATH = os.path.join(ICON_DIR, "launcher_default.png")

# Name used for the procedural fallback Blender Image data-block. Kept stable
# so repeated calls reuse the same image rather than creating a new one
# every draw cycle.
_FALLBACK_IMAGE_NAME = "ai_toolkit_launcher_fallback"

# Accent colour for the procedural fallback. Matches ``launcher_default.png``
# (#4f8cff) so the launcher button reads consistently regardless of which
# tier produced the icon.
_FALLBACK_RGBA = (0x4F / 255.0, 0x8C / 255.0, 0xFF / 255.0, 1.0)
_FALLBACK_SIZE = 32


def _prepare_image_for_gpu(image: Any) -> None:
    """Make ``image`` safe to hand to ``gpu.texture.from_image``.

    Two things need to happen before the icon can be drawn in a
    ``POST_PIXEL`` draw handler:

    * The pixel data must actually be loaded from disk. Blender lazily
      loads image data the first time the pixels are accessed; touching
      ``image.size`` forces the load now so the GPU upload on the next
      draw is the only work left.
    * The image colour space must be ``'Non-Color'``. ``gpu.texture.from_image``
      returns texels in scene-linear colour space; the 3D Viewport
      framebuffer is sRGB-encoded, so an sRGB-tagged icon round-trips
      through a linearise-then-encode that crushes the mid-tones and
      makes the icon look noticeably darker than the source PNG. Tagging
      the image as ``'Non-Color'`` skips the linearisation step and the
      icon renders 1:1 with the source PNG bytes on Blender 4.0+.

    Both steps are wrapped in their own try/except so a single failure
    cannot derail the rest of icon loading; on failure the addon will
    still draw, just possibly with a slight colour shift or a one-frame
    flash of the procedural fallback.
    """
    try:
        # Reading .size is the lightest way to force lazy load. Some
        # builds expose .has_data only as a read-only property and
        # don't auto-load on read.
        _ = image.size[0], image.size[1]
    except Exception as exc:  # noqa: BLE001 -- defensive guard
        logger.debug(
            "Launcher icon image lazy-load probe failed (%s: %s); "
            "Blender will try again on first draw.",
            type(exc).__name__,
            exc,
        )
    try:
        # ``colorspace_settings`` is only writable when image data is
        # present, which is why this runs after the .size probe.
        if image.colorspace_settings.name != "Non-Color":
            image.colorspace_settings.name = "Non-Color"
    except Exception as exc:  # noqa: BLE001 -- defensive guard
        logger.debug(
            "Could not set launcher icon colorspace to Non-Color "
            "(%s: %s); the icon may render slightly darker than the "
            "source PNG.",
            type(exc).__name__,
            exc,
        )


class LauncherIcon:
    """A Blender Image data-block plus the fallback tier that produced it.

    Attributes:
        image: the underlying ``bpy.types.Image``. Typed ``Any`` so this
            module can be imported without ``bpy`` available.
        source: which tier of the fallback chain produced ``image``. One
            of ``"custom"``, ``"builtin"``, or ``"fallback"``. Useful for
            future debug overlays; not required by tests.
    """

    def __init__(self, image: Any, source: str) -> None:
        self.image = image
        self.source = source

    @classmethod
    def load(cls, custom_path: Optional[str] = None) -> "LauncherIcon":
        """Return a :class:`LauncherIcon`, descending the fallback chain.

        Always returns a non-null :class:`LauncherIcon`. Every failure
        path logs a warning that includes the offending path (or the
        stage name for the built-in tier).
        """
        # Lazy import: keeps this module importable outside Blender.
        import bpy  # type: ignore[import-not-found]

        # Tier 1: user-provided custom path.
        if custom_path:
            if not os.path.isfile(custom_path):
                logger.warning(
                    "Launcher custom icon path does not exist: %s; "
                    "falling back to built-in icon.",
                    custom_path,
                )
            else:
                try:
                    img = bpy.data.images.load(custom_path, check_existing=True)
                    _prepare_image_for_gpu(img)
                    logger.info(
                        "Launcher icon loaded from custom path: %s",
                        custom_path,
                    )
                    return cls(img, source="custom")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to load launcher custom icon at %s: %s; "
                        "falling back to built-in icon.",
                        custom_path,
                        exc.__class__.__name__,
                    )

        # Tier 2: built-in icon shipped with the addon.
        if os.path.isfile(BUILTIN_ICON_PATH):
            try:
                img = bpy.data.images.load(BUILTIN_ICON_PATH, check_existing=True)
                _prepare_image_for_gpu(img)
                logger.info(
                    "Launcher icon loaded from built-in: %s",
                    BUILTIN_ICON_PATH,
                )
                return cls(img, source="builtin")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to load built-in launcher icon at %s: %s; "
                    "falling back to procedural graphic.",
                    BUILTIN_ICON_PATH,
                    exc.__class__.__name__,
                )
        else:
            logger.warning(
                "Built-in launcher icon missing at %s; "
                "falling back to procedural graphic.",
                BUILTIN_ICON_PATH,
            )

        # Tier 3: procedurally generated fallback. Always succeeds so the
        # launcher button is never invisible.
        existing = bpy.data.images.get(_FALLBACK_IMAGE_NAME)
        if existing is not None:
            _prepare_image_for_gpu(existing)
            return cls(existing, source="fallback")

        img = bpy.data.images.new(
            _FALLBACK_IMAGE_NAME,
            width=_FALLBACK_SIZE,
            height=_FALLBACK_SIZE,
            alpha=True,
        )
        # Flat list of floats, RGBA per pixel, row-major.
        pixels = list(_FALLBACK_RGBA) * (_FALLBACK_SIZE * _FALLBACK_SIZE)
        img.pixels.foreach_set(pixels)
        img.update()
        _prepare_image_for_gpu(img)
        logger.info("Launcher icon: using procedural fallback graphic.")
        return cls(img, source="fallback")


__all__ = ["LauncherIcon", "BUILTIN_ICON_PATH"]
