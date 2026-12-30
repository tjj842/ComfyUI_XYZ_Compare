"""Self-contained XY parameter sweep and contact-sheet layout for ComfyUI."""

import json
import math
import os
import re
import secrets

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
import nodes


# XY 轴可扫描的参数。denoise 与 lora_strength_clip 按用户要求不再作为轴参数
#（仍保留为固定输入），新增 positive / negative 用于提示词矩阵。
PARAMETERS = [
    "seed",
    "steps",
    "cfg",
    "sampler_name",
    "scheduler",
    "lora_name",
    "lora_strength_model",
    "positive",
    "negative",
]




def _values(text):
    return [part.strip() for part in re.split(r"[,;\r\n]+", str(text)) if part.strip()]


_PARAMETER_CAPTIONS = {
    "seed": "seed",
    "steps": "steps",
    "cfg": "cfg",
    "sampler_name": "sampler",
    "scheduler": "scheduler",
    "lora_name": "lora",
    "lora_strength_model": "lora strength",
    "positive": "prompt",
    "negative": "negative prompt",
}


def _parameter_caption(parameter):
    return _PARAMETER_CAPTIONS.get(parameter, parameter)


_NONE_LORA_TOKENS = {"none", "null", "无", "不加载", "不使用", "baseline", "基线"}


def _lora_catalog():
    return list(folder_paths.get_filename_list("loras"))


def _resolve_lora_token(token, names=None):
    text = str(token or "").strip()
    if not text:
        raise ValueError("Empty LoRA name.")
    if text.lower() in _NONE_LORA_TOKENS:
        return "None"
    if names is None:
        names = _lora_catalog()
    lowered = text.lower()

    exact = [name for name in names if name.lower() == lowered]
    if exact:
        return exact[0]

    base_matches = []
    for name in names:
        base = os.path.basename(name)
        stem = os.path.splitext(base)[0]
        if lowered in (base.lower(), stem.lower()):
            base_matches.append(name)
    if len(base_matches) == 1:
        return base_matches[0]
    if len(base_matches) > 1:
        raise ValueError(
            f"Ambiguous LoRA name '{text}' matches multiple files: "
            + ", ".join(base_matches[:6])
            + ("..." if len(base_matches) > 6 else "")
        )

    path_matches = [
        name for name in names if os.path.splitext(name)[0].lower() == lowered
    ]
    if len(path_matches) == 1:
        return path_matches[0]
    if len(path_matches) > 1:
        raise ValueError(
            f"Ambiguous LoRA name '{text}' matches multiple files: "
            + ", ".join(path_matches[:6])
            + ("..." if len(path_matches) > 6 else "")
        )

    partial = [name for name in names if lowered in name.lower()]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise ValueError(f"Unknown LoRA name: {text}")
    raise ValueError(
        f"Ambiguous LoRA name '{text}' matches multiple files: "
        + ", ".join(partial[:6])
        + ("..." if len(partial) > 6 else "")
    )


def _parse_lora_values(text):
    text = str(text or "").strip()
    if not text:
        return []
    names = _lora_catalog()

    def resolve_line(line):
        line = line.strip()
        if not line:
            return []
        try:
            return [_resolve_lora_token(line, names)]
        except ValueError as whole_error:
            for separator in (";", ","):
                if separator not in line:
                    continue
                tokens = [part.strip() for part in line.split(separator) if part.strip()]
                if len(tokens) <= 1:
                    continue
                try:
                    return [_resolve_lora_token(token, names) for token in tokens]
                except ValueError:
                    pass
            raise whole_error

    lines = [line for line in re.split(r"[\r\n]+", text) if line.strip()]
    if len(lines) > 1:
        values = []
        for line in lines:
            values.extend(resolve_line(line))
        return values
    return resolve_line(text)


def _unique_lora_values(values):
    seen = set()
    unique = []
    for value in values:
        key = "none" if value == "None" else value.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(value)
    return unique


def _lora_labels(values):
    by_basename = {}
    for value in values:
        if value == "None":
            continue
        base = os.path.splitext(os.path.basename(value))[0]
        by_basename.setdefault(base.lower(), []).append(value)

    labels = []
    for value in values:
        if value == "None":
            labels.append("None")
            continue
        base = os.path.splitext(os.path.basename(value))[0]
        if len(by_basename.get(base.lower(), [])) > 1:
            labels.append(os.path.splitext(value)[0])
        else:
            labels.append(base)
    return labels


def _parse_prompt_values(text):
    """提示词矩阵：按每行一条提示词解析（逗号/分号是提示词的一部分，不切分）。

    也支持一个 JSON 字符串数组（例如工作流或 API 传入较复杂的提示词）。
    """
    text = str(text or "").strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            items = parsed
        else:
            items = re.split(r"\r?\n", text)
    else:
        items = re.split(r"\r?\n", text)

    values = []
    seen = set()
    for item in items:
        value = str(item).strip()
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        values.append(value)
    return values


def _prompt_label(value):
    return " ".join(str(value).split())


def _random_seed_token(token):
    matched = re.match(
        r"^(?:random|rand|随机)\s*(?:[:：=×xX*]|\(\s*|\s)?\s*(\d{1,4})\s*\)?$",
        str(token).strip(),
        flags=re.IGNORECASE,
    )
    if not matched:
        return None
    count = int(matched.group(1))
    if count < 1:
        raise ValueError("seed random count must be at least 1.")
    if count > 256:
        raise ValueError("seed random count is limited to 256 per axis.")
    return count


def _parse_seed_axis(text):
    """seed 轴支持明确整数，也支持 ``random:N`` / ``随机:N`` 表示每次运行随机 N 个种子。"""
    raw = [part.strip() for part in re.split(r"[,;\r\n]+", str(text or "")) if part.strip()]
    if not raw:
        return [], []

    values = []
    seen = set()
    for part in raw:
        count = _random_seed_token(part)
        if count is not None:
            generated = []
            while len(generated) < count:
                value = secrets.randbelow(2**63)
                if value in seen:
                    continue
                seen.add(value)
                generated.append(value)
            values.extend(generated)
            continue
        try:
            value = int(part)
        except (TypeError, ValueError):
            raise ValueError(f"seed must be an integer or random:N: {part}")
        if value < 0:
            raise ValueError("seed must be non-negative.")
        if value in seen:
            continue
        seen.add(value)
        values.append(value)

    return values, [_format_value(value) for value in values]


def _parse_axis(parameter, text):
    if parameter == "lora_name":
        values = _unique_lora_values(_parse_lora_values(text))
        return values, _lora_labels(values)
    if parameter in ("positive", "negative"):
        values = _parse_prompt_values(text)
        return values, [_prompt_label(value) for value in values]
    if parameter == "seed":
        return _parse_seed_axis(text)
    raw = _values(text)
    values = [_to_parameter(parameter, item) for item in raw]
    return values, [_format_value(value) for value in values]


def _fit_text(text, font, max_width):
    text = str(text)
    if max_width <= 0:
        return ""
    if font.getlength(text) <= max_width:
        return text
    ellipsis = "…"
    if font.getlength(ellipsis) > max_width:
        return ""
    low, high = 0, len(text)
    best = ellipsis
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if font.getlength(candidate) <= max_width:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _font(size, bold=False):
    size = max(8, int(size))
    if bold:
        candidates = [
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _to_parameter(parameter, value):
    if parameter in ("seed", "steps"):
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{parameter} must be an integer: {value}")
        if parameter == "steps" and parsed < 1:
            raise ValueError("steps must be at least 1.")
        if parameter == "seed" and parsed < 0:
            raise ValueError("seed must be non-negative.")
        return parsed
    if parameter in (
        "cfg",
        "denoise",
        "lora_strength_model",
        "lora_strength_clip",
    ):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{parameter} must be a number: {value}")
        if parameter == "denoise" and not 0.0 <= parsed <= 1.0:
            raise ValueError("denoise values must be between 0 and 1.")
        if parameter == "cfg" and parsed < 0:
            raise ValueError("cfg values must be non-negative.")
        return parsed
    if parameter == "sampler_name":
        if value not in comfy.samplers.KSampler.SAMPLERS:
            raise ValueError(f"Unknown sampler_name: {value}")
        return value
    if parameter == "scheduler":
        if value not in comfy.samplers.KSampler.SCHEDULERS:
            raise ValueError(f"Unknown scheduler: {value}")
        return value
    if parameter == "lora_name":
        return _resolve_lora_token(value)
    raise ValueError(f"Unsupported XY parameter: {parameter}")


def _format_value(value):
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _patcher_patch_count(patcher):
    """Count weight patches inside a ModelPatcher (or CLIP.patcher)."""
    if patcher is None:
        return 0
    patches = getattr(patcher, "patches", None)
    if not patches:
        return 0
    try:
        return sum(len(entries) for entries in patches.values())
    except TypeError:
        return 0


def _parse_color(value, default):
    text = str(value or "").strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(char * 2 for char in text)
    if len(text) != 6:
        return default
    try:
        return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return default


def _render_grid(
    images,
    layout_info,
    title,
    show_headers,
    columns,
    gap,
    margin,
    font_size,
    background_color,
    text_color,
    accent_color,
    border_color,
    border_width,
):
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("XYImageGrid expects an IMAGE batch shaped [N, H, W, C].")
    count = int(images.shape[0])
    if count < 1:
        raise ValueError("XYImageGrid received an empty IMAGE batch.")

    if count and int(images.shape[3]) < 3:
        raise ValueError("XYImageGrid expects RGB or RGBA images.")
    batch = images.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
    height, width = int(batch.shape[1]), int(batch.shape[2])
    if height < 1 or width < 1:
        raise ValueError("XYImageGrid received images with an empty size.")
    cells = [
        Image.fromarray((batch[index, :, :, :3] * 255.0).round().astype(np.uint8))
        for index in range(count)
    ]

    gap = max(0, int(gap))
    margin = max(0, int(margin))
    font_size = max(8, int(font_size))
    border_width = max(0, int(border_width))
    background = _parse_color(background_color, (28, 30, 34))
    foreground = _parse_color(text_color, (235, 238, 242))
    accent = _parse_color(accent_color, (255, 220, 100))
    border = _parse_color(border_color, (100, 104, 112))

    info = layout_info if isinstance(layout_info, dict) else None
    x_labels = []
    y_labels = []
    x_parameter = ""
    y_parameter = ""
    if info is not None:
        try:
            cols = int(info["columns"])
            rows = int(info["rows"])
            x_labels = [str(label) for label in info["x_labels"]]
            y_labels = [str(label) for label in info["y_labels"]]
            x_parameter = str(info.get("x_caption") or info.get("x_parameter", ""))
            y_parameter = str(info.get("y_caption") or info.get("y_parameter", ""))
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "layout_info is invalid; connect it from XYParameterSweep's layout_info output."
            )
        if cols < 1 or rows < 1 or cols * rows != count or len(x_labels) != cols or len(y_labels) != rows:
            raise ValueError(
                f"layout_info describes {cols}×{rows} cells, but the IMAGE batch has {count} images."
            )
        headers_enabled = bool(show_headers)
    else:
        cols = max(1, min(int(columns), count))
        rows = int(math.ceil(count / cols))
        headers_enabled = False

    title = " ".join(str(title or "").split())
    if not title and info is not None:
        title = " ".join(str(info.get("title") or "").split())

    font = _font(font_size)
    bold_font = _font(font_size, bold=True)
    title_font = _font(int(round(font_size * 1.3)), bold=True)
    axis_font = _font(max(10, int(round(font_size * 0.9))), bold=True)

    title_height = int(round(font_size * 1.3 * 1.4)) + 14 if title else 0
    axis_height = int(round(font_size * 1.5)) + 6 if headers_enabled else 0
    column_header_height = int(round(font_size * 1.7)) + 8 if headers_enabled else 0
    row_label_width = 0
    if headers_enabled:
        widest_row_label = max((font.getlength(label) for label in y_labels), default=0.0)
        row_label_max = max(240, int(font_size * 14))
        row_label_width = int(
            min(max(widest_row_label + 24, font_size * 3.0), row_label_max)
        )

    sheet_width = (
        margin * 2
        + row_label_width
        + cols * width
        + max(0, cols - 1) * gap
    )
    if headers_enabled:
        y_caption = f"Y: {y_parameter}"
        x_caption = f"X: {x_parameter}"
        header_width = (
            margin
            + int(axis_font.getlength(y_caption))
            + 28
            + int(axis_font.getlength(x_caption))
            + margin
        )
        sheet_width = max(sheet_width, header_width)
    sheet_height = (
        margin * 2
        + title_height
        + axis_height
        + column_header_height
        + rows * height
        + max(0, rows - 1) * gap
    )

    sheet = Image.new("RGB", (sheet_width, sheet_height), background)
    draw = ImageDraw.Draw(sheet)

    if title_height:
        draw.text(
            (sheet_width // 2, margin + title_height // 2),
            title,
            fill=foreground,
            font=title_font,
            anchor="mm",
        )

    headers_top = margin + title_height
    grid_top = headers_top + axis_height + column_header_height
    grid_x = margin + row_label_width

    if headers_enabled:
        axis_center_y = headers_top + axis_height // 2
        draw.text(
            (margin, axis_center_y),
            y_caption,
            fill=foreground,
            font=axis_font,
            anchor="lm",
        )
        x_caption_x = max(
            grid_x, margin + int(axis_font.getlength(y_caption)) + 28
        )
        draw.text(
            (x_caption_x, axis_center_y),
            x_caption,
            fill=accent,
            font=axis_font,
            anchor="lm",
        )

        column_center_y = headers_top + axis_height + column_header_height // 2
        for x_index, label in enumerate(x_labels):
            center_x = grid_x + x_index * (width + gap) + width // 2
            draw.text(
                (center_x, column_center_y),
                _fit_text(label, bold_font, max(20, width - 10)),
                fill=foreground,
                font=bold_font,
                anchor="mm",
            )

        for y_index, label in enumerate(y_labels):
            row_y = grid_top + y_index * (height + gap)
            draw.text(
                (margin + row_label_width - 12, row_y + height // 2),
                _fit_text(label, bold_font, max(20, row_label_width - 16)),
                fill=accent,
                font=bold_font,
                anchor="rm",
            )

    for index in range(count):
        row = index // cols
        column = index % cols
        x = grid_x + column * (width + gap)
        y = grid_top + row * (height + gap)
        sheet.paste(cells[index], (x, y))
        if border_width > 0:
            draw.rectangle(
                (x, y, x + width - 1, y + height - 1),
                outline=border,
                width=border_width,
            )

    grid_image = torch.from_numpy(np.asarray(sheet, dtype=np.float32) / 255.0).unsqueeze(0)
    mode = "XY layout" if info is not None else "image grid"
    details = (
        f"{mode}: {cols}×{rows} ({count} cell(s)), output {sheet_width}×{sheet_height}, "
        f"cell {width}×{height}, gap={gap}, margin={margin}, font={font_size}."
    )
    if title:
        details += f" Title: {title}."
    return grid_image, details


class XYParameterSweep:
    @classmethod
    def INPUT_TYPES(cls):
        sampler_names = list(comfy.samplers.KSampler.SAMPLERS)
        scheduler_names = list(comfy.samplers.KSampler.SCHEDULERS)
        lora_names = ["None"] + folder_paths.get_filename_list("loras")

        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "latent_image": ("LATENT",),
                "positive": ("STRING", {"multiline": True, "default": ""}),
                "negative": ("STRING", {"multiline": True, "default": ""}),
                "x_parameter": (PARAMETERS, {"default": "cfg"}),
                "x_values": (
                    "STRING",
                    {
                        "default": "4, 6, 8",
                        "multiline": True,
                        "placeholder": "Comma/semicolon/newline separated values; for lora_name put one LoRA per line (or use the multi-select button)",
                    },
                ),
                "y_parameter": (PARAMETERS, {"default": "steps"}),
                "y_values": (
                    "STRING",
                    {
                        "default": "15, 25, 35",
                        "multiline": True,
                        "placeholder": "Comma/semicolon/newline separated values; for lora_name put one LoRA per line (or use the multi-select button)",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": False,
                    },
                ),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (sampler_names,),
                "scheduler": (scheduler_names,),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "lora_name": (lora_names,),
                "lora_strength_model": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.05},
                ),
                "lora_strength_clip": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.05},
                ),
            },
            "optional": {
                "positive_cond": ("CONDITIONING",),
                "negative_cond": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "XY_LAYOUT", "STRING")
    RETURN_NAMES = ("images", "latents", "layout_info", "info")
    FUNCTION = "run"
    CATEGORY = "sampling/xy"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # 该节点每次运行都要重新采样（尤其是 random:N 种子每次都要重新生成），
        # 因此永远返回 NaN，避免被 ComfyUI 的输出缓存复用旧结果。
        return float("NaN")

    @staticmethod
    def _encode_text(clip, text):
        return nodes.CLIPTextEncode().encode(clip, text)[0]

    def run(
        self,
        model,
        clip,
        vae,
        latent_image,
        positive,
        negative,
        x_parameter,
        x_values,
        y_parameter,
        y_values,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        denoise,
        lora_name,
        lora_strength_model,
        lora_strength_clip,
        positive_cond=None,
        negative_cond=None,
    ):
        # positive / negative 可被外部 STRING 连接；未连接时可能是 None，统一按空文本处理。
        positive = positive or ""
        negative = negative or ""
        if x_parameter not in PARAMETERS or y_parameter not in PARAMETERS:
            raise ValueError("Unsupported XY parameter.")
        if x_parameter == y_parameter:
            raise ValueError("Choose different parameters for the X and Y axes.")
        if x_parameter == "lora_name" and not str(x_values or "").strip():
            raise ValueError(
                "No LoRA selected for the X axis. Pick one or more LoRAs, "
                "or enter LoRA names one per line in x_values."
            )
        if y_parameter == "lora_name" and not str(y_values or "").strip():
            raise ValueError(
                "No LoRA selected for the Y axis. Pick one or more LoRAs, "
                "or enter LoRA names one per line in y_values."
            )

        x_parsed, x_labels = _parse_axis(x_parameter, x_values)
        y_parsed, y_labels = _parse_axis(y_parameter, y_values)
        if not x_parsed or not y_parsed:
            raise ValueError("Enter at least one value for both X and Y.")
        if len(x_parsed) * len(y_parsed) > 256:
            raise ValueError("XY sweep is limited to 256 samples per run.")

        varies_lora_name = "lora_name" in (x_parameter, y_parameter)
        varies_lora_model = "lora_strength_model" in (x_parameter, y_parameter)
        varies_positive = "positive" in (x_parameter, y_parameter)
        varies_negative = "negative" in (x_parameter, y_parameter)
        if varies_lora_model and not varies_lora_name and lora_name in ("None", "", None):
            raise ValueError(
                "Choose a LoRA in lora_name before sweeping lora_strength_model, "
                "or put lora_name on an axis to compare multiple LoRAs."
            )
        if int(latent_image["samples"].shape[0]) != 1:
            raise ValueError(
                "XY Parameter Sweep expects a single-image latent batch. "
                "Set the latent batch size to 1; each XY cell represents one sample."
            )

        base = {
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": float(denoise),
            "lora_strength_model": float(lora_strength_model),
            "lora_strength_clip": float(lora_strength_clip),
            "positive": positive,
            "negative": negative,
        }

        lora_file_cache = {}

        def load_lora_file(name):
            if name in (None, "", "None"):
                return None
            if name not in lora_file_cache:
                lora_path = folder_paths.get_full_path("loras", name)
                if lora_path is None:
                    raise ValueError(f"LoRA file not found: {name}")
                lora_file_cache[name] = comfy.utils.load_torch_file(
                    lora_path, safe_load=True
                )
            return lora_file_cache[name]

        lora = None if varies_lora_name else load_lora_file(lora_name)
        base_model = model
        base_clip = clip
        if not varies_lora_name and lora is not None:
            if not varies_lora_model:
                base_model, base_clip = comfy.sd.load_lora_for_models(
                    model,
                    clip,
                    lora,
                    base["lora_strength_model"],
                    base["lora_strength_clip"],
                )
            else:
                # 只有模型侧强度在变化：CLIP 侧固定强度可一次性加载，模型侧按每个强度缓存。
                _, base_clip = comfy.sd.load_lora_for_models(
                    None, clip, lora, 0.0, base["lora_strength_clip"]
                )

        def _f(value):
            return float(value)

        model_component_cache = {}
        condition_cache = {}
        sampled_latents = []

        for y_value in y_parsed:
            for x_value in x_parsed:
                settings = dict(base)
                settings[x_parameter] = x_value
                settings[y_parameter] = y_value

                if varies_lora_name:
                    cell_lora_name = settings["lora_name"]
                    is_baseline = cell_lora_name in (None, "", "None")
                    component_key = (
                        ("base",)
                        if is_baseline
                        else (
                            cell_lora_name,
                            _f(settings["lora_strength_model"]),
                            _f(settings["lora_strength_clip"]),
                        )
                    )
                    if component_key not in model_component_cache:
                        if is_baseline:
                            model_component_cache[component_key] = (model, clip)
                        else:
                            cell_model, cell_clip = comfy.sd.load_lora_for_models(
                                model,
                                clip,
                                load_lora_file(cell_lora_name),
                                _f(settings["lora_strength_model"]),
                                _f(settings["lora_strength_clip"]),
                            )
                            if (
                                _patcher_patch_count(cell_model) == _patcher_patch_count(model)
                                and _patcher_patch_count(getattr(cell_clip, "patcher", None))
                                == _patcher_patch_count(getattr(clip, "patcher", None))
                            ):
                                raise ValueError(
                                    f"LoRA '{cell_lora_name}' has no layers matching the current "
                                    "MODEL/CLIP architecture, so it would not affect the output. "
                                    "Choose a LoRA trained for this model type."
                                )
                            model_component_cache[component_key] = (cell_model, cell_clip)
                    cell_model, cell_clip = model_component_cache[component_key]
                    cond_lora_key = (
                        ("base",)
                        if is_baseline
                        else (cell_lora_name, _f(settings["lora_strength_clip"]))
                    )
                elif varies_lora_model:
                    model_key = ("model", _f(settings["lora_strength_model"]))
                    if model_key not in model_component_cache:
                        cell_model, _ = comfy.sd.load_lora_for_models(
                            model, None, lora, _f(settings["lora_strength_model"]), 0.0
                        )
                        if _patcher_patch_count(cell_model) == _patcher_patch_count(model):
                            raise ValueError(
                                f"LoRA '{lora_name}' has no layers matching the current MODEL "
                                "architecture, so sweeping lora_strength_model would have no "
                                "effect. Choose a LoRA trained for this model type."
                            )
                        model_component_cache[model_key] = cell_model
                    cell_model = model_component_cache[model_key]
                    cell_clip = base_clip
                    cond_lora_key = ("fixed",)
                else:
                    cell_model = base_model
                    cell_clip = base_clip
                    cond_lora_key = ("fixed",)

                # 正向 conditioning
                if varies_positive:
                    pos_text = str(settings["positive"] or "")
                    pos_key = ("pos", cond_lora_key, pos_text)
                    if pos_key not in condition_cache:
                        condition_cache[pos_key] = self._encode_text(cell_clip, pos_text)
                    current_positive = condition_cache[pos_key]
                elif positive_cond is not None:
                    current_positive = positive_cond
                else:
                    pos_text = str(positive or "")
                    pos_key = ("pos", cond_lora_key, pos_text)
                    if pos_key not in condition_cache:
                        condition_cache[pos_key] = self._encode_text(cell_clip, pos_text)
                    current_positive = condition_cache[pos_key]

                # 负向 conditioning
                if varies_negative:
                    neg_text = str(settings["negative"] or "")
                    neg_key = ("neg", cond_lora_key, neg_text)
                    if neg_key not in condition_cache:
                        condition_cache[neg_key] = self._encode_text(cell_clip, neg_text)
                    current_negative = condition_cache[neg_key]
                elif negative_cond is not None:
                    current_negative = negative_cond
                else:
                    neg_text = str(negative or "")
                    neg_key = ("neg", cond_lora_key, neg_text)
                    if neg_key not in condition_cache:
                        condition_cache[neg_key] = self._encode_text(cell_clip, neg_text)
                    current_negative = condition_cache[neg_key]

                sampled = nodes.common_ksampler(
                    cell_model,
                    settings["seed"],
                    settings["steps"],
                    settings["cfg"],
                    settings["sampler_name"],
                    settings["scheduler"],
                    current_positive,
                    current_negative,
                    latent_image,
                    denoise=settings["denoise"],
                )[0]
                sampled_latents.append(sampled)

        latent_batch = latent_image.copy()
        latent_batch["samples"] = torch.cat(
            [sampled["samples"] for sampled in sampled_latents], dim=0
        )

        decoded_images = []
        for sampled in sampled_latents:
            decoded_images.append(nodes.VAEDecode().decode(vae, sampled)[0][0])
        image_batch = torch.stack(decoded_images, dim=0)

        x_caption = _parameter_caption(x_parameter)
        y_caption = _parameter_caption(y_parameter)
        layout_info = {
            "x_parameter": x_parameter,
            "y_parameter": y_parameter,
            "x_caption": x_caption,
            "y_caption": y_caption,
            "x_labels": x_labels,
            "y_labels": y_labels,
            "columns": len(x_parsed),
            "rows": len(y_parsed),
            "count": len(sampled_latents),
            "title": f"{x_caption} × {y_caption}",
        }
        x_info_values = x_parsed if x_parameter in ("lora_name", "positive", "negative") else x_labels
        y_info_values = y_parsed if y_parameter in ("lora_name", "positive", "negative") else y_labels
        info = (
            f"XY parameter sweep: {len(x_parsed)} columns × {len(y_parsed)} rows = {len(sampled_latents)} samples. "
            f"X={x_parameter}: {', '.join(str(value) for value in x_info_values)}; "
            f"Y={y_parameter}: {', '.join(str(value) for value in y_info_values)}."
        )
        return (image_batch, latent_batch, layout_info, info)


class XYImageGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "title": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "Optional title; empty uses the XY layout title",
                    },
                ),
                "show_headers": ("BOOLEAN", {"default": True}),
                "columns": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 32,
                        "tooltip": "Only used when layout_info is not connected.",
                    },
                ),
                "gap": ("INT", {"default": 8, "min": 0, "max": 256}),
                "margin": ("INT", {"default": 20, "min": 0, "max": 512}),
                "font_size": ("INT", {"default": 20, "min": 8, "max": 128}),
                "background_color": ("STRING", {"default": "#1c1e22"}),
                "text_color": ("STRING", {"default": "#ebeef2"}),
                "accent_color": ("STRING", {"default": "#ffdc64"}),
                "border_color": ("STRING", {"default": "#646870"}),
                "border_width": ("INT", {"default": 1, "min": 0, "max": 8}),
            },
            "optional": {
                "layout_info": ("XY_LAYOUT",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "run"
    CATEGORY = "image/xy"

    def run(
        self,
        images,
        title,
        show_headers,
        columns,
        gap,
        margin,
        font_size,
        background_color,
        text_color,
        accent_color,
        border_color,
        border_width,
        layout_info=None,
    ):
        return _render_grid(
            images,
            layout_info,
            title,
            show_headers,
            columns,
            gap,
            margin,
            font_size,
            background_color,
            text_color,
            accent_color,
            border_color,
            border_width,
        )


NODE_CLASS_MAPPINGS = {
    "XYParameterSweep": XYParameterSweep,
    "XYImageGrid": XYImageGrid,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XYParameterSweep": "XY Parameter Sweep (Native)",
    "XYImageGrid": "XY Image Grid & Layout",
}
