import os
import re
import time

from datetime import datetime
from functools import reduce

from easydiffusion import app
from easydiffusion.types import (
    GenerateImageRequest,
    TaskData,
    RenderTaskData,
    OutputFormatData,
    SaveToDiskData,
    ModelsData,
)
from numpy import base_repr
from sdkit.utils import save_dicts, save_images

filename_regex = re.compile("[^a-zA-Z0-9._-]")
img_number_regex = re.compile("([0-9]{5,})")


def prepare_images_for_output_format(images: list, output_format: str):
    """
    Convert images to a mode that the output format supports.
    JPEG doesn't support images with an alpha channel (e.g. RGBA/LA/P), so those are
    converted to RGB. Other formats (PNG, WEBP) keep their alpha channel.
    """
    if output_format is None or output_format.lower() not in ("jpeg", "jpg"):
        return images
    return [img.convert("RGB") if img.mode not in ("RGB", "L") else img for img in images]


# keep in sync with `ui/media/js/dnd.js`
TASK_TEXT_MAPPING = {
    "prompt": "Prompt",
    "negative_prompt": "Negative Prompt",
    "seed": "Seed",
    "use_stable_diffusion_model": "Stable Diffusion model",
    "clip_skip": "Clip Skip",
    "use_controlnet_model": "ControlNet model",
    "control_filter_to_apply": "ControlNet Filter",
    "control_alpha": "ControlNet Strength",
    "use_vae_model": "VAE model",
    "sampler_name": "Sampler",
    "scheduler_name": "Scheduler",
    "width": "Width",
    "height": "Height",
    "num_inference_steps": "Steps",
    "guidance_scale": "Guidance Scale",
    "distilled_guidance_scale": "Distilled Guidance",
    "prompt_strength": "Prompt Strength",
    "use_lora_model": "LoRA model",
    "lora_alpha": "LoRA Strength",
    "use_text_encoder_model": "Text Encoder model",
    "use_tokenizer_model": "Tokenizer model",
    "use_hypernetwork_model": "Hypernetwork model",
    "hypernetwork_strength": "Hypernetwork Strength",
    "use_embeddings_model": "Embedding models",
    "tiling": "Seamless Tiling",
    "use_face_correction": "Use Face Correction",
    "use_upscale": "Use Upscaling",
    "upscale_amount": "Upscale By",
    "latent_upscaler_steps": "Latent Upscaler Steps",
}

time_placeholders = {
    "$yyyy": "%Y",
    "$MM": "%m",
    "$dd": "%d",
    "$HH": "%H",
    "$mm": "%M",
    "$ss": "%S",
}

other_placeholders = {
    "$id": lambda req, task_data: filename_regex.sub("_", task_data.session_id),
    "$p": lambda req, task_data: filename_regex.sub("_", req.prompt)[:50],
    "$s": lambda req, task_data: str(req.seed),
}


class ImageNumber:
    _factory = None
    _evaluated = False

    def __init__(self, factory):
        self._factory = factory
        self._evaluated = None

    def __call__(self) -> int:
        if self._evaluated is None:
            self._evaluated = self._factory()
        return self._evaluated


def format_placeholders(format: str, req: GenerateImageRequest, task_data: TaskData, now=None):
    if now is None:
        now = time.time()

    for placeholder, time_format in time_placeholders.items():
        if placeholder in format:
            format = format.replace(placeholder, datetime.fromtimestamp(now).strftime(time_format))
    for placeholder, replace_func in other_placeholders.items():
        if placeholder in format:
            format = format.replace(placeholder, replace_func(req, task_data))

    return format


def format_folder_name(format: str, req: GenerateImageRequest, task_data: TaskData):
    format = format_placeholders(format, req, task_data)
    return filename_regex.sub("_", format)


def format_file_name(
    format: str,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    now: float,
    batch_file_number: int,
    folder_img_number: ImageNumber,
):
    format = format_placeholders(format, req, task_data, now)

    if "$n" in format:
        format = format.replace("$n", f"{folder_img_number():05}")

    if "$tsb64" in format:
        img_id = base_repr(int(now * 10000), 36)[-7:] + base_repr(
            int(batch_file_number), 36
        )  # Base 36 conversion, 0-9, A-Z
        format = format.replace("$tsb64", img_id)

    if "$ts" in format:
        format = format.replace("$ts", str(int(now * 1000) + batch_file_number))

    return filename_regex.sub("_", format)


def createLoraString(metadata_entries, i):
    key = "LoRA model" if "LoRA model" in metadata_entries[i] else "use_lora_model"
    keystrength = "LoRA Strength" if "LoRA Strength" in metadata_entries[i] else "lora_alpha"
    if metadata_entries[i][key] is None:
        return "None"
    elif isinstance(metadata_entries[i][key], list):
        loraString = ""
        for j in range(len(metadata_entries[i][key])):
            loraString += metadata_entries[i][key][j] + ":" + str(metadata_entries[i][keystrength][j]) + " "
        return loraString.strip()
    else:
        return metadata_entries[i][key] + ":" + str(metadata_entries[i][keystrength])

def save_images_to_disk(
    images: list,
    filtered_images: list,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
):
    now = time.time()
    app_config = app.getConfig()
    folder_format = app_config.get("folder_format", "$id")
    save_dir_path = os.path.join(save_data.save_to_disk_path, format_folder_name(folder_format, req, task_data))
    metadata_entries = get_metadata_entries_for_request(req, task_data, models_data, output_format, save_data)
    file_number = calculate_img_number(save_dir_path, task_data)
    make_filename = make_filename_callback(
        app_config.get("filename_format", "$p_$tsb64"),
        req,
        task_data,
        file_number,
        now=now,
    )

    if task_data.show_only_filtered_image or filtered_images is images:
        save_images(
            prepare_images_for_output_format(filtered_images, output_format.output_format),
            save_dir_path,
            file_name=make_filename,
            output_format=output_format.output_format,
            output_quality=output_format.output_quality,
            output_lossless=output_format.output_lossless,
        )

        for i in range(len(filtered_images)):
            path_i = f"{os.path.join(save_dir_path, make_filename(i))}.{output_format.output_format.lower()}"

            from easydiffusion.easydb.mappings import GalleryImage
            from easydiffusion.easydb.database import SessionLocal

            if task_data.use_gallery != None:
                try:
                    if i < len(metadata_entries):
                        session = SessionLocal()
                        session.add(GalleryImage(
                            path = path_i,
                            seed = metadata_entries[i]["Seed"] if "Seed" in metadata_entries[i] else metadata_entries[i]["seed"],
                            use_stable_diffusion_model = metadata_entries[i]["Stable Diffusion model"] if "Stable Diffusion model" in metadata_entries[i] else metadata_entries[i]["use_stable_diffusion_model"],
                            clip_skip = metadata_entries[i]["Clip Skip"] if "Clip Skip" in metadata_entries[i] else metadata_entries[i]["clip_skip"],
                            use_vae_model = metadata_entries[i]["VAE model"] if "VAE model" in metadata_entries[i] else metadata_entries[i]["use_vae_model"],
                            sampler_name = metadata_entries[i]["Sampler"] if "Sampler" in metadata_entries[i] else metadata_entries[i]["sampler_name"],
                            width = metadata_entries[i]["Width"] if "Width" in metadata_entries[i] else metadata_entries[i]["width"],
                            height = metadata_entries[i]["Height"] if "Height" in metadata_entries[i] else metadata_entries[i]["height"],
                            num_inference_steps = metadata_entries[i]["Steps"] if "Steps" in metadata_entries[i] else metadata_entries[i]["num_inference_steps"],
                            guidance_scale = metadata_entries[i]["Guidance Scale"] if "Guidance Scale" in metadata_entries[i] else metadata_entries[i]["guidance_scale"],
                            lora = createLoraString(metadata_entries, i),
                            use_hypernetwork_model = metadata_entries[i]["use_hypernetwork_model"] if "use_hypernetwork_model" in metadata_entries[i] else None,
                            tiling = metadata_entries[i]["Seamless Tiling"] if "Seamless Tiling" in metadata_entries[i] else metadata_entries[i]["tiling"],
                            use_face_correction = metadata_entries[i]["Use Face Correction"] if "Use Face Correction" in metadata_entries[i] else metadata_entries[i]["use_face_correction"],
                            use_upscale = metadata_entries[i]["Use Upscaling"] if "Use Upscaling" in metadata_entries[i] else metadata_entries[i]["use_upscale"],
                            prompt = metadata_entries[i]["Prompt"] if "Prompt" in metadata_entries[i] else metadata_entries[i]["prompt"],
                            negative_prompt = metadata_entries[i]["Negative Prompt"] if "Negative Prompt" in metadata_entries[i] else metadata_entries[i]["negative_prompt"],
                            workspace = task_data.use_gallery,
                            scheduler_name = metadata_entries[i]["Scheduler"] if "Scheduler" in metadata_entries[i] else metadata_entries[i]["scheduler_name"],
                            use_text_encoder_model = task_data.use_text_encoder_model
                        ))
                        session.commit()
                        session.close()
                except Exception as exception:
                    print("Error saving images to gallery", f"index: {i}", "task data: ", task_data, "metadata entries: ", metadata_entries, "exception: ", exception)
        
        if save_data.metadata_output_format:
            for metadata_output_format in save_data.metadata_output_format.split(","):
                if metadata_output_format.lower() in ["json", "txt", "embed"]:
                    save_dicts(
                        metadata_entries,
                        save_dir_path,
                        file_name=make_filename,
                        output_format=metadata_output_format,
                        file_format=output_format.output_format,
                    )
    else:
        make_filter_filename = make_filename_callback(
            app_config.get("filename_format", "$p_$tsb64"),
            req,
            task_data,
            file_number,
            now=now,
            suffix="filtered",
        )

        save_images(
            prepare_images_for_output_format(images, output_format.output_format),
            save_dir_path,
            file_name=make_filename,
            output_format=output_format.output_format,
            output_quality=output_format.output_quality,
            output_lossless=output_format.output_lossless,
        )
        save_images(
            prepare_images_for_output_format(filtered_images, output_format.output_format),
            save_dir_path,
            file_name=make_filter_filename,
            output_format=output_format.output_format,
            output_quality=output_format.output_quality,
            output_lossless=output_format.output_lossless,
        )
        if save_data.metadata_output_format:
            for metadata_output_format in save_data.metadata_output_format.split(","):
                if metadata_output_format.lower() in ["json", "txt", "embed"]:
                    save_dicts(
                        metadata_entries,
                        save_dir_path,
                        file_name=make_filter_filename,
                        output_format=metadata_output_format,
                        file_format=output_format.output_format,
                    )


def get_metadata_entries_for_request(
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
):
    metadata = get_printable_request(req, task_data, models_data, output_format, save_data)

    # if text, format it in the text format expected by the UI
    is_txt_format = save_data.metadata_output_format and "txt" in save_data.metadata_output_format.lower().split(",")
    if is_txt_format:

        def format_value(value):
            if isinstance(value, list):
                return ", ".join([str(it) for it in value])
            return value

        metadata = {
            TASK_TEXT_MAPPING[key]: format_value(val) for key, val in metadata.items() if key in TASK_TEXT_MAPPING
        }

    entries = [metadata.copy() for _ in range(req.num_outputs)]
    for i, entry in enumerate(entries):
        entry["Seed" if is_txt_format else "seed"] = req.seed + i

    return entries


def get_printable_request(
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
):
    req_metadata = req.dict()
    task_data_metadata = task_data.dict()
    task_data_metadata.update(output_format.dict())
    task_data_metadata.update(save_data.dict())

    app_config = app.getConfig()
    using_diffusers = app_config.get("backend", "ed_diffusers") in ("ed_diffusers", "webui")

    # Save the metadata in the order defined in TASK_TEXT_MAPPING
    metadata = {}
    for key in TASK_TEXT_MAPPING.keys():
        if key in req_metadata:
            metadata[key] = req_metadata[key]
        elif key in task_data_metadata:
            metadata[key] = task_data_metadata[key]

        if key == "use_embeddings_model" and task_data_metadata[key] and using_diffusers:
            embeddings_used = models_data.model_paths["embeddings"]
            embeddings_used = embeddings_used if isinstance(embeddings_used, list) else [embeddings_used]

            metadata["use_embeddings_model"] = embeddings_used if len(embeddings_used) > 0 else None

    # Clean up the metadata
    if req.init_image is None and "prompt_strength" in metadata:
        del metadata["prompt_strength"]
    if task_data.use_upscale is None and "upscale_amount" in metadata:
        del metadata["upscale_amount"]
    if task_data.use_hypernetwork_model is None and "hypernetwork_strength" in metadata:
        del metadata["hypernetwork_strength"]
    if task_data.use_lora_model is None and "lora_alpha" in metadata:
        del metadata["lora_alpha"]
    if task_data.use_upscale != "latent_upscaler" and "latent_upscaler_steps" in metadata:
        del metadata["latent_upscaler_steps"]
    if task_data.use_controlnet_model is None and "control_filter_to_apply" in metadata:
        del metadata["control_filter_to_apply"]

    if using_diffusers:
        for key in (x for x in ["use_hypernetwork_model", "hypernetwork_strength"] if x in metadata):
            del metadata[key]
    else:
        for key in (
            x
            for x in [
                "use_lora_model",
                "lora_alpha",
                "clip_skip",
                "tiling",
                "latent_upscaler_steps",
                "use_controlnet_model",
                "control_filter_to_apply",
            ]
            if x in metadata
        ):
            del metadata[key]

    return metadata


def make_filename_callback(
    filename_format: str,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    folder_img_number: int,
    suffix=None,
    now=None,
):
    if now is None:
        now = time.time()

    def make_filename(i):
        name = format_file_name(filename_format, req, task_data, now, i, folder_img_number)
        name = name if suffix is None else f"{name}_{suffix}"

        return name

    return make_filename


def _calculate_img_number(save_dir_path: str, task_data: RenderTaskData):
    def get_highest_img_number(accumulator: int, file: os.DirEntry) -> int:
        if not file.is_file:
            return accumulator

        if len(list(filter(lambda e: file.name.endswith(e), app.IMAGE_EXTENSIONS))) == 0:
            return accumulator

        get_highest_img_number.number_of_images = get_highest_img_number.number_of_images + 1

        number_match = img_number_regex.match(file.name)
        if not number_match:
            return accumulator

        file_number = number_match.group().lstrip("0")

        # Handle 00000
        return int(file_number) if file_number else 0

    get_highest_img_number.number_of_images = 0

    highest_file_number = -1

    if os.path.isdir(save_dir_path):
        existing_files = list(os.scandir(save_dir_path))
        highest_file_number = reduce(get_highest_img_number, existing_files, -1)

    calculated_img_number = max(highest_file_number, get_highest_img_number.number_of_images - 1)

    if task_data.session_id in _calculate_img_number.session_img_numbers:
        calculated_img_number = max(
            _calculate_img_number.session_img_numbers[task_data.session_id],
            calculated_img_number,
        )

    calculated_img_number = calculated_img_number + 1

    _calculate_img_number.session_img_numbers[task_data.session_id] = calculated_img_number
    return calculated_img_number


_calculate_img_number.session_img_numbers = {}


def calculate_img_number(save_dir_path: str, task_data: RenderTaskData):
    return ImageNumber(lambda: _calculate_img_number(save_dir_path, task_data))
