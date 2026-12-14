from PIL import Image

def new_session(model_name: str) -> object: ...

def remove(
    data: Image.Image, *, session: object,
    alpha_matting: bool, alpha_matting_foreground_threshold: int,
    alpha_matting_background_threshold: int, alpha_matting_erode_size: int,
    only_mask: bool,
) -> Image.Image | bytes: ...
