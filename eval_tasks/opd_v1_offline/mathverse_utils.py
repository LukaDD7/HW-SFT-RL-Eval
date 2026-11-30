from io import BytesIO

from PIL import Image

from lmms_eval.tasks.mathverse import utils as mathverse_utils


def mathverse_doc_to_visual(doc):
    image = doc.get("image")
    if isinstance(image, dict):
        if not image.get("bytes"):
            raise ValueError("MathVerse offline image has no embedded bytes")
        doc = {**doc, "image": Image.open(BytesIO(image["bytes"]))}
    return mathverse_utils.mathverse_doc_to_visual(doc)
