import base64
from io import BytesIO

from PIL import Image

from lmms_eval.tasks.mmbench import en_utils


def _canonical_categories(doc):
    if "L2-category" in doc:
        return doc
    return {**doc, "L2-category": doc["l2-category"]}


def mmbench_doc_to_visual(doc):
    if isinstance(doc.get("image"), str):
        image = Image.open(BytesIO(base64.b64decode(doc["image"], validate=True)))
        doc = {**doc, "image": image}
    return en_utils.mmbench_doc_to_visual(doc)


def mmbench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return en_utils.mmbench_doc_to_text(_canonical_categories(doc), lmms_eval_specific_kwargs)


def mmbench_process_results(doc, results):
    return en_utils.mmbench_process_results(_canonical_categories(doc), results)
