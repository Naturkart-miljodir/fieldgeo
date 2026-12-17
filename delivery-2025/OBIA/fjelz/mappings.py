from collections import OrderedDict


def create_class_mapping(class_names: list[str], start_index: int = 1) -> OrderedDict:
    """Creates an OrderedDict mapping indices to class names."""
    if len(class_names) != len(set(class_names)):
        raise ValueError("Duplicate class names found")
    return OrderedDict((i + start_index, name) for i, name in enumerate(class_names))


FJELL_CLASSES = [
    "NA-F",  # vann
    "NA-IA01",  # is
    "NA-TA01",  # nakent berg
    "NA-TA03",  # arktisk-alpin hei og leside
    "NA-TA04",  # arktisk-alpin grasmark
    "NA-TC08",  # snoleie
    "NA-TD01",  # rasmark
    "NA-TD06",  # rabbe
    "NA-TE02",  # aktiv skredmark
    "NA-TE05",  # oppfrysningsmark
    "NA-TG01",  # nakne losmasser
    "NA-VA01",  # apen jordvannsmyr
    "NA-VC03",  # grunnkilde
    "NA-VC04",  # vat- og kilde snoleie
]

FJELL_CLASS_MAPPING = create_class_mapping(FJELL_CLASSES)
DEFAULT_CLASS_MAPPING = FJELL_CLASS_MAPPING
