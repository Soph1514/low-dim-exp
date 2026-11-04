CATEGORIES = ["normal_inflammation", "low_grade", "high_grade", "malignant"]
SUBCATEGORIES = [
    "normal_inflammation", "hpv", "cin1", "cin2", "cin3",
    "squamous_carcinoma", "adenocarcinoma", "cgin", "other",
]


def label_index(task: str, category: str, subcategory: str) -> int:
    """Turn a slide's category and subcategory into the integer class for a task."""
    if task == "binary":
        return int(category == "malignant")
    if task == "4class":
        return CATEGORIES.index(category)
    if task == "9class":
        return SUBCATEGORIES.index(subcategory)
    raise ValueError(f"unknown task: {task!r}")