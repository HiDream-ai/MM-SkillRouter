from .io import document


def image_file(root, relative):
    if not relative:
        return ""
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or invalid image: {relative}")
    return str(path)


def card(root, skill):
    return {"skill_id":skill["skill_id"],"retrieval_text":document(skill),
            "image_overview":image_file(root, skill["selected_cards"][0])}

