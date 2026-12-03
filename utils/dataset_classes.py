import os


def canonical_class_name(class_name):
    """Normalize folder names so class ordering stays consistent across the app."""
    return class_name.strip().lower().replace(" ", "_")


def discover_dataset_classes(dataset_path):
    """Return dataset class folder names in stable label order."""
    if not os.path.isdir(dataset_path):
        return []

    class_names = []
    for name in sorted(os.listdir(dataset_path)):
        full_path = os.path.join(dataset_path, name)
        if os.path.isdir(full_path):
            class_names.append(canonical_class_name(name))

    return class_names


def display_class_name(class_name):
    """Convert a folder name into the label shown to users."""
    return canonical_class_name(class_name).replace("_", " ").title()


def class_label_map(dataset_path):
    class_names = discover_dataset_classes(dataset_path)
    return {class_name: index for index, class_name in enumerate(class_names)}