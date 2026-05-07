import os

def build_paths(data_path, methods):

    paths = {}

    for _, key, _ in methods:

        paths[f"FD {key}"] = os.path.join(
            data_path,
            f"fd_{key.lower()}"
        )

        paths[f"meshfree {key}"] = os.path.join(
            data_path,
            f"meshfree_{key.lower()}"
        )

    for p in paths.values():
        os.makedirs(p, exist_ok=True)

    return paths