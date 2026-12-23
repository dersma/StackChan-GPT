import os
import subprocess
import json
import re
import shutil


def apply_repo_patch(path, patch_path):
    # Normalize Windows patch checkouts in memory; Git still handles the
    # dependency's own checkout line-ending rules.
    with open(patch_path, "rb") as patch_file:
        patch_data = patch_file.read().replace(b"\r\n", b"\n")

    command = ["git", "-C", path, "apply"]
    check_result = subprocess.run(
        command + ["--check", "-"], input=patch_data, capture_output=True
    )
    if check_result.returncode == 0:
        subprocess.run(command + ["-"], input=patch_data, check=True)
        print(f"Applied patch {patch_path} to {path}")
        return

    reverse_result = subprocess.run(
        command + ["--reverse", "--check", "-"],
        input=patch_data,
        capture_output=True,
    )
    if reverse_result.returncode == 0:
        print(f"Patch {patch_path} is already applied to {path}")
        return

    detail = check_result.stderr.decode(errors="replace").strip()
    raise RuntimeError(
        f"Patch {patch_path} cannot be applied to {path} and is not already applied. "
        f"Resolve the dependency changes before retrying.\n{detail}"
    )


def clone_or_update_repo(
    repo_url, path, ref=None, with_submodules=False, patch_path=None
):
    if not os.path.exists(path):
        subprocess.run(["git", "clone", repo_url, path], check=True)
    else:
        subprocess.run(["git", "-C", path, "fetch"], check=True)

    if ref:
        subprocess.run(["git", "-C", path, "checkout", ref], check=True)

    if with_submodules:
        subprocess.run(
            ["git", "-C", path, "submodule", "update", "--init", "--recursive"],
            check=True,
        )

    # 应用 patch
    if patch_path:
        patch_full_path = (
            patch_path
            if os.path.isabs(patch_path)
            else os.path.join(os.getcwd(), patch_path)
        )
        apply_repo_patch(path, patch_full_path)


def fetch_dependencies():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "repos.json")

    with open(config_path) as f:
        repos = json.load(f)

    for repo in repos:
        repo_path = os.path.join(script_dir, repo["path"])
        branch = repo.get("branch")
        with_submodules = repo.get("with_submodules", False)
        patch = repo.get("patch")
        if patch and not os.path.isabs(patch):
            patch = os.path.join(script_dir, patch)
        clone_or_update_repo(repo["url"], repo_path, branch, with_submodules, patch)
        for extra_patch in repo.get("extra_patches", []):
            full_path = (
                extra_patch
                if os.path.isabs(extra_patch)
                else os.path.join(script_dir, extra_patch)
            )
            apply_repo_patch(repo_path, full_path)
        for component in repo.get("expose_components", []):
            source = os.path.join(repo_path, "components", component)
            destination = os.path.join(script_dir, "components", component)
            if not os.path.isdir(source):
                raise RuntimeError(f"Missing component {component} in {repo_path}")
            if os.path.isdir(destination):
                shutil.rmtree(destination)
            shutil.copytree(source, destination)
            # av_render only uses the stable esp_codec_dev playback API; keep
            # StackChan-GPT's pinned esp_codec_dev 1.6.x instead of pulling 2.x.
            if component == "av_render":
                manifest_path = os.path.join(destination, "idf_component.yml")
                with open(manifest_path, "r", encoding="utf-8") as manifest_file:
                    manifest_text = manifest_file.read()
                manifest_text = re.sub(
                    r'espressif/esp_codec_dev:\s*"\^2\.0\.0-beta1"',
                    'espressif/esp_codec_dev: "~1.6.2"',
                    manifest_text,
                )
                with open(manifest_path, "w", encoding="utf-8") as manifest_file:
                    manifest_file.write(manifest_text)


if __name__ == "__main__":
    fetch_dependencies()
