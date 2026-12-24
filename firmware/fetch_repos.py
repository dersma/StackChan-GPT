import io
import os
import re
import subprocess
import json
import shutil
import urllib.request
import zipfile

# esp_capture 1.0.4 matches the WebRTC stack pinned by stack-chan-go. Its
# manifest asks for esp_codec_dev 2.x, but the capture code only uses the
# stable open/read/close API available in StackChan-GPT's 1.6.x.
COMPONENT_ARCHIVES = [
    (
        "esp_capture",
        "https://components-file.espressif.com/components/espressif/esp_capture/1.0.4/espressif__esp_capture-v1.0.4.zip",
    ),
]


def fetch_component_archive(name, url):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    destination = os.path.join(script_dir, "components", name)
    if os.path.isdir(destination):
        shutil.rmtree(destination)
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    skipped = ("examples/", "test_apps/", "docs/")
    for member in archive.infolist():
        if member.is_dir() or member.filename.startswith(skipped):
            continue
        if member.filename.endswith(("README.md", "README_CN.md", "Doxyfile")):
            continue
        archive.extract(member, destination)
    manifest_path = os.path.join(destination, "idf_component.yml")
    with open(manifest_path, "r", encoding="utf-8") as manifest_file:
        manifest_text = manifest_file.read()
    manifest_text = re.sub(
        r"(espressif/esp_codec_dev:\s*\n\s*version:\s*)\S+",
        r"\g<1>~1.6.2",
        manifest_text,
    )
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        manifest_file.write(manifest_text)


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
            # av_render's I2S helper only uses the stable esp_codec_dev API.
            if component == "av_render":
                manifest_path = os.path.join(destination, "idf_component.yml")
                with open(manifest_path, "r", encoding="utf-8") as manifest_file:
                    manifest_text = manifest_file.read()
                manifest_text = re.sub(
                    r"(espressif/esp_codec_dev:\s*)\S+",
                    r'\g<1>"~1.6.2"',
                    manifest_text,
                )
                with open(manifest_path, "w", encoding="utf-8") as manifest_file:
                    manifest_file.write(manifest_text)
            # Register the signaling wrapper and impl before impl->start().
            # Our live signaling invokes on_connected synchronously inside
            # start(); without this fix esp_webrtc's pc_on_msg runs while
            # rtc->signaling is still NULL, so sending the SDP offer fails.
            if component == "esp_webrtc":
                signaling_path = os.path.join(destination, "src", "esp_peer_signaling.c")
                with open(signaling_path, "r", encoding="utf-8") as signaling_file:
                    signaling_text = signaling_file.read()
                old_signaling = """    signaling_wrapper_t *sig = calloc(1, sizeof(signaling_wrapper_t));
    if (sig == NULL) {
        return ESP_PEER_ERR_NO_MEM;
    }
    int ret = impl->start(cfg, &sig->sig_handle);
    if (ret != ESP_PEER_ERR_NONE) {
        free(sig);
        return ret;
    }
    sig->impl = *impl;
    *handle = sig;
    return ret;"""
                new_signaling = """    signaling_wrapper_t *sig = calloc(1, sizeof(signaling_wrapper_t));
    if (sig == NULL) {
        return ESP_PEER_ERR_NO_MEM;
    }
    sig->impl = *impl;
    *handle = sig;
    int ret = impl->start(cfg, &sig->sig_handle);
    if (ret != ESP_PEER_ERR_NONE) {
        *handle = NULL;
        free(sig);
        return ret;
    }
    return ret;"""
                if old_signaling not in signaling_text:
                    raise RuntimeError(
                        "esp_peer_signaling.c changed; cannot apply signaling pre-registration patch"
                    )
                signaling_text = signaling_text.replace(old_signaling, new_signaling)
                with open(signaling_path, "w", encoding="utf-8") as signaling_file:
                    signaling_file.write(signaling_text)

                # Start pc_task only after signaling/on_connected completed.
                # Otherwise pc_task can enter peer_prepare and build the offer
                # while on_connected is still inside esp_peer_new_connection();
                # that call then clears b_offer_created after the offer exists,
                # so the SDP answer never moves the peer from gathering to
                # pairing (second session hangs after "Add remote").
                webrtc_path = os.path.join(destination, "src", "esp_webrtc.c")
                with open(webrtc_path, "r", encoding="utf-8") as webrtc_file:
                    webrtc_text = webrtc_file.read()
                old_task_start = """    // Set running flag
    rtc->running = true;
    media_lib_thread_handle_t thread;
    media_lib_thread_create_from_scheduler(&thread, "pc_task", pc_task, rtc);
    esp_capture_sink_cfg_t sink_cfg = {"""
                new_task_start = """    esp_capture_sink_cfg_t sink_cfg = {"""
                old_start_fn = """static int pc_start(webrtc_t *rtc, esp_peer_ice_server_cfg_t *server_info, int server_num)
{"""
                new_start_fn = """static void pc_start_task(webrtc_t *rtc)
{
    if (rtc->running || rtc->pc == NULL) {
        return;
    }
    rtc->running = true;
    media_lib_thread_handle_t thread;
    media_lib_thread_create_from_scheduler(&thread, "pc_task", pc_task, rtc);
}

static int pc_start(webrtc_t *rtc, esp_peer_ice_server_cfg_t *server_info, int server_num)
{"""
                old_enable = """        // Signaling already connected
        if (rtc->signaling_connected) {
            ret = esp_peer_new_connection(rtc->pc);
            // Let mainloop resume
            if (rtc->pause) {
                rtc->pause = false;
                SET_WAIT_BITS(PC_RESUME_BIT);
            }
        }
    } else {"""
                new_enable = """        // Signaling already connected
        if (rtc->signaling_connected) {
            ret = esp_peer_new_connection(rtc->pc);
            // Let mainloop resume
            if (rtc->pause) {
                rtc->pause = false;
                SET_WAIT_BITS(PC_RESUME_BIT);
            }
        }
        pc_start_task(rtc);
    } else {"""
                old_start_tail = """    int ret = esp_peer_signaling_start(&sig_cfg, rtc->rtc_cfg.signaling_impl, &rtc->signaling);
    if (ret != ESP_PEER_ERR_NONE) {
        ESP_LOGE(TAG, "Fail to start signaling");
        return ret;
    }
    return ret;
}"""
                new_start_tail = """    int ret = esp_peer_signaling_start(&sig_cfg, rtc->rtc_cfg.signaling_impl, &rtc->signaling);
    if (ret != ESP_PEER_ERR_NONE) {
        ESP_LOGE(TAG, "Fail to start signaling");
        return ret;
    }
    if (!rtc->pending_connect) {
        pc_start_task(rtc);
    }
    return ret;
}"""
                for old_text, new_text, label in (
                    (old_start_fn, new_start_fn, "pc_start_task helper"),
                    (old_task_start, new_task_start, "pc_start thread removal"),
                    (old_enable, new_enable, "enable_peer_connection task start"),
                    (old_start_tail, new_start_tail, "esp_webrtc_start task start"),
                ):
                    if old_text not in webrtc_text:
                        raise RuntimeError(
                            f"esp_webrtc.c changed; cannot apply patch ({label})"
                        )
                    webrtc_text = webrtc_text.replace(old_text, new_text, 1)
                with open(webrtc_path, "w", encoding="utf-8") as webrtc_file:
                    webrtc_file.write(webrtc_text)
    for name, url in COMPONENT_ARCHIVES:
        fetch_component_archive(name, url)


if __name__ == "__main__":
    fetch_dependencies()
