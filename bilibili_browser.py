"""Attach to a dedicated, independently running Chromium browser.

The browser belongs to the local user, not to a tool invocation. CDP is
restricted to a loopback listener owned by the dedicated profile process.
No browser disguise, credential export or challenge handling.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import video_reader as vr


def _profile_processes(profile):
    if importlib.util.find_spec("psutil") is None:
        raise vr.VideoError("Persistent account browser requires the optional psutil package.")
    import psutil
    target=os.path.normcase(str(profile.resolve()))
    result=[]
    for proc in psutil.process_iter(["name","cmdline"]):
        try:
            if (proc.info["name"] or "").lower() not in (
                    "msedge.exe","chrome.exe","chromium.exe","msedge","chrome","chromium",
                    "google chrome","microsoft edge","chromium-browser"):
                continue
            args=proc.info["cmdline"] or []
            if any(a.startswith("--type=") for a in args):
                continue
            for arg in args:
                if arg.startswith("--user-data-dir="):
                    if os.path.normcase(str(Path(arg.split("=",1)[1].strip('"')).resolve()))==target:
                        result.append(proc)
                    break
        except (psutil.AccessDenied,psutil.NoSuchProcess,OSError,ValueError):
            continue
    return result


def _executable(channel):
    explicit=os.environ.get("VIDEO_READER_BROWSER_EXECUTABLE")
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise vr.VideoError("Configured browser executable is unavailable.")
    candidates=[]
    names={"msedge":("msedge","microsoft-edge","microsoft-edge-stable"),
           "chrome":("chrome","google-chrome","google-chrome-stable","chromium","chromium-browser")}
    if channel not in names:
        raise vr.VideoError("Use an existing Edge or Chrome browser, or configure its executable.")
    for name in names[channel]:
        found=shutil.which(name)
        if found:
            candidates.append(Path(found))
    if os.name=="nt":
        suffix=("Microsoft/Edge/Application/msedge.exe" if channel=="msedge"
                else "Google/Chrome/Application/chrome.exe")
        for env in ("PROGRAMFILES(X86)","PROGRAMFILES","LOCALAPPDATA"):
            if os.environ.get(env):
                candidates.append(Path(os.environ[env])/suffix)
    elif __import__("sys").platform=="darwin":
        app="Microsoft Edge" if channel=="msedge" else "Google Chrome"
        candidates.append(Path("/Applications")/(app+".app")/"Contents/MacOS"/app)
    return next((p.resolve() for p in candidates if p.is_file()),None)


def endpoint(profile):
    """Return an owned loopback endpoint, never an arbitrary configured URL."""
    import psutil
    try:
        rows=(profile/"DevToolsActivePort").read_text(encoding="utf-8").splitlines()
        port=int(rows[0])
        if not 1<=port<=65535 or len(rows)<2 or not re.fullmatch(r"/devtools/browser/[0-9a-fA-F-]+",rows[1]):
            return None
    except (OSError,ValueError,IndexError):
        return None
    processes=_profile_processes(profile)
    for proc in processes:
        try:
            listeners=[c for c in proc.net_connections(kind="tcp")
                       if c.status==psutil.CONN_LISTEN and c.laddr and c.laddr.port==port]
            if listeners and all(c.laddr.ip in ("127.0.0.1","::1") for c in listeners):
                return "http://127.0.0.1:"+str(port)
        except (psutil.AccessDenied,psutil.NoSuchProcess,OSError):
            continue
    return None


def ensure(profile,channel,url="https://www.bilibili.com/"):
    """Open a real, separate browser; leave it running after disconnect."""
    if importlib.util.find_spec("psutil") is None:
        raise vr.VideoError("Persistent account browser requires psutil.")
    current=endpoint(profile)
    if current:
        return current
    if _profile_processes(profile):
        raise vr.VideoError("The dedicated browser is already open without an attachable session. "
                            "Keep using its window, or close only that dedicated window once and run bili-account browser.")
    exe=_executable(channel)
    if exe is None:
        raise vr.VideoError("No compatible installed browser found.")
    profile.mkdir(parents=True,exist_ok=True)
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0
    subprocess.Popen([str(exe),"--user-data-dir="+str(profile),
                      "--remote-debugging-address=127.0.0.1","--remote-debugging-port=0",
                      "--new-window",url],
                     cwd=str(exe.parent),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL,creationflags=flags,start_new_session=os.name!="nt")
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        current=endpoint(profile)
        if current:
            return current
        time.sleep(.2)
    raise vr.VideoError("Dedicated browser opened, but its local attach endpoint is unavailable.")


@contextmanager
def connect(profile,channel,*,create=False):
    if not create and not (profile/"Local State").is_file():
        raise vr.VideoError("Dedicated Bilibili account is not configured. Run bili-account login.")
    if importlib.util.find_spec("playwright") is None:
        raise vr.VideoError("Optional account browser requires Playwright.")
    from playwright.sync_api import sync_playwright,Error
    address=ensure(profile,channel)
    with sync_playwright() as p:
        try:
            remote=p.chromium.connect_over_cdp(address,is_local=True,timeout=10000)
            contexts=remote.contexts
            if len(contexts)!=1:
                raise vr.VideoError("Unexpected number of dedicated browser contexts.")
            context=contexts[0]
        except Error:
            raise vr.VideoError("Could not attach to the dedicated browser; its window was left open.") from None
        # Disconnect the tool driver without closing the real browser,
        # its default context, or any of the user's pages.
        yield context
