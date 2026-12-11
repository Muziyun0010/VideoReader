"""Optional dedicated browser account. Use the platform's normal web UI.

No credential export, private API writes, automatic login or CAPTCHA handling.
An action is a preview until explicitly approved for the verified account.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

import video_reader as vr

HOME="https://www.bilibili.com/"
DYNAMIC="https://t.bilibili.com/"
UPLOAD="https://member.bilibili.com/platform/upload/video/frame"
ROOT=Path(__file__).resolve().parent
ACTIONS=("open","like","favorite","follow","comment","danmaku","dynamic","upload")


def profile_path():
    # Deliberately separate from the user's ordinary browser profile, the
    # media cache and any shared/distributed project files.
    value=os.environ.get("VIDEO_READER_BILIBILI_PROFILE")
    return Path(value).expanduser().resolve() if value else (ROOT/".bilibili-profile").resolve()


def _channel():
    return os.environ.get("VIDEO_READER_BROWSER_CHANNEL") or ("msedge" if os.name=="nt" else "chrome")


@contextmanager
def browser(*,headless=True,create=False):
    """Retain the old call signature; account browsers now stay visible."""
    from bilibili_browser import connect
    with connect(profile_path(),_channel(),create=create) as context:
        yield context


def open_browser():
    from bilibili_browser import ensure
    ensure(profile_path(),_channel())
    return {"status":"browser_open","note":"Dedicated browser is independent of tool calls. Close it normally to end the session."}


def _identity(context):
    # Read the ordinary site's session status, without serializing cookies
    # or the full account response to the caller.
    response=None
    try:
        response=context.request.get("https://api.bilibili.com/x/web-interface/nav",
                    headers={"Referer":HOME},timeout=12000,max_redirects=0)
        if response.status in (401,403,412,429):
            raise vr.VideoError("Bilibili requires login or verification in the normal browser.")
        data=response.json().get("data") or {}
        if not data.get("isLogin"):
            return None
        mid=int(data.get("mid") or 0)
        if mid<=0:
            return None
        return {"account_id":mid,"name":str(data.get("uname") or "")[:100]}
    except vr.VideoError:
        raise
    except Exception:
        raise vr.VideoError("Could not verify the Bilibili session.") from None
    finally:
        if response is not None:
            response.dispose()


def status():
    if not (profile_path()/"Local State").is_file():
        return {"status":"not_configured","login_command":"python video_reader.py bili-account login"}
    with browser() as context:
        account=_identity(context)
        return {"status":"logged_in" if account else "login_required","account":account}


def login():
    """Open an independent session for normal interactive site login."""
    with browser(headless=False,create=True) as context:
        account=_identity(context)
        if account:
            return {"status":"logged_in","account":account}
        page=_page_for(context,HOME)
        page.bring_to_front()
        return {"status":"login_required","note":"Log in on the open Bilibili page. The browser remains open; call account status after login."}


@contextmanager
def browsing_client():
    """Use the dedicated browser's normal cookie jar, without exporting it."""
    from video_browse import Client,HOSTS,HEADERS,MAX_RESPONSE
    import browse_cache as memo
    class BrowserClient(Client):
        def __init__(self,context,account):
            self.context=context
            self.account=account
            self.credentials_configured=True
            self._wbi=None

        def read(self,url):
            if urlsplit(url).scheme!="https" or urlsplit(url).hostname not in HOSTS:
                raise vr.VideoError("Unexpected browsing endpoint.")
            response=None
            memo.before_request()
            try:
                response=self.context.request.get(url,headers=HEADERS,
                            timeout=15000,max_redirects=0)
                if response.status!=200:
                    if response.status in (401,403,412,429):
                        memo.restrict(f"Bilibili restricted the request (HTTP {response.status}); no automatic retry.")
                    raise vr.VideoError(f"Bilibili request stopped (HTTP {response.status}).")
                body=response.body()
                if len(body)>MAX_RESPONSE:
                    raise vr.VideoError("Bilibili response exceeds the browsing size limit.")
                return body
            except vr.VideoError:
                raise
            except Exception:
                raise vr.VideoError("Bilibili browser-session request failed.") from None
            finally:
                if response is not None:
                    response.dispose()
    with browser() as context:
        account=_identity(context)
        if not account:
            raise vr.VideoError("Dedicated Bilibili account needs login.")
        yield BrowserClient(context,account)


def _required(value,label,maximum):
    if not isinstance(value,str) or not value.strip() or len(value)>maximum:
        raise vr.VideoError(f"{label} must contain 1–{maximum} characters.")
    return value.strip()


def _upload_file(value):
    if not value:
        raise vr.VideoError("Provide an existing video file.")
    p=Path(value).expanduser().resolve()
    if not p.is_file() or p.suffix.lower() not in (".mp4",".mov",".mkv",".webm",".avi",".m4v",".flv"):
        raise vr.VideoError("Provide an existing supported video file.")
    # A remote MCP caller must never use upload as arbitrary local-file
    # exfiltration. Require an explicitly configured allowed upload root.
    root=os.environ.get("VIDEO_READER_BILIBILI_UPLOAD_ROOT")
    if not root or not p.is_relative_to(Path(root).expanduser().resolve()):
        raise vr.VideoError("File must be inside the explicitly configured VIDEO_READER_BILIBILI_UPLOAD_ROOT.")
    return p


def preview(operation,source=None,text=None,at=None,author_id=None,file=None,title=None,
            description=None,tags=None,folder=None):
    from video_browse import _source
    if operation not in ACTIONS:
        raise vr.VideoError("Unknown Bilibili account operation.")
    out={"operation":operation,"status":"preview","not_sent":True}
    if operation in ("open","like","favorite","comment","danmaku") or operation=="follow" and source:
        bvid,part=_source(source)
        out.update(source=bvid,part=part or 1,
                   url=HOME+"video/"+bvid+"/"+(f"?p={part}" if part and part!=1 else ""))
    if operation=="follow" and not source:
        if not isinstance(author_id,int) or isinstance(author_id,bool) or author_id<=0:
            raise vr.VideoError("Provide an author ID or a video source.")
        out.update(author_id=author_id,url=f"https://space.bilibili.com/{author_id}")
    if operation=="favorite":
        out["folder"]=_required(folder,"Favorite folder",80)
    if operation in ("comment","danmaku","dynamic"):
        out["text"]=_required(text,"Text",100 if operation=="danmaku" else 1000)
    if operation=="danmaku":
        if not isinstance(at,(int,float)) or not math.isfinite(at) or at<0:
            raise vr.VideoError("Danmaku requires a finite nonnegative video timestamp.")
        out["time"]=float(at)
    if operation=="dynamic":
        out["url"]=DYNAMIC
    if operation=="upload":
        p=_upload_file(file)
        s=p.stat()
        out.update(url=UPLOAD,file=str(p),file_size=s.st_size,file_mtime_ns=s.st_mtime_ns,
                   title=_required(title,"Video title",80),
                   description=(description or "")[:2000],
                   tags=[_required(t,"Tag",40) for t in (tags or [])[:10]])
    out["note"]="Preview only. The local browser account and action must be explicitly approved before sending."
    return out


def _same_target(page,url):
    got=urlsplit(page.url)
    want=urlsplit(url)
    if got.scheme!="https" or got.hostname!=want.hostname:
        return False
    if want.path.startswith("/video/"):
        from urllib.parse import parse_qs
        return (got.path.rstrip("/")==want.path.rstrip("/") and
                parse_qs(got.query).get("p",["1"])[0]==parse_qs(want.query).get("p",["1"])[0])
    return got.scheme=="https" and got.hostname==want.hostname and (
        got.path.rstrip("/")==want.path.rstrip("/") or want.hostname=="member.bilibili.com"
        and got.path.startswith("/platform/upload/"))


def _page_for(context,url):
    # Reuse the exact page instead of creating a new page for every action.
    for page in context.pages:
        if not page.is_closed() and _same_target(page,url):
            return page
    page=context.new_page()
    page.goto(url,wait_until="domcontentloaded",timeout=30000)
    return page


def _unique_visible(page,selector,timeout=8000):
    locator=page.locator(selector)
    # Playwright locators pierce open shadow roots and wait for native UI.
    locator.first.wait_for(state="visible",timeout=timeout)
    visible=locator.filter(visible=True)
    if visible.count()!=1:
        raise vr.VideoError("The expected site control is ambiguous or unavailable; no action was sent.")
    return visible.first


def _pause(page):
    video=page.locator("video").first
    if video.count():
        video.evaluate("(v)=>v.pause()")


def _response_ok(response):
    try:
        d=response.json()
        code=d.get("code")
        return {"status":"sent" if response.ok and code==0 else "platform_rejected",
                "platform_code":code,"http_status":response.status}
    except Exception:
        return {"status":"unverified","http_status":response.status,
                "note":"Check the official page before retrying; no automatic repeat."}


def _send_click(page,control,endpoints):
    # Observe the normal UI's request, never synthesize a private write API.
    from playwright.sync_api import TimeoutError
    try:
        with page.expect_response(lambda r: r.request.method=="POST"
                   and urlsplit(r.url).hostname=="api.bilibili.com"
                   and any(urlsplit(r.url).path==x for x in endpoints),timeout=12000) as info:
            control.click(timeout=8000)
        return _response_ok(info.value)
    except TimeoutError:
        return {"status":"unverified","note":"No definitive submission response. Check the official page; do not retry automatically."}


def _approved_locally(account,draft):
    # Local confirmation is for the exact text/target/account, not a
    # general grant to post as the user's account. Fail closed on headless
    # or noninteractive environments.
    try:
        import tkinter as tk
        from tkinter import messagebox
        root=tk.Tk()
        root.withdraw()
        try:
            content={k:v for k,v in draft.items() if k not in ("status","note","not_sent","file_mtime_ns")}
            return messagebox.askyesno("VideoReader Bilibili",
                f"Account: {account['name']} ({account['account_id']})\n\n"
                +json.dumps(content,ensure_ascii=False,indent=2)
                +"\n\nApprove this specific action?",parent=root)
        finally:
            root.destroy()
    except Exception:
        return False


def execute(draft,account_id,*,interactive=False):
    if not isinstance(account_id,int) or isinstance(account_id,bool) or account_id<=0:
        raise vr.VideoError("Specify the dedicated account ID returned by account status.")
    op=draft["operation"]
    manual=op in ("open","dynamic","upload")
    with browser(headless=not (interactive or manual)) as context:
        account=_identity(context)
        if not account or account["account_id"]!=account_id:
            raise vr.VideoError("The browser is not logged in as the explicitly selected account.")
        if not _approved_locally(account,draft):
            return {**draft,"status":"not_approved"}
        if op=="upload":
            p=_upload_file(draft["file"])
            st=p.stat()
            if (st.st_size,st.st_mtime_ns)!=(draft["file_size"],draft["file_mtime_ns"]):
                raise vr.VideoError("Video file changed after preview.")
        page=_page_for(context,draft["url"])
        if not _same_target(page,draft["url"]):
            raise vr.VideoError("The site redirected to another page. Complete login or verification yourself.")
        page.bring_to_front()
        if op=="open":
            return {"status":"opened","account":account,"source":draft["source"],
                    "note":"The native video page remains open. Playback is not assumed or fabricated."}
        if op not in ("open","dynamic","upload"):
            _pause(page)
        if op=="like":
            button=_unique_visible(page,".video-like")
            # Do not toggle an already liked video off.
            classes=button.get_attribute("class") or ""
            title=button.get_attribute("title") or ""
            if re.search(r"(?:^|\s)(?:on|active|liked)(?:\s|$)",classes) or "取消点赞" in title or "已点赞" in title:
                return {"status":"already_liked","account":account,"source":draft["source"]}
            result=_send_click(page,button,("/x/web-interface/archive/like",))
        elif op=="follow":
            button=_unique_visible(page,".follow-btn.not-follow")
            if "关注" not in button.inner_text():
                raise vr.VideoError("The native follow control is not in the expected state.")
            result=_send_click(page,button,("/x/relation/modify",))
        elif op=="favorite":
            _unique_visible(page,".video-fav").click()
            # Only select the named, visible folder; never choose an
            # arbitrary favorite folder or remove an existing selection.
            row=page.get_by_text(draft["folder"],exact=True).filter(visible=True)
            row.first.wait_for(state="visible",timeout=8000)
            if row.count()!=1:
                raise vr.VideoError("The requested favorite folder is ambiguous or absent.")
            checkbox=row.first.locator("xpath=ancestor::*[.//input[@type='checkbox']][1]").locator("input[type=checkbox]")
            if checkbox.count()!=1:
                raise vr.VideoError("Could not verify the favorite folder selection.")
            if checkbox.is_checked():
                return {"status":"already_favorited","account":account,"source":draft["source"],"folder":draft["folder"]}
            checkbox.check()
            save=page.get_by_text("确定",exact=True).filter(visible=True)
            if save.count()!=1:
                raise vr.VideoError("The favorite confirmation control is ambiguous.")
            result=_send_click(page,save,("/x/v3/fav/resource/deal",))
        elif op=="danmaku":
            video=_unique_visible(page,"video")
            duration=video.evaluate("(v)=>v.duration")
            if not isinstance(duration,(int,float)) or not math.isfinite(duration) or draft["time"]>=duration:
                raise vr.VideoError("Danmaku timestamp is outside the actual player duration.")
            video.evaluate("(v,t)=>{v.pause();v.currentTime=t}",draft["time"])
            page.wait_for_function("(t)=>{const v=document.querySelector('video');return v&&!v.seeking&&Math.abs(v.currentTime-t)<0.2}",arg=draft["time"],timeout=8000)
            field=_unique_visible(page,"input.bpx-player-dm-input, .bpx-player-dm-input input, textarea.bpx-player-dm-input")
            field.fill(draft["text"])
            result=_send_click(page,_unique_visible(page,".bpx-player-dm-btn-send"),("/x/v2/dm/post",))
        elif op=="comment":
            field=_unique_visible(page,"bili-comments textarea, bili-comments [contenteditable=true]")
            field.fill(draft["text"])
            button=page.get_by_text("发布",exact=True).filter(visible=True)
            if button.count()!=1:
                raise vr.VideoError("Comment publish control is ambiguous; nothing sent.")
            result=_send_click(page,button,("/x/v2/reply/add",))
        else:
            # A first-time publishing form can require category, copyright,
            # cover, audience or moderation inputs. Keep the real page open
            # in a local interactive session; the user handles its final
            # review and confirms on Bilibili itself.
            if op=="upload":
                file_input=page.locator("input[type=file]")
                file_input.first.wait_for(state="attached",timeout=15000)
                video_inputs=page.locator("input[type=file][accept*='video'], input[type=file][accept*='.mp4']")
                if video_inputs.count()==1:
                    video_inputs.set_input_files(draft["file"])
                elif file_input.count()==1:
                    file_input.set_input_files(draft["file"])
                else:
                    raise vr.VideoError("Video upload control is ambiguous; no file transferred.")
                # Let the official uploader create its normal draft before
                # attempting to fill fields. Only fill an unambiguous field.
                for label,value in (("标题",draft["title"]),("简介",draft["description"])):
                    if not value:
                        continue
                    try:
                        field=page.get_by_placeholder(re.compile(label)).filter(visible=True)
                        field.first.wait_for(state="visible",timeout=8000)
                        if field.count()==1:
                            field.fill(value)
                    except Exception:
                        print("Review and fill the remaining upload metadata on the official page.",file=sys.stderr)
            if op=="dynamic":
                try:
                    field=_unique_visible(page,"[contenteditable=true], textarea")
                    field.fill(draft["text"])
                except Exception:
                    print("The dynamic editor requires manual input.",file=sys.stderr)
            result={"status":"local_review_required",
                    "note":"The native form stays open for review and submission. Publication has not been verified."}
        return {**result,"account":account,"operation":op,"source":draft.get("source")}


def account_action(operation,source=None,text=None,at=None,author_id=None,file=None,
                   title=None,description=None,tags=None,folder=None,
                   account_id=None,confirmed=False):
    if operation=="status":
        return status()
    if operation=="browser":
        return open_browser()
    draft=preview(operation,source,text,at,author_id,file,title,description,tags,folder)
    if not confirmed:
        return draft
    return execute(draft,account_id)


def cli(args):
    if args.operation=="login":
        return login()
    if args.operation=="status":
        return status()
    if args.operation=="browser":
        return open_browser()
    draft=preview(args.operation,args.source,args.text,args.time,args.author_id,
                  args.file,args.title,args.description,args.tags,args.folder)
    if not sys.stdin.isatty():
        return draft
    print(json.dumps(draft,ensure_ascii=False,indent=2),file=sys.stderr)
    if not args.account_id:
        print("No action sent. Specify --account-id from bili-account status to execute.",file=sys.stderr)
        return draft
    return execute(draft,args.account_id,interactive=True)
