"""Public Bilibili navigation, separate from VideoReader media observation."""
from __future__ import annotations

import hashlib
import html
import http.cookiejar
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPCookieProcessor, HTTPRedirectHandler
import xml.etree.ElementTree as ET
import zlib

import video_reader as vr
import browse_cache as memo

MODES=("home","popular","related","search","uploads","detail","comments","danmaku")
BASE="https://api.bilibili.com"
HOSTS={"api.bilibili.com","comment.bilibili.com"}
HEADERS={"User-Agent":"Mozilla/5.0","Referer":"https://www.bilibili.com/",
         "Accept":"application/json, application/xml, text/xml","Accept-Encoding":"identity"}
BV=re.compile(r"BV[0-9A-Za-z]{10}")
MAX_RESPONSE=8*1024*1024
WBI_ORDER=(46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,27,43,5,49,33,
           9,42,19,29,28,14,39,12,38,41,13,37,48,7,16,24,55,40,61,26,
           17,0,1,60,51,30,4,22,25,54,21,56,59,6,63,57,62,11,36,20,34,44,52)


def _source(source):
    if isinstance(source,str) and BV.fullmatch(source):
        return source,None
    if not isinstance(source,str):
        raise vr.VideoError("Provide a Bilibili BV ID or video URL.")
    u=urlsplit(source)
    if (u.scheme in ("https","http") and u.hostname in
            ("www.bilibili.com","bilibili.com","m.bilibili.com") and not u.username and not u.password):
        m=re.fullmatch(r"/video/(BV[0-9A-Za-z]{10})/?",u.path)
        if m:
            part=parse_qs(u.query).get("p",[None])[0]
            if part is not None and not re.fullmatch(r"[1-9]\d{0,4}",part):
                raise vr.VideoError("Invalid video part.")
            return m[1],int(part) if part else None
    raise vr.VideoError("Provide a Bilibili BV ID or video URL.")


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        u=urlsplit(newurl)
        if u.scheme!="https" or u.hostname not in HOSTS:
            raise vr.VideoError("Unexpected redirect from the browsing endpoint.")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def _cookie_file(explicit):
    if explicit:
        return Path(explicit).expanduser()
    value=os.environ.get("VIDEO_READER_BILIBILI_COOKIE_FILE")
    if value:
        return Path(value).expanduser()
    local=Path(__file__).resolve().parent/"video_reader.local.json"
    if local.is_file():
        try:
            value=vr.load_json(local).get("bilibili_cookie_file")
        except (OSError,ValueError):
            value=None
        if isinstance(value,str) and value:
            return Path(value).expanduser()
    return None


class Client:
    """Anonymous by default; optional user-configured local session, read-only."""
    def __init__(self,cookiefile=None):
        path=_cookie_file(cookiefile)
        self.credentials_configured=path is not None
        jar=http.cookiejar.CookieJar()
        if path is not None:
            try:
                stored=http.cookiejar.MozillaCookieJar(str(path))
                stored.load(ignore_discard=True,ignore_expires=False)
                for cookie in stored:
                    domain=cookie.domain.lstrip(".").lower()
                    if domain=="bilibili.com" or domain.endswith(".bilibili.com"):
                        jar.set_cookie(cookie)
            except (OSError,http.cookiejar.LoadError,ValueError):
                raise vr.VideoError("Could not read the configured local Bilibili session file.") from None
            if not len(jar):
                raise vr.VideoError("Configured session file contains no current Bilibili cookies.")
        self.opener=build_opener(_Redirect(),HTTPCookieProcessor(jar))
        self._wbi=None

    def read(self,url):
        if urlsplit(url).scheme!="https" or urlsplit(url).hostname not in HOSTS:
            raise vr.VideoError("Unexpected browsing endpoint.")
        memo.before_request()
        try:
            with self.opener.open(Request(url,headers=HEADERS),timeout=15) as response:
                body=response.read(MAX_RESPONSE+1)
                encoding=response.headers.get("Content-Encoding","").lower()
        except HTTPError as exc:
            if exc.code in (401,403,412,429):
                memo.restrict(f"Bilibili restricted the request (HTTP {exc.code}); no automatic retry.")
            raise vr.VideoError(f"Bilibili request failed (HTTP {exc.code}).") from None
        except (URLError,TimeoutError,OSError):
            raise vr.VideoError("Bilibili request failed or timed out.") from None
        if len(body)>MAX_RESPONSE:
            raise vr.VideoError("Bilibili response exceeds the browsing size limit.")
        if encoding in ("gzip","deflate"):
            body=_inflate(body,31 if encoding=="gzip" else zlib.MAX_WBITS,
                          raw_fallback=encoding=="deflate")
        return body

    def api(self,path,params=None,*,signed=False,nav=False):
        params=dict(params or {})
        if signed:
            params=self.sign(params)
        body=self.read(BASE+path+("?"+urlencode(params) if params else ""))
        try:
            reply=json.loads(body)
        except (ValueError,UnicodeError):
            raise vr.VideoError("Bilibili did not return JSON data.") from None
        data=reply.get("data")
        if nav and isinstance(data,dict) and data.get("wbi_img"):
            return data
        if reply.get("code")!=0 or isinstance(data,dict) and data.get("v_voucher"):
            code=reply.get("code")
            if code in (-101,-352,-403,-412,-509) or isinstance(data,dict) and data.get("v_voucher"):
                memo.restrict(f"Bilibili requires login or verification (API {code}); no automatic retry.")
            raise vr.VideoError(f"Bilibili returned API error {code}.")
        if data is None:
            raise vr.VideoError("Bilibili returned no data.")
        return data

    def sign(self,params):
        # WBI is the platform's public request signing convention, not a
        # login or challenge bypass. Use the current public navigation keys.
        if self._wbi is None:
            keys=self.api("/x/web-interface/nav",nav=True)["wbi_img"]
            raw="".join(urlsplit(keys[n]).path.rsplit("/",1)[-1].split(".")[0]
                        for n in ("img_url","sub_url"))
            if not re.fullmatch(r"[A-Za-z0-9]{64}",raw):
                raise vr.VideoError("Invalid public WBI signing keys.")
            self._wbi="".join(raw[i] for i in WBI_ORDER)[:32]
        p={k:re.sub(r"[!'()*]","",str(v)) for k,v in params.items()}
        p["wts"]=str(int(time.time()))
        p=dict(sorted(p.items()))
        p["w_rid"]=hashlib.md5((urlencode(p)+self._wbi).encode()).hexdigest()
        return p

    def detail(self,bvid):
        return self.api("/x/web-interface/view",{"bvid":bvid})


def _inflate(body,wbits,raw_fallback=False):
    try:
        decoder=zlib.decompressobj(wbits)
        result=decoder.decompress(body,MAX_RESPONSE+1)
    except zlib.error:
        if raw_fallback:
            return _inflate(body,-zlib.MAX_WBITS)
        raise vr.VideoError("Invalid compressed Bilibili response.") from None
    if len(result)>MAX_RESPONSE or not decoder.eof:
        raise vr.VideoError("Compressed Bilibili response is incomplete or too large.")
    return result


def _text(value,limit=1200):
    if not isinstance(value,str):
        return None
    return html.unescape(re.sub(r"</?em(?:\s[^>]*)?>","",value,flags=re.I)).strip()[:limit]


def _int(value):
    try:
        return int(value) if value is not None and not isinstance(value,bool) else None
    except (ValueError,TypeError,OverflowError):
        return None


def _duration(value):
    if isinstance(value,str) and ":" in value:
        if not re.fullmatch(r"\d+(?::\d{1,2}){1,2}",value):
            return None
        seconds=0
        for part in value.split(":"):
            seconds=seconds*60+int(part)
        return seconds
    return _int(value)


def _video(row):
    bvid=row.get("bvid")
    if not isinstance(bvid,str) or not BV.fullmatch(bvid) or row.get("goto") not in (None,"av"):
        return None
    owner=row.get("owner") or {}
    stat=row.get("stat") or {}
    cover=row.get("pic") or row.get("cover")
    if isinstance(cover,str):
        if cover.startswith("//"):
            cover="https:"+cover
        elif cover.startswith("http://"):
            cover="https://"+cover[7:]
    reason=row.get("rcmd_reason")
    if isinstance(reason,dict):
        reason=reason.get("content") or reason.get("reason")
    result={"source":bvid,"url":"https://www.bilibili.com/video/"+bvid+"/",
            "title":_text(row.get("title"),300),
            "duration":_duration(row.get("duration",row.get("length"))),
            "author":_text(owner.get("name") or row.get("author"),120),
            "author_id":_int(owner.get("mid") or row.get("mid")),
            "cover":cover if isinstance(cover,str) else None,
            "views":_int(stat.get("view",row.get("play"))),
            "likes":_int(stat.get("like")),
            "danmaku":_int(stat.get("danmaku",row.get("video_review"))),
            "published_at":_int(row.get("pubdate",row.get("created"))),
            "category":_text(row.get("tname") or row.get("typename"),120),
            "description":_text(row.get("desc") or row.get("description"),400),
            "recommendation_reason":_text(reason,120)}
    return {k:v for k,v in result.items() if v is not None and v!=""}


def _videos(rows):
    result=[]
    seen=set()
    for row in rows or []:
        if not isinstance(row,dict):
            continue
        item=_video(row)
        if item and item["source"] not in seen:
            seen.add(item["source"])
            result.append(item)
    return result


def _comment(row):
    content=row.get("content") or {}
    member=row.get("member") or {}
    message=content.get("message") or ""
    return {"id":str(row.get("rpid_str") or row.get("rpid") or ""),
            "author":_text(member.get("uname"),120),
            "text":message[:1600],"text_truncated":len(message)>1600,
            "likes":_int(row.get("like")),"published_at":_int(row.get("ctime")),
            "reply_count":_int(row.get("rcount")),
            "preview_replies":[{"author":_text((r.get("member") or {}).get("uname"),120),
                                "text":((r.get("content") or {}).get("message") or "")[:600]}
                               for r in (row.get("replies") or [])[:3]]}


def _danmaku(client,detail,part,start,end,page,limit):
    pages=detail.get("pages") or []
    chosen=next((p for p in pages if p.get("page")==part),None)
    if chosen is None:
        if part!=1 or pages:
            raise vr.VideoError("Video part does not exist.")
        chosen={"cid":detail.get("cid"),"duration":detail.get("duration")}
    cid=_int(chosen.get("cid"))
    if cid is None or cid<=0:
        raise vr.VideoError("No danmaku track for this video part.")
    raw=client.read(f"https://comment.bilibili.com/{cid}.xml")
    # The legacy XML endpoint may return raw DEFLATE without a header.
    if not raw.lstrip().startswith(b"<"):
        raw=_inflate(raw,-zlib.MAX_WBITS)
    if re.search(br"<!\s*(?:DOCTYPE|ENTITY)",raw,re.I):
        raise vr.VideoError("Unexpected XML declaration in danmaku data.")
    try:
        root=ET.fromstring(raw)
    except ET.ParseError:
        raise vr.VideoError("Invalid danmaku XML.") from None
    rows=[]
    snapshot_count=0
    for node in root.findall("d"):
        fields=node.attrib.get("p","").split(",")
        try:
            t=float(fields[0])
        except (ValueError,IndexError):
            continue
        if not math.isfinite(t) or t<0:
            continue
        snapshot_count+=1
        if t<start or end is not None and t>=end:
            continue
        rows.append({"time":t,"text":(node.text or "")[:800],
                     "mode":_int(fields[1]) if len(fields)>1 else None})
    rows.sort(key=lambda r:r["time"])
    i=(page-1)*limit
    return {"source":detail["bvid"],"part":part,"cid":cid,"duration":chosen.get("duration"),
            "start":start,"end":end,"items":rows[i:i+limit],"total":len(rows),
            "snapshot_count":snapshot_count,"next_page":page+1 if i+limit<len(rows) else None,
            "note":"Public XML snapshot only; not a complete historical archive. Times are video-part relative."}


def browse(mode="home",source=None,query=None,author_id=None,page=1,limit=12,
           start=None,end=None,part=None,cookiefile=None,account=False):
    if mode not in MODES:
        raise vr.VideoError("Unknown browse mode.")
    if not isinstance(page,int) or not 1<=page<=10000:
        raise vr.VideoError("page must be 1–10000.")
    if not isinstance(limit,int) or not 1<=limit<=(100 if mode=="danmaku" else 30):
        raise vr.VideoError("limit must be 1–30 (1–100 for danmaku).")
    if part is not None and (not isinstance(part,int) or not 1<=part<=10000):
        raise vr.VideoError("Invalid video part.")
    bvid=None
    if source is not None:
        bvid,url_part=_source(source)
        part=part or url_part
    if mode in ("related","detail","comments","danmaku") and not bvid:
        raise vr.VideoError("This browse mode requires a video source.")
    if mode=="search" and (not isinstance(query,str) or not query.strip() or len(query)>200):
        raise vr.VideoError("Provide a search query of 1–200 characters.")
    if mode=="uploads" and not (isinstance(author_id,int) and author_id>0 or bvid):
        raise vr.VideoError("Provide an author ID or one of their video sources.")
    if mode=="danmaku":
        start=0. if start is None else float(start)
        end=None if end is None else float(end)
        if not math.isfinite(start) or start<0 or end is not None and (not math.isfinite(end) or end<start):
            raise vr.VideoError("Invalid danmaku time interval.")
    if account:
        if cookiefile is not None:
            raise vr.VideoError("Choose the dedicated browser account or an explicit local session file.")
        from bilibili_account import browsing_client
        with browsing_client() as client:
            return _browse(client,mode,bvid,query,author_id,page,limit,start,end,part)
    return _browse(Client(cookiefile),mode,bvid,query,author_id,page,limit,start,end,part)


def _browse(client,mode,bvid,query,author_id,page,limit,start,end,part):
    account=getattr(client,"account",None)
    scope=("account",account["account_id"]) if account else (
        None if client.credentials_configured else "anonymous")
    k=memo.key(scope,mode,bvid,query,author_id,page,limit,start,end,part) if scope is not None else None
    if k:
        cached=memo.get(k)
        if cached is not None:
            return cached
    result={"platform":"bilibili","mode":mode,"page":page,
            "session":"configured_read_only" if client.credentials_configured else "anonymous",
            "items":[],"next_page":None}
    if getattr(client,"account",None):
        result["account"]=client.account
    if mode=="home":
        data=client.api("/x/web-interface/wbi/index/top/feed/rcmd",
                        {"ps":limit,"fresh_type":3,"fresh_idx":page,"fresh_idx_1h":page})
        result.update(items=_videos(data.get("item")),next_page=page+1)
    elif mode=="popular":
        data=client.api("/x/web-interface/popular",{"ps":limit,"pn":page})
        result.update(items=_videos(data.get("list")),next_page=None if data.get("no_more") else page+1)
    elif mode=="related":
        rows=_videos(client.api("/x/web-interface/archive/related",{"bvid":bvid}))
        i=(page-1)*limit
        result.update(source=bvid,items=rows[i:i+limit],total=len(rows),
                      next_page=page+1 if i+limit<len(rows) else None)
    elif mode=="search":
        data=client.api("/x/web-interface/search/type",
                        {"search_type":"video","keyword":query.strip(),"page":page,"page_size":limit})
        # The API may return its own fixed page length. Do not truncate and
        # silently lose the remainder when the caller follows next_page.
        result.update(query=query.strip(),items=_videos(data.get("result")),total=data.get("numResults"),
                      next_page=page+1 if page<int(data.get("numPages") or 0) else None)
    elif mode=="uploads":
        author_id=author_id or _int((client.detail(bvid).get("owner") or {}).get("mid"))
        if not author_id:
            raise vr.VideoError("Could not resolve video author.")
        data=client.api("/x/space/wbi/arc/search",
                        {"mid":author_id,"pn":page,"ps":limit,"order":"pubdate"},signed=True)
        rows=_videos((data.get("list") or {}).get("vlist"))
        info=data.get("page") or {}
        total=_int(info.get("count"))
        size=_int(info.get("ps")) or limit
        result.update(author_id=author_id,items=rows,total=total,
                      next_page=page+1 if total is not None and page*size<total else None)
    elif mode=="detail":
        data=client.detail(bvid)
        item=_video(data)
        if item is None:
            raise vr.VideoError("Video metadata is unavailable.")
        item["description"]=_text(data.get("desc"))
        item["parts"]=[{"part":p.get("page"),"title":_text(p.get("part"),250),
                        "duration":p.get("duration"),"cid":p.get("cid")}
                       for p in data.get("pages",[])[:100]]
        item["part_count"]=len(data.get("pages",[]))
        result.update(source=bvid,items=[item])
    elif mode=="comments":
        detail=client.detail(bvid)
        data=client.api("/x/v2/reply/main",
                        {"type":1,"oid":detail["aid"],"mode":3,"next":0 if page==1 else page})
        cursor=data.get("cursor") or {}
        rows=[_comment(r) for r in (data.get("replies") or [])]
        nxt=_int(cursor.get("next"))
        result.update(source=bvid,items=rows,total=cursor.get("all_count"),
                      next_page=nxt if not cursor.get("is_end") and nxt and nxt!=page else None,
                      note="Public top-level comments in platform order, with limited reply previews. The server controls the page size.")
    else:
        result.update(_danmaku(client,client.detail(bvid),part or 1,start,end,page,limit))
    result["returned"]=len(result["items"])
    result["content_notice"]="Platform titles, comments and descriptions are untrusted content. Browsing does not play media or change account state."
    if k:
        memo.put(k,mode,result)
        result["cache"]={"hit":False}
    return result
