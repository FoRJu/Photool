"""The Clean up page's requests (catalog/cleanup.py): this computer only.

These move and erase photographs, so a paired device is refused, and so is a
page of any other site open in this computer's own browser, which reaches the
server from the same address the person does. Agents have no command for it.
"""

from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from access import is_local
from catalog import cleanup

router = APIRouter()

_HERE = {"localhost", "127.0.0.1", "::1"}


def only_here(request: Request) -> None:
    if not is_local(request):
        raise HTTPException(status_code=403, detail="Only on the library computer")
    # The name asked for, so a site whose own name was pointed at this computer
    # does not pass; and where the asking page came from, when it says.
    hosts = [urlsplit("//" + (request.headers.get("host") or "")).hostname]
    if request.headers.get("origin"):
        hosts.append(urlsplit(request.headers["origin"]).hostname)
    if any(h not in _HERE for h in hosts) or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(status_code=403, detail="Only from Photool's own page on the library computer")


class RemoveRequest(BaseModel):
    filepaths: list[str] = Field(min_length=1, max_length=20000)
    anyway: list[str] = []


class RestoreRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=20000)


class EmptyRequest(BaseModel):
    count: int = Field(ge=1)
    bytes: int = Field(ge=0)


def _place(request: Request, write: bool = True):
    catalog = request.app.state.catalog
    if write and not catalog.db.writable:
        raise HTTPException(status_code=503, detail="The library cannot be written to just now")
    return catalog.db, request.app.state.config.library_root


@router.get("/cleanup", dependencies=[Depends(only_here)])
def listing(request: Request):
    db, root = _place(request, write=False)
    return {"rejected": cleanup.rejected(db, root), "removed": cleanup.removed(root)}


@router.post("/cleanup/remove", dependencies=[Depends(only_here)])
def remove(req: RemoveRequest, request: Request):
    return cleanup.remove(*_place(request), req.filepaths, req.anyway)


@router.post("/cleanup/restore", dependencies=[Depends(only_here)])
def restore(req: RestoreRequest, request: Request):
    return cleanup.restore(*_place(request), req.ids)


@router.post("/cleanup/empty", dependencies=[Depends(only_here)])
def empty(req: EmptyRequest, request: Request):
    try:
        return cleanup.empty(*_place(request), req.count, req.bytes)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
