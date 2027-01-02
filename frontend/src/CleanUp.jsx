import { useCallback, useEffect, useMemo, useState } from "react";

// Clearing out rejected photos (backend catalog/cleanup.py), on the library
// computer only. Two steps: Remove moves them to a folder they can be restored
// from; Empty erases that folder, and asks again with the count and the size.
// Photos with a reason to keep them (stars, an edit, a set) start unticked.

const API = "/api";

function size(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(bytes ? 1 : 0, Math.round(bytes / 1e3))} KB`;
}
const photos = (n) => `${n.toLocaleString()} photo${n === 1 ? "" : "s"}`;
const total = (list) => list.reduce((n, p) => n + p.bytes, 0);

function thumb(filepath, bytes) {
  const cut = filepath.lastIndexOf("/");
  const folder = filepath.slice(0, cut).split("/").map(encodeURIComponent).join("/");
  return `${API}/thumb/${folder}/${encodeURIComponent(filepath.slice(cut + 1))}?size=grid&f=${bytes.toString(36)}`;
}

async function ask(path, body) {
  const res = await fetch(`${API}/cleanup${path}`, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "That did not work");
  return data;
}

function Tile({ photo, src, ticked, onTick, note }) {
  return (
    <label data-testid="cleanup-tile" title={`${photo.folder}/${photo.filename}`}
      className={`relative block rounded-lg border overflow-hidden cursor-pointer bg-neutral-900 ${
        ticked ? "border-orange-500" : "border-neutral-800"}`}>
      <input type="checkbox" checked={ticked} onChange={onTick} className="absolute top-2 left-2 z-10 w-5 h-5 accent-orange-600" />
      <img src={src} alt={photo.filename} loading="lazy" className={`w-full h-36 object-contain ${ticked ? "" : "opacity-60"}`} />
      <div className="p-2 text-xs space-y-0.5">
        <p className="text-neutral-300 truncate">{photo.filename}</p>
        <p className="text-neutral-500 truncate">{photo.folder} · {size(photo.bytes)}</p>
        {note && <p className="text-amber-300">{note}</p>}
      </div>
    </label>
  );
}

// One list with its ticks; what is ticked lives here until the list changes.
const PAGE = 120;
function List({ items, idOf, srcOf, noteOf, ticked, setTicked }) {
  const [shown, setShown] = useState(PAGE);
  const flip = (id) => setTicked((was) => {
    const now = new Set(was);
    if (!now.delete(id)) now.add(id);
    return now;
  });
  return (
    <>
      <div className="grid gap-3 grid-cols-[repeat(auto-fill,minmax(170px,1fr))]">
        {items.slice(0, shown).map((p) => (
          <Tile key={idOf(p)} photo={p} src={srcOf(p)} note={noteOf?.(p)}
            ticked={ticked.has(idOf(p))} onTick={() => flip(idOf(p))} />
        ))}
      </div>
      {items.length > shown && (
        <button onClick={() => setShown(shown + PAGE)} className="text-sm text-neutral-400 underline">
          Show more ({(items.length - shown).toLocaleString()} not shown)
        </button>
      )}
    </>
  );
}

export default function CleanUp({ onChanged }) {
  const [rejected, setRejected] = useState(null);
  const [removed, setRemoved] = useState([]);
  const [going, setGoing] = useState(new Set());
  const [returning, setReturning] = useState(new Set());
  const [busy, setBusy] = useState("");
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [emptying, setEmptying] = useState(false);

  const load = useCallback(async () => {
    try {
      const data = await ask("");
      setRejected(data.rejected);
      setRemoved(data.removed);
      setGoing(new Set(data.rejected.filter((p) => !p.reasons.length).map((p) => p.filepath)));
      setReturning(new Set());
      setEmptying(false);
    } catch (e) { setError(e.message); setRejected([]); }
  }, []);
  useEffect(() => { load(); }, [load]);

  const chosen = useMemo(() => (rejected || []).filter((p) => going.has(p.filepath)), [rejected, going]);
  const held = (rejected || []).filter((p) => p.reasons.length).length;
  const unseen = (rejected || []).slice(PAGE).length;

  const act = async (what, path, body, say) => {
    setBusy(what); setError(""); setNote("");
    try {
      const out = await ask(path, body);
      const kept = out.kept?.length
        ? ` ${photos(out.kept.length)} stayed: ${[...new Set(out.kept.map((k) => k.why))].join("; ")}.` : "";
      setNote(say(out) + kept);
      onChanged?.();
    } catch (e) { setError(e.message); }
    await load();
    setBusy("");
  };

  const remove = () => act("remove", "/remove", {
    filepaths: chosen.map((p) => p.filepath),
    anyway: chosen.filter((p) => p.reasons.length).map((p) => p.filepath),
  }, (o) => `${photos(o.removed)} moved to Removed.`);
  const restore = () => act("restore", "/restore", { ids: [...returning] },
    (o) => `${photos(o.restored)} back in ${o.restored === 1 ? "its folder" : "their folders"}, still marked as rejected.`);
  const empty = () => act("empty", "/empty", { count: removed.length, bytes: total(removed) },
    (o) => `${photos(o.erased)} erased, ${size(o.bytes)} freed.${o.failed ? ` ${photos(o.failed)} could not be erased.` : ""}`);

  const main = "px-4 py-2 rounded text-sm font-medium disabled:opacity-40";
  if (rejected === null) return <p className="text-sm text-neutral-500">Looking for rejected photos…</p>;
  return (
    <div className="space-y-8" data-testid="cleanup">
      <div>
        <h2 className="text-xl font-medium">Clean up</h2>
        <p className="text-sm text-neutral-400 max-w-2xl mt-1">
          Photos you rejected, from every folder. Removing moves them out of the library to a Removed folder on the same
          drive, where you can restore them. Space is only freed when you empty it. A RAW and its JPEG go together.
        </p>
      </div>
      {note && <p className="text-sm text-green-400" data-testid="cleanup-note">{note}</p>}
      {error && <p className="text-sm text-red-400" data-testid="cleanup-error">{error}</p>}

      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="font-medium">Rejected <span className="text-neutral-500 text-sm">
            {photos(rejected.length)}, {size(total(rejected))}</span></h3>
          {rejected.length > 0 && (
            <>
              <button onClick={remove} disabled={!chosen.length || !!busy} data-testid="cleanup-remove"
                className={`${main} bg-orange-600 hover:bg-orange-500`}>
                {busy === "remove" ? "Moving…" : `Move ${photos(chosen.length)} to Removed (${size(total(chosen))})`}
              </button>
              <button onClick={() => setGoing(new Set())} className="text-sm text-neutral-400 underline">Untick all</button>
            </>
          )}
        </div>
        {held > 0 && (
          <p className="text-sm text-amber-300">
            {photos(held)} {held === 1 ? "is" : "are"} not ticked, because something says you may want {held === 1 ? "it" : "them"}.
          </p>
        )}
        {unseen > 0 && <p className="text-xs text-neutral-500">Ticks also count for photos further down that are not shown yet.</p>}
        {rejected.length === 0
          ? <p className="text-sm text-neutral-500">Nothing is rejected. Press X on a photo to reject it.</p>
          : <List items={rejected} idOf={(p) => p.filepath} srcOf={(p) => thumb(p.filepath, p.bytes)}
              noteOf={(p) => p.reasons.join(", ")} ticked={going} setTicked={setGoing} />}
      </section>

      {removed.length > 0 && (
        <section className="space-y-3 border-t border-neutral-800 pt-6" data-testid="cleanup-removed">
          <div className="flex flex-wrap items-center gap-3">
            <h3 className="font-medium">Removed <span className="text-neutral-500 text-sm">
              {photos(removed.length)}, {size(total(removed))}</span></h3>
            <button onClick={restore} disabled={!returning.size || !!busy} data-testid="cleanup-restore"
              className={`${main} border border-neutral-600 hover:border-neutral-400`}>
              {busy === "restore" ? "Restoring…" : `Restore ${photos(returning.size)}`}
            </button>
            <button onClick={() => setReturning(new Set(removed.map((p) => p.id)))}
              className="text-sm text-neutral-400 underline">Tick all</button>
            {!emptying && (
              <button onClick={() => setEmptying(true)} disabled={!!busy} data-testid="cleanup-empty"
                className={`${main} ml-auto border border-red-900 text-red-300 hover:border-red-500`}>Empty…</button>
            )}
          </div>
          {emptying && (
            <div className="rounded-lg border border-red-800 bg-red-950/40 p-4 space-y-3" data-testid="cleanup-confirm">
              <p className="text-sm text-red-200">
                Erase all {photos(removed.length)} in Removed ({size(total(removed))}), for good? They do not go to the
                Recycle Bin, and Photool cannot bring them back.
              </p>
              <div className="flex gap-3">
                <button onClick={() => setEmptying(false)} className={`${main} border border-neutral-600`}>Keep them</button>
                <button onClick={empty} disabled={!!busy} data-testid="cleanup-erase" className={`${main} bg-red-700 hover:bg-red-600`}>
                  {busy === "empty" ? "Erasing…" : `Erase ${photos(removed.length)} for good`}
                </button>
              </div>
            </div>
          )}
          <List items={removed} idOf={(p) => p.id} srcOf={(p) => thumb(p.at, p.bytes)}
            noteOf={(p) => `removed ${new Date(p.removed_at * 1000).toLocaleDateString()}`}
            ticked={returning} setTicked={setReturning} />
        </section>
      )}
    </div>
  );
}
