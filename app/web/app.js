/* Dashboard logic: polls the JSON API and wires up enrollment actions. */

const $ = (id) => document.getElementById(id);

const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let toastTimer = null;
function toast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.className = isError ? "show error" : "show";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = ""), 4000);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* no body */ }
  if (!res.ok) throw new Error(body && body.detail ? body.detail : `${res.status} ${res.statusText}`);
  return body;
}

/* ------------------------------------------------------------ status */

function setPill(el, text, cls) {
  el.textContent = text;
  el.className = "pill" + (cls ? " " + cls : "");
}

let enrollWasActive = false;

async function pollStatus() {
  try {
    const s = await api("/api/status");

    const stageCls = s.stage === "ready" ? "ok" : s.stage === "error" ? "bad" : "warn";
    const stageText = { "ready": "ready", "error": "engine error", "loading-model": "loading model…", "scanning": "indexing photos…", "starting": "starting…" }[s.stage] || s.stage;
    setPill($("pill-stage"), stageText, stageCls);
    if (s.stage === "error" && s.detail) $("pill-stage").title = s.detail;

    setPill($("pill-provider"), s.provider || "—", "");
    setPill($("pill-fps"), `${s.fps || 0} fps`, "");
    setPill(
      $("pill-camera"),
      s.camera.ok ? `camera ${s.camera.resolution ? s.camera.resolution.join("x") : "ok"}` : "camera off",
      s.camera.ok ? "ok" : "bad"
    );
    if (!s.camera.ok && s.camera.error) $("pill-camera").title = s.camera.error;

    // enrollment progress
    const prog = $("enroll-progress");
    const e = s.enrollment;
    const active = e && e.status === "collecting";
    $("btn-enroll").disabled = active || s.stage !== "ready";
    if (active) {
      prog.textContent = `Enrolling ${e.name}: ${e.collected}/${e.target} samples — look at the camera`;
      prog.className = "muted active";
    } else if (e && enrollWasActive) {
      prog.textContent = e.message;
      prog.className = "muted";
      toast(e.message, e.status === "failed");
      refreshPeople();
    } else if (!e) {
      prog.textContent = "";
    }
    enrollWasActive = !!active;
  } catch {
    setPill($("pill-stage"), "server unreachable", "bad");
  }
}

/* ------------------------------------------------------------ people */

async function refreshPeople() {
  try {
    const people = await api("/api/people");
    $("people-count").textContent = people.length;
    $("people-empty").style.display = people.length ? "none" : "";
    $("people-list").innerHTML = people
      .map(
        (p) => `<li>
          <span>${esc(p.name)} <span class="samples">${p.samples} sample${p.samples !== 1 ? "s" : ""}</span></span>
          <button class="small danger" data-del="${esc(p.name)}">Remove</button>
        </li>`
      )
      .join("");
  } catch { /* server not up yet */ }
}

$("people-list").addEventListener("click", async (ev) => {
  const name = ev.target.dataset && ev.target.dataset.del;
  if (!name) return;
  if (!confirm(`Remove "${name}" from the database?\n(Their photo folder is archived, not deleted.)`)) return;
  try {
    await api(`/api/people/${encodeURIComponent(name)}`, { method: "DELETE" });
    toast(`Removed ${name}`);
    refreshPeople();
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------ enroll + rescan */

$("btn-enroll").addEventListener("click", async () => {
  const name = $("enroll-name").value.trim();
  if (!name) { toast("Type a name first", true); $("enroll-name").focus(); return; }
  try {
    const r = await api("/api/enroll", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    toast(r.message);
    $("enroll-name").value = "";
  } catch (err) { toast(err.message, true); }
});

$("enroll-name").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") $("btn-enroll").click();
});

$("btn-rescan").addEventListener("click", async () => {
  try {
    await api("/api/rescan", { method: "POST" });
    toast("Rescanning known_faces/ …");
    const wait = setInterval(async () => {
      const s = await api("/api/status");
      if (!s.scan.running) {
        clearInterval(wait);
        const r = s.scan.report || {};
        if (r.error) toast(`Scan failed: ${r.error}`, true);
        else toast(`Indexed ${r.embeddings ?? 0} photos of ${r.people ?? 0} people` +
                   (r.skipped && r.skipped.length ? ` (${r.skipped.length} skipped)` : ""));
        refreshPeople();
      }
    }, 1000);
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------ snapshots */

async function refreshSnapshots() {
  try {
    const snaps = await api("/api/snapshots");
    $("snap-count").textContent = snaps.length;
    $("snap-empty").style.display = snaps.length ? "none" : "";
    $("snap-grid").innerHTML = snaps
      .map((s) => {
        const m = s.file.match(/unknown_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
        const when = m ? `${m[3]}.${m[2]} ${m[4]}:${m[5]}:${m[6]}` : s.file;
        return `<div class="snap" data-file="${esc(s.file)}">
          <img src="${esc(s.url)}" alt="unknown face" loading="lazy">
          <div class="when">${esc(when)}</div>
          <input type="text" placeholder="Name…" maxlength="60">
          <div class="row">
            <button class="small primary" data-act="enroll">Enroll</button>
            <button class="small danger" data-act="delete">✕</button>
          </div>
        </div>`;
      })
      .join("");
  } catch { /* ignore */ }
}

$("btn-clear-snaps").addEventListener("click", async () => {
  if (!confirm("Delete ALL unknown-face snapshots?")) return;
  try {
    const r = await api("/api/snapshots", { method: "DELETE" });
    toast(`Deleted ${r.deleted} snapshot${r.deleted !== 1 ? "s" : ""}`);
    refreshSnapshots();
  } catch (err) { toast(err.message, true); }
});

$("snap-grid").addEventListener("click", async (ev) => {
  const act = ev.target.dataset && ev.target.dataset.act;
  if (!act) return;
  const card = ev.target.closest(".snap");
  const file = card.dataset.file;
  try {
    if (act === "delete") {
      await api(`/api/snapshots/${encodeURIComponent(file)}`, { method: "DELETE" });
      toast("Snapshot deleted");
    } else if (act === "enroll") {
      const name = card.querySelector("input").value.trim();
      if (!name) { toast("Type a name for this face first", true); return; }
      const r = await api("/api/snapshots/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file, name }),
      });
      toast(r.message);
      refreshPeople();
    }
    refreshSnapshots();
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------ events */

async function refreshEvents() {
  try {
    const events = await api("/api/events?limit=100");
    $("events-empty").style.display = events.length ? "none" : "";
    $("events-body").innerHTML = events
      .map((e) => {
        const known = e.name !== "Unknown";
        const t = e.ts.replace("T", " ");
        return `<tr>
          <td>${esc(t)}</td>
          <td class="${known ? "name-known" : "name-unknown"}">${esc(e.name)}</td>
          <td>${e.similarity != null ? Number(e.similarity).toFixed(2) : "—"}</td>
        </tr>`;
      })
      .join("");
  } catch { /* ignore */ }
}

/* ------------------------------------------------------------ boot */

pollStatus();
refreshPeople();
refreshSnapshots();
refreshEvents();
setInterval(pollStatus, 1500);
setInterval(refreshPeople, 6000);
setInterval(refreshSnapshots, 6000);
setInterval(refreshEvents, 4000);
