/* PresensiWajah admin: attendance recap of one session, CSV/XLSX export and the unknown-event log. */
"use strict";

(function () {
  const A = window.Admin;
  const $ = (id) => document.getElementById(id);
  const REFRESH_MS = 10000;
  const UNKNOWN_LIMIT = 500;

  const state = { sessions: [], sessionId: null, busy: false };

  function sessionLabel(session) {
    return `${session.name} · ${A.fmtDate(session.started_at)}${session.is_open ? " (dibuka)" : ""}`;
  }

  function setExport(sessionId) {
    for (const [id, format] of [["export-csv", "csv"], ["export-xlsx", "xlsx"]]) {
      const link = $(id);
      if (sessionId === null) {
        link.href = "#";
        link.setAttribute("aria-disabled", "true");
        link.removeAttribute("download");
      } else {
        link.href = `/api/sessions/${sessionId}/export?format=${format}`;
        link.removeAttribute("aria-disabled");
        link.setAttribute("download", "");
      }
    }
  }

  function emptyRow(tbody, columns, text) {
    const tr = A.el("tr");
    const td = A.el("td", "empty", text);
    td.colSpan = columns;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function renderSelect() {
    const select = $("session-select");
    select.replaceChildren();
    select.disabled = state.sessions.length === 0;
    for (const session of state.sessions) {
      const option = A.el("option", "", sessionLabel(session));
      option.value = String(session.id);
      select.appendChild(option);
    }
    if (state.sessionId !== null) select.value = String(state.sessionId);
  }

  function renderRecap(recap) {
    const { summary, session, rows } = recap;
    $("stat-present").textContent = `${summary.present} / ${summary.total}`;
    $("stat-absent").textContent = String(summary.absent);
    $("stat-unknown").textContent = String(summary.unknown_events);
    $("stat-status").textContent = session.is_open
      ? `Dibuka ${A.fmtTime(session.started_at)}`
      : `Ditutup ${A.fmtTime(session.ended_at)}`;

    const tbody = $("rows");
    tbody.replaceChildren();
    if (rows.length === 0) return emptyRow(tbody, 6, "Belum ada anggota terdaftar.");
    for (const row of rows) {
      const tr = A.el("tr");
      tr.appendChild(A.el("td", "", String(row.no)));
      tr.appendChild(A.el("td", "", row.name));
      tr.appendChild(A.el("td", "", row.nim));
      tr.appendChild(A.el("td", row.present ? "" : "muted-cell", row.present ? `${A.fmtTime(row.timestamp)} WIB` : "—"));
      tr.appendChild(A.el("td", row.present ? "" : "muted-cell", row.present ? A.fmtDistance(row.distance) : "—"));
      const status = A.el("td");
      status.appendChild(A.el("span", row.present ? "pill good" : "pill bad", row.status));
      tr.appendChild(status);
      tbody.appendChild(tr);
    }
  }

  function renderUnknown(events) {
    const tbody = $("unknown-rows");
    tbody.replaceChildren();
    if (events.length === 0) return emptyRow(tbody, 3, "Tidak ada kejadian unknown di sesi ini.");
    for (const event of events) {
      const tr = A.el("tr");
      tr.appendChild(A.el("td", "", `${A.fmtDateTime(event.timestamp)} WIB`));
      tr.appendChild(A.el("td", "", A.fmtDistance(event.nearest_distance)));
      tr.appendChild(A.el("td", "muted-cell", "Tidak dicatat sebagai kehadiran; foto tidak disimpan"));
      tbody.appendChild(tr);
    }
  }

  async function load() {
    if (state.busy) return;
    state.busy = true;
    try {
      const sessions = await A.api("/api/sessions");
      state.sessions = sessions.ok ? sessions.body : [];
      $("empty-state").hidden = state.sessions.length > 0;
      $("content").hidden = state.sessions.length === 0;
      if (state.sessions.length === 0) {
        renderSelect();
        setExport(null);
        return;
      }
      if (!state.sessions.some((s) => s.id === state.sessionId)) {
        const wanted = Number(new URLSearchParams(window.location.search).get("session"));
        const initial = state.sessions.find((s) => s.id === wanted) || state.sessions.find((s) => s.is_open) || state.sessions[0];
        state.sessionId = initial.id;
      }
      renderSelect();
      setExport(state.sessionId);
      const [recap, unknown] = await Promise.all([
        A.api(`/api/sessions/${state.sessionId}/attendance`),
        A.api(`/api/unknown-events?session_id=${state.sessionId}&limit=${UNKNOWN_LIMIT}`),
      ]);
      if (recap.ok) renderRecap(recap.body);
      renderUnknown(unknown.ok ? unknown.body : []);
    } catch (err) {
      if (err.message !== "unauthenticated") {
        $("stat-status").textContent = "Server tidak merespons";
      }
    } finally {
      state.busy = false;
    }
  }

  $("session-select").addEventListener("change", (event) => {
    state.sessionId = Number(event.target.value);
    const url = new URL(window.location.href);
    url.searchParams.set("session", String(state.sessionId));
    window.history.replaceState(null, "", url);  // keep the chosen session when the page is reloaded or shared
    load();
  });

  load();
  setInterval(() => { if (!document.hidden) load(); }, REFRESH_MS);  // a session in progress keeps changing
})();
