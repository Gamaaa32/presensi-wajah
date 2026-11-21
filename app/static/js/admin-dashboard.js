/* PresensiWajah admin dashboard: attendance chart, active session (open/close), model config,
 * unknown events, latest attendance, members and session history. Plain JavaScript. */
"use strict";

(function () {
  const A = window.Admin;
  const REFRESH_MS = 10000;
  const UNKNOWN_SHOWN = 5;
  const FEED_SHOWN = 5;
  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    sessions: [],
    persons: [],
    summary: [],
    focus: null,          // the open session, otherwise the most recent one
    recap: null,          // attendance recap of the focus session
    unknownFilter: "session",
    unknownEvents: [],    // already filtered for the current chip
    unknownTotal: 0,
    nameDraft: "",        // text typed in the "new session" field
    busy: false,
  };

  /* ---------- rendering ---------- */

  function renderChart() {
    const box = $("chart");
    box.replaceChildren();
    if (state.summary.length === 0) {
      box.appendChild(A.el("p", "empty-note", "Belum ada anggota terdaftar."));
      return;
    }
    for (const row of state.summary) {
      const line = A.el("div", "bar-row");
      line.appendChild(A.el("div", "who", row.name));
      const track = A.el("div", "bar-track");
      const fill = A.el("div", "bar-fill");
      fill.style.width = row.total_sessions ? `${Math.min(100, (row.attended / row.total_sessions) * 100)}%` : "0%";
      track.appendChild(fill);
      line.appendChild(track);
      line.appendChild(A.el("div", "bar-value", `${row.attended}/${row.total_sessions}`));
      box.appendChild(line);
    }
  }

  function renderSession() {
    const box = $("session-box");
    box.replaceChildren();
    const open = state.sessions.find((s) => s.is_open) || null;

    const top = A.el("div", "session-top");
    const chip = A.el("span", open ? "chip open" : "chip");
    chip.append(A.el("span", "dot"), open ? "Sesi Dibuka" : "Tidak ada sesi");
    top.appendChild(chip);
    if (open) top.appendChild(A.el("span", "muted", `berjalan ${A.fmtElapsed(open.started_at)}`));
    box.appendChild(top);

    if (open) {
      box.appendChild(A.el("div", "session-kicker", "Sesi absensi"));
      box.appendChild(A.el("div", "session-title", open.name));
      const meta = A.el("ul", "meta-list");
      const config = state.config;
      const items = [["Dibuka", `${A.fmtTime(open.started_at)} WIB`]];
      if (config) items.push(["Model", `${config.model} + ${A.detectorLabel(config.detector)} · threshold ${A.fmtThreshold(config.threshold)}`]);
      for (const [key, value] of items) {
        const li = A.el("li");
        li.append(A.el("span", "k", key), A.el("span", "", value));
        meta.appendChild(li);
      }
      box.appendChild(meta);
    } else {
      box.appendChild(A.el("p", "muted", "Halaman absensi (kiosk) hanya aktif jika ada sesi yang dibuka."));
      const form = A.el("form", "inline-form");
      form.noValidate = true;
      const input = A.el("input");
      input.placeholder = "Nama sesi, mis. Kecerdasan Buatan – Pertemuan 8";
      input.maxLength = 200;
      input.setAttribute("aria-label", "Nama sesi");
      input.value = state.nameDraft;  // survives the periodic re-render
      input.addEventListener("input", () => { state.nameDraft = input.value; });
      const error = A.el("div", "form-error");
      error.hidden = true;
      const submit = A.el("button", "btn", "Buka sesi");
      submit.type = "submit";
      form.append(input, error, submit);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        openSession(input.value, error, submit);
      });
      box.appendChild(form);
    }

    const kiosk = A.el("a", "btn-kiosk");
    kiosk.href = "/";
    kiosk.target = "_blank";
    kiosk.rel = "noopener";
    kiosk.append(A.el("span", "", "Buka halaman absensi (kiosk)"), A.el("span", "", "›"));
    box.appendChild(kiosk);

    if (open && state.recap && state.recap.session.id === open.id) {
      const { present, total } = state.recap.summary;
      const line = A.el("div", "progress-line");
      line.append(A.el("span", "", "Kehadiran sesi ini:"), A.el("strong", "", `${present} dari ${total}`));
      const bar = A.el("div", "mini-bar");
      const fill = A.el("span");
      fill.style.width = total ? `${(present / total) * 100}%` : "0%";
      bar.appendChild(fill);
      box.append(line, bar);
    }
    if (open) {
      const close = A.el("button", "btn btn-danger btn-sm", "Tutup sesi");
      close.type = "button";
      close.addEventListener("click", () => closeSession(open));
      box.appendChild(close);
    }
    const history = A.el("a", "muted", "Lihat riwayat sesi ↓");
    history.href = "#riwayat";
    history.style.display = "block";
    history.style.marginTop = "14px";
    box.appendChild(history);
  }

  function renderConfig() {
    const box = $("config-box");
    box.replaceChildren();
    const c = state.config;
    if (!c) return void box.appendChild(A.el("p", "empty-note", "Konfigurasi tidak dapat dimuat."));
    const rows = [
      ["Model embedding", c.model],
      ["Face detector", A.detectorLabel(c.detector)],
      ["Distance threshold", `${A.fmtThreshold(c.threshold)}${c.threshold_is_default ? " (bawaan)" : ""}`],
      ["Strategi galeri", A.strategyLabel(c.gallery_strategy)],
      ["Konfirmasi", `${c.confirm_frames} frame berturut-turut`],
    ];
    const list = A.el("dl", "kv");
    for (const [key, value] of rows) {
      const div = A.el("div");
      div.append(A.el("dt", "", key), A.el("dd", "", value));
      list.appendChild(div);
    }
    box.appendChild(list);
    if (c.threshold_is_default) {
      box.appendChild(A.el("div", "callout", "Threshold bawaan akan diganti dengan hasil evaluasi FAR/FRR/EER pada tahap M4."));
    }
    box.appendChild(A.el("div", "callout info", "Konfigurasi dibaca dari file .env. Untuk mengubahnya, edit .env lalu mulai ulang server."));
  }

  function renderUnknown() {
    $("unknown-filter").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.filter === state.unknownFilter));
    const labels = { session: "di sesi ini", today: "hari ini", all: "secara keseluruhan" };
    $("unknown-title").textContent = `${state.unknownTotal} kejadian ${labels[state.unknownFilter]}`;
    const link = $("unknown-link");
    link.href = state.focus ? `/admin/rekap?session=${state.focus.id}#unknown` : "/admin/rekap#unknown";

    const list = $("unknown-list");
    list.replaceChildren();
    if (state.unknownEvents.length === 0) {
      const li = A.el("li", "empty-note", "Tidak ada kejadian.");
      li.style.borderTop = "1px solid var(--border)";
      list.appendChild(li);
      return;
    }
    for (const event of state.unknownEvents.slice(0, UNKNOWN_SHOWN)) {
      const li = A.el("li");
      const icon = A.el("span", "event-icon", "!");
      icon.setAttribute("aria-hidden", "true");
      const main = A.el("div", "event-main");
      main.append(
        A.el("strong", "", "Wajah tidak dikenal"),
        A.el("span", "", `${A.fmtDateTime(event.timestamp)} · jarak terdekat ${A.fmtDistance(event.nearest_distance)}`),
      );
      li.append(icon, main, A.el("span", "event-tag", "tanpa foto"));
      list.appendChild(li);
    }
  }

  function renderFeed() {
    const feed = $("feed");
    feed.replaceChildren();
    const recap = state.recap;
    if (!recap) {
      $("feed-title").textContent = "Belum ada sesi";
      return void feed.appendChild(A.el("li", "empty-note", "Belum ada absensi tercatat."));
    }
    $("feed-title").textContent = recap.session.is_open ? "Sesi aktif" : `Sesi terakhir: ${recap.session.name}`;
    const present = recap.rows.filter((r) => r.present).sort((a, b) => (a.timestamp < b.timestamp ? 1 : -1)).slice(0, FEED_SHOWN);
    if (present.length === 0) return void feed.appendChild(A.el("li", "empty-note", "Belum ada absensi tercatat."));
    for (const row of present) {
      const li = A.el("li");
      const what = A.el("div", "what");
      what.append(row.name, " · ", A.el("b", "", "tercatat hadir"));
      li.append(what, A.el("div", "when", A.fmtDateTime(row.timestamp)));
      feed.appendChild(li);
    }
  }

  function emptyRow(tbody, columns, text) {
    const tr = A.el("tr");
    const td = A.el("td", "empty", text);
    td.colSpan = columns;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function renderMembers() {
    const tbody = $("members");
    tbody.replaceChildren();
    if (state.persons.length === 0) return emptyRow(tbody, 5, "Belum ada anggota terdaftar.");
    for (const person of state.persons) {
      const tr = A.el("tr");
      for (const value of [person.name, person.nim, `${person.photo_count} / ${A.MAX_PHOTOS}`, A.fmtDate(person.created_at)]) {
        tr.appendChild(A.el("td", "", value));
      }
      const actions = A.el("div", "actions");
      actions.append(
        A.memberButton("Registrasi ulang", "btn-outline", async () => {
          if (await A.resetFaces(person)) window.location.href = `/admin/register?person=${person.id}`;
        }),
        A.memberButton("Hapus", "btn-danger", async () => {
          if ((await A.deletePerson(person)) !== "cancelled") await refresh();
        }, person.has_attendance ? "Punya riwayat kehadiran, jadi tidak bisa dihapus. Gunakan Registrasi ulang." : null),
      );
      const cell = A.el("td");
      cell.appendChild(actions);
      tr.appendChild(cell);
      tbody.appendChild(tr);
    }
  }

  function renderSessions() {
    const tbody = $("sessions");
    tbody.replaceChildren();
    if (state.sessions.length === 0) return emptyRow(tbody, 7, "Belum ada sesi. Buka sesi pertama dari kartu Sesi Aktif di atas.");
    for (const session of state.sessions) {
      const tr = A.el("tr");
      tr.appendChild(A.el("td", "", session.name));
      tr.appendChild(A.el("td", "", A.fmtDateTime(session.started_at)));
      tr.appendChild(A.el("td", session.ended_at ? "" : "muted-cell", session.ended_at ? A.fmtDateTime(session.ended_at) : "—"));
      const status = A.el("td");
      status.appendChild(A.el("span", session.is_open ? "pill open" : "pill bad", session.is_open ? "Dibuka" : "Ditutup"));
      tr.appendChild(status);
      tr.appendChild(A.el("td", "num", String(session.attendance_count)));
      tr.appendChild(A.el("td", "num", String(session.unknown_count)));
      const actions = A.el("div", "actions");
      const link = A.el("a", "btn btn-sm btn-outline", "Rekap");
      link.href = `/admin/rekap?session=${session.id}`;
      actions.appendChild(link);
      if (session.is_open) {
        const close = A.el("button", "btn btn-sm btn-danger", "Tutup");
        close.type = "button";
        close.addEventListener("click", () => closeSession(session));
        actions.appendChild(close);
      }
      const cell = A.el("td");
      cell.appendChild(actions);
      tr.appendChild(cell);
      tbody.appendChild(tr);
    }
  }

  function renderAll() {
    renderChart();
    renderSession();
    renderConfig();
    renderUnknown();
    renderFeed();
    renderMembers();
    renderSessions();
  }

  /* ---------- data ---------- */

  async function loadUnknown() {
    const today = A.todayPrefix();
    if (state.unknownFilter === "session") {
      if (!state.focus) {
        state.unknownEvents = [];
        state.unknownTotal = 0;
        return;
      }
      const res = await A.api(`/api/unknown-events?session_id=${state.focus.id}&limit=500`);
      state.unknownEvents = res.ok ? res.body : [];
    } else {
      const res = await A.api("/api/unknown-events?limit=500");
      const all = res.ok ? res.body : [];
      state.unknownEvents = state.unknownFilter === "today" ? all.filter((e) => e.timestamp.startsWith(today)) : all;
    }
    state.unknownTotal = state.unknownEvents.length;
  }

  async function refresh() {
    if (state.busy) return;
    state.busy = true;
    try {
      const [config, sessions, persons, summary] = await Promise.all([
        A.api("/api/config"), A.api("/api/sessions"), A.api("/api/persons"), A.api("/api/attendance/summary"),
      ]);
      state.config = config.ok ? config.body : null;
      state.sessions = sessions.ok ? sessions.body : [];
      state.persons = persons.ok ? persons.body : [];
      state.summary = summary.ok ? summary.body : [];
      state.focus = state.sessions.find((s) => s.is_open) || state.sessions[0] || null;  // list is newest first
      state.recap = null;
      if (state.focus) {
        const recap = await A.api(`/api/sessions/${state.focus.id}/attendance`);
        state.recap = recap.ok ? recap.body : null;
      }
      await loadUnknown();
      renderAll();
    } catch (err) {
      if (err.message !== "unauthenticated") {
        $("chart").replaceChildren(A.el("p", "empty-note", "Server tidak merespons. Mencoba lagi…"));
      }
    } finally {
      state.busy = false;
    }
  }

  /* ---------- actions ---------- */

  async function openSession(name, errorBox, submit) {
    errorBox.hidden = true;
    const trimmed = name.trim();
    if (!trimmed) {
      errorBox.textContent = "Isi nama sesi dulu.";
      errorBox.hidden = false;
      return;
    }
    submit.disabled = true;
    try {
      const res = await A.api("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: trimmed }),
      });
      if (res.status === 201) {
        state.nameDraft = "";
        return void (await refresh());
      }
      errorBox.textContent = res.status === 409
        ? "Masih ada sesi yang terbuka. Tutup dulu sesi tersebut."
        : res.status === 422 ? "Nama sesi tidak valid (maksimal 200 karakter)." : `Gagal membuka sesi (kode ${res.status}).`;
      errorBox.hidden = false;
      if (res.status === 409) await refresh();
    } catch (err) {
      if (err.message !== "unauthenticated") {
        errorBox.textContent = "Server tidak merespons.";
        errorBox.hidden = false;
      }
    } finally {
      submit.disabled = false;
    }
  }

  async function closeSession(session) {
    const ok = window.confirm(`Tutup sesi “${session.name}”?\n\nHalaman absensi berhenti mencatat kehadiran sampai sesi baru dibuka.`);
    if (!ok) return;
    try {
      const res = await A.api(`/api/sessions/${session.id}/close`, { method: "POST" });
      if (!res.ok && res.status !== 409) window.alert(`Gagal menutup sesi (kode ${res.status}).`);
      await refresh();
    } catch (err) {
      if (err.message !== "unauthenticated") window.alert("Server tidak merespons.");
    }
  }

  /* ---------- start ---------- */

  $("unknown-filter").addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-filter]");
    if (!button) return;
    state.unknownFilter = button.dataset.filter;
    try {
      await loadUnknown();
      renderUnknown();
    } catch (err) { /* the next refresh reports connection problems */ }
  });

  refresh();
  setInterval(() => {
    if (!document.hidden && !document.activeElement.matches("input")) refresh();  // do not wipe what is being typed
  }, REFRESH_MS);
})();
