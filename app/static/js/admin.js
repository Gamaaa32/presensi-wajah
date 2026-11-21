/* PresensiWajah admin: the pieces every admin page shares.
 *   - chrome: top bar + sidebar around <main id="admin-main"> (the page's own content stays in its HTML)
 *   - Admin.api(): fetch that sends the visitor to the login page on 401
 *   - formatting helpers and the two member actions (delete, re-register)
 * Plain JavaScript; text coming from the server is always written with textContent. */
"use strict";

window.Admin = (function () {
  const MAX_PHOTOS = 20;

  // Constant markup (no server data inside), so innerHTML is safe here.
  const LOGO =
    '<span class="brand-logo" aria-hidden="true"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#fff" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/>' +
    '<path d="M9 10v1.5M15 10v1.5M9 15c1 1 2 1.4 3 1.4s2-.4 3-1.4"/></svg></span>';

  const NAV = [
    { key: "dashboard", label: "Dashboard", href: "/admin" },
    { key: "sesi", label: "Sesi Absensi", href: "/admin#sesi" },
    { key: "register", label: "Registrasi Wajah", href: "/admin/register" },
    { key: "rekap", label: "Rekap Kehadiran", href: "/admin/rekap" },
    { key: "unknown", label: "Log Unknown", href: "/admin/rekap#unknown" },
  ];

  /* ---------- small helpers ---------- */

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function api(path, options) {
    const response = await fetch(path, options);
    if (response.status === 401) {
      window.location.href = "/admin/login";
      throw new Error("unauthenticated");
    }
    let body = null;
    try {
      body = await response.json();
    } catch (err) {
      body = null;
    }
    return { ok: response.ok, status: response.status, body };
  }

  const distanceFormat = new Intl.NumberFormat("id-ID", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  const thresholdFormat = new Intl.NumberFormat("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function fmtDistance(value) {
    return value === null || value === undefined ? "—" : distanceFormat.format(value);
  }

  function fmtThreshold(value) {
    return thresholdFormat.format(value);
  }

  /* Server timestamps are "YYYY-MM-DD HH:MM:SS" in the server's local time (same machine as the browser). */
  function parseServerTime(text) {
    return new Date(text.replace(" ", "T"));
  }

  function fmtDate(text) {
    return parseServerTime(text).toLocaleDateString("id-ID", { day: "numeric", month: "short", year: "numeric" });
  }

  function fmtTime(text) {
    return text.slice(11, 16);
  }

  function fmtDateTime(text) {
    return `${fmtDate(text)}, ${fmtTime(text)}`;
  }

  function todayPrefix() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
  }

  function fmtElapsed(text) {
    const minutes = Math.max(0, Math.floor((Date.now() - parseServerTime(text).getTime()) / 60000));
    if (minutes < 1) return "baru saja";
    if (minutes < 60) return `${minutes} menit`;
    return `${Math.floor(minutes / 60)} jam ${minutes % 60} menit`;
  }

  function detectorLabel(name) {
    return { opencv: "OpenCV", retinaface: "RetinaFace", yunet: "YuNet" }[name] || name;
  }

  function strategyLabel(name) {
    return { min: "Jarak minimum (min)", top3: "Rata-rata 3 terkecil (top3)" }[name] || name;
  }

  /* ---------- chrome ---------- */

  function activeKey() {
    const path = window.location.pathname.replace(/\/+$/, "") || "/";
    const hash = window.location.hash;
    if (path === "/admin/register") return "register";
    if (path === "/admin/rekap") return hash === "#unknown" ? "unknown" : "rekap";
    return hash === "#sesi" ? "sesi" : "dashboard";
  }

  function markActiveNav() {
    const key = activeKey();
    document.querySelectorAll(".nav a").forEach((link) => {
      const active = link.dataset.key === key;
      link.classList.toggle("active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
  }

  function mountChrome() {
    const main = document.getElementById("admin-main");
    if (!main) return;

    const header = el("header", "topbar");
    const inner = el("div", "topbar-inner");
    const brand = el("div", "brand");
    brand.innerHTML = LOGO;
    const name = el("span", "brand-name");
    name.append("Presensi", el("span", "", "Wajah"));
    brand.append(name, el("span", "brand-divider"), el("span", "brand-page", "ADMIN PANEL"));
    const right = el("div", "topbar-right");
    const logout = el("button", "btn btn-outline btn-sm", "Keluar");
    logout.type = "button";
    logout.id = "logout";
    const avatar = el("span", "avatar", "AD");
    avatar.setAttribute("aria-hidden", "true");
    right.append(logout, avatar);
    inner.append(brand, right);
    header.appendChild(inner);

    const shell = el("div", "admin-shell");
    const sidebar = el("aside", "sidebar");
    const role = el("div", "role-card");
    role.append(el("div", "role-label", "Peran"), el("div", "role-name", "Admin"));
    const nav = el("nav", "nav");
    nav.setAttribute("aria-label", "Menu admin");
    for (const item of NAV) {
      const link = el("a", "", item.label);
      link.href = item.href;
      link.dataset.key = item.key;
      nav.appendChild(link);
    }
    sidebar.append(role, nav);
    shell.append(sidebar, main);  // moves <main> into the shell
    document.body.prepend(header, shell);

    markActiveNav();
    window.addEventListener("hashchange", markActiveNav);
    logout.addEventListener("click", async () => {
      logout.disabled = true;
      try {
        await fetch("/api/auth/logout", { method: "POST" });
      } finally {
        window.location.href = "/admin/login";
      }
    });
  }

  /* ---------- member actions shared by the dashboard and the registration page ---------- */

  /* Delete a member. Resolves to "deleted", "cancelled", "has_attendance" or "error". */
  async function deletePerson(person) {
    if (!window.confirm(`Hapus ${person.name} beserta semua fotonya?\n\nTindakan ini tidak bisa dibatalkan.`)) return "cancelled";
    try {
      const res = await api(`/api/persons/${person.id}`, { method: "DELETE" });
      if (res.status === 409) {
        window.alert("Anggota ini punya riwayat kehadiran, jadi tidak bisa dihapus. Gunakan Registrasi ulang untuk mengganti fotonya.");
        return "has_attendance";
      }
      if (!res.ok) {
        window.alert(`Gagal menghapus (kode ${res.status}).`);
        return "error";
      }
      return "deleted";
    } catch (err) {
      if (err.message !== "unauthenticated") window.alert("Server tidak merespons.");
      return "error";
    }
  }

  /* Re-registration: delete all photos of a member (history stays). Resolves to true when done. */
  async function resetFaces(person) {
    const ok = window.confirm(
      `Registrasi ulang ${person.name}?\n\nSemua ${person.photo_count} foto lama dihapus, lalu foto baru diambil. ` +
      "Riwayat kehadiran tetap tersimpan. Sampai foto baru diambil, anggota ini tidak dikenali di halaman absensi.",
    );
    if (!ok) return false;
    try {
      const res = await api(`/api/persons/${person.id}/faces`, { method: "DELETE" });
      if (!res.ok) {
        window.alert(`Gagal menghapus foto lama (kode ${res.status}).`);
        return false;
      }
      return true;
    } catch (err) {
      if (err.message !== "unauthenticated") window.alert("Server tidak merespons.");
      return false;
    }
  }

  function memberButton(label, className, onClick, disabledReason) {
    const button = el("button", `btn btn-sm ${className}`, label);
    button.type = "button";
    if (disabledReason) {
      button.disabled = true;
      button.title = disabledReason;
    } else {
      button.addEventListener("click", onClick);
    }
    return button;
  }

  mountChrome();

  return {
    MAX_PHOTOS, el, api, fmtDistance, fmtThreshold, fmtDate, fmtTime, fmtDateTime, fmtElapsed, todayPrefix,
    parseServerTime, detectorLabel, strategyLabel, deletePerson, resetFaces, memberButton,
  };
})();
